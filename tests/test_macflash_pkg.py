"""Unit & regression tests for MacFlash Core (planner, pull, registry, router, EnginePool, cache manager, CLI)."""

from __future__ import annotations

import asyncio
import io
import json
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from macflash_pkg.cache_manager import harvest_online_pins, prompt_cache_namespace
from macflash_pkg.cli import (
    _check_binary_runtime,
    build_parser,
    cmd_bench,
    cmd_doctor,
    cmd_serve_or_run,
    remove_managed_model,
)
from macflash_pkg.daemon import parse_prometheus_metrics
from macflash_pkg.engine import EngineBackend, EngineHandle
from macflash_pkg.gguf import GGUFModelInfo, discover_shards, inspect_gguf
from macflash_pkg.hardware import GIB, MIB, HardwareInfo, compute_os_reserve_gib, parse_vm_stat_available_bytes
from macflash_pkg.memory_manager import DynamicMemoryController, EnginePool, MemoryAdmissionError
from macflash_pkg.planner import BUILTIN_QWEN4_40L_PINS, _load_calibrated_pins, build_llama_args, build_plan
from macflash_pkg.pull import download_file_resumable, group_repo_ggufs, select_best_quant
from macflash_pkg.registry import AmbiguousModelError, ModelRecord, discover_models
from macflash_pkg.router import CapabilityMismatchError, ModelNotFoundError, route_model


def _make_hw(ram_gib: float, pressure: int = 1) -> HardwareInfo:
    ratio = 0.74 if ram_gib <= 24.5 else (0.75 if ram_gib <= 96.5 else 0.80)
    return HardwareInfo(
        chip=f"Test Apple Silicon {ram_gib:.0f}G",
        macos_version="15.0",
        ram_bytes=int(ram_gib * GIB),
        metal_rec_bytes=int(ram_gib * GIB * ratio),
        metal_probed=True,
        swap_used_mib=0.0,
        vm_pressure_level=pressure,
    )


def _make_model(**kwargs) -> GGUFModelInfo:
    defaults = dict(
        primary_path=Path("/tmp/test-model-00001-of-00002.gguf"),
        shards=[Path("/tmp/test-model-00001-of-00002.gguf")],
        arch="qwen3moe",
        name="TestMoE",
        n_layers=32,
        n_experts=128,
        n_expert_used=8,
        ctx_train=262144,
        n_embd=2048,
        n_head_kv=4,
        head_k=128,
        head_v=128,
        n_kv_layers=32,
        n_ssm_layers=0,
        has_mtp=False,
        engram_bytes=0,
        non_moe_gpu_bytes=2 * GIB,
        moe_layer_bytes={i: 512 * MIB for i in range(32)},
        total_disk_bytes=18 * GIB,
    )
    defaults.update(kwargs)
    return GGUFModelInfo(**defaults)


def _write_minimal_gguf(path: Path, payload: bytes = b"") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Valid GGUF v3 header with 0 tensors and 0 KV entries
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + payload)


def _write_gguf_with_name(path: Path, general_name: str, payload: bytes = b"") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = b"general.name"
    val = general_name.encode("utf-8")
    # GGUF v3: 0 tensors, 1 KV entry (GGUF_TYPE_STRING = 8)
    buf = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(val))
        + val
        + payload
    )
    path.write_bytes(buf)


class _FakeBackend(EngineBackend):
    name = "fake"

    def __init__(self) -> None:
        self.started: list[str] = []
        self.stopped: list[str] = []
        self._alive: set[str] = set()

    async def start(self, record, plan, *, prompt_cache_dir, log_dir):
        self.started.append(record.id)
        self._alive.add(record.id)
        return EngineHandle(
            record=record,
            plan=plan,
            backend_name=self.name,
            port=19000 + len(self.started),
            proc=None,
            phys_footprint_bytes=int(plan.est_phys_gib * GIB),
            reserved_bytes=int(plan.est_phys_gib * GIB),
        )

    async def stop(self, handle):
        self.stopped.append(handle.record.id)
        self._alive.discard(handle.record.id)

    def is_alive(self, handle) -> bool:
        return handle.record.id in self._alive

    def refresh_footprint(self, handle) -> int:
        return handle.phys_footprint_bytes if self.is_alive(handle) else 0

    async def scrape_metrics(self, handle):
        return {}, {}, {}

    async def proxy_http(self, handle, method, target, headers, body, writer):
        pass


class TestPlanner(unittest.TestCase):
    def test_fused_gate_up_pin_regex(self):
        hw = _make_hw(24.0)
        m = _make_model(has_fused_gate_up=True)
        pl = build_plan(hw, m, pin_layers_arg="1,5,9")
        self.assertTrue(pl.use_cmoe)
        self.assertIn("gate_up", pl.ot_spec)
        self.assertIn(r"ffn_(gate|up|down|gate_up)_exps\.weight=MTL0", pl.ot_spec)

    def test_over_ram_dense_safe_fit_on(self):
        hw = _make_hw(24.0)
        dense = _make_model(
            arch="llama",
            n_experts=0,
            n_expert_used=0,
            moe_layer_bytes={},
            non_moe_gpu_bytes=40 * GIB,
            total_disk_bytes=40 * GIB,
        )
        pl = build_plan(hw, dense)
        self.assertFalse(pl.use_cmoe)
        self.assertTrue(pl.use_fit_on)
        self.assertEqual(pl.cache_ram_mib, 0)
        cmd = build_llama_args(pl, "serve", Path("/tmp/llama"))
        self.assertIn("-fit", cmd)
        self.assertEqual(cmd[cmd.index("-fit") + 1], "on")

    def test_mla_kv_smaller_than_gqa_and_long_ctx(self):
        hw = _make_hw(64.0)
        gqa = _make_model(arch="qwen3moe", is_mla=False, n_head_kv=8, head_k=128, head_v=128, n_kv_layers=60)
        mla = _make_model(arch="deepseek2", is_mla=True, kv_lora_rank=512, qk_rope_head_dim=64, n_kv_layers=60)
        pl_gqa = build_plan(hw, gqa)
        pl_mla = build_plan(hw, mla)
        self.assertGreaterEqual(pl_mla.ctx_size, pl_gqa.ctx_size)
        self.assertEqual(pl_mla.ctx_size, 262144)

    def test_vlm_mmproj_and_ssd_prompt_cache_flags(self):
        hw = _make_hw(24.0)
        vlm = _make_model(
            arch="qwen3vlmoe",
            role="vision",
            mmproj_path=Path("/tmp/mmproj-f16.gguf"),
            mmproj_bytes=900 * MIB,
        )
        with tempfile.TemporaryDirectory() as td:
            pl = build_plan(hw, vlm)
            cmd = build_llama_args(
                pl, "serve", Path("/tmp/llama"),
                slot_dir=Path(td) / "slots",
                prompt_cache_dir=Path(td) / "pc",
            )
            self.assertIn("--mmproj", cmd)
            self.assertIn("-cram", cmd)
            self.assertLessEqual(pl.cache_ram_mib, 512)
            self.assertIn("--cache-ssd-dir", cmd)
            self.assertIn("--metrics", cmd)

    def test_pressure_drops_cram_to_zero(self):
        hw = _make_hw(24.0, pressure=2)
        m = _make_model()
        pl = build_plan(hw, m)
        self.assertEqual(pl.cache_ram_mib, 0)
        self.assertGreater(pl.cache_ssd_mib, 0)


class TestAutoQuant(unittest.TestCase):
    def test_auto_quant_across_ram_tiers(self):
        tree = [
            {"type": "file", "path": "Model-Q8_0-00001-of-00002.gguf", "size": 20 * GIB},
            {"type": "file", "path": "Model-Q8_0-00002-of-00002.gguf", "size": 16 * GIB},
            {"type": "file", "path": "Model-Q4_K_M.gguf", "size": 19 * GIB},
            {"type": "file", "path": "Model-UD-IQ4_XS.gguf", "size": 17 * GIB},
            {"type": "file", "path": "Model-IQ3_XXS.gguf", "size": 13 * GIB},
            {"type": "file", "path": "mmproj-F16.gguf", "size": 1 * GIB},
        ]
        variants, mmprojs = group_repo_ggufs(tree)
        self.assertEqual(len(mmprojs), 1)
        q16 = select_best_quant(variants, _make_hw(16.0), "org/Qwen3-30B-A3B-GGUF")
        q24 = select_best_quant(variants, _make_hw(24.0), "org/Qwen3-30B-A3B-GGUF")
        q64 = select_best_quant(variants, _make_hw(64.0), "org/Qwen3-30B-A3B-GGUF")
        assert q16 and q24 and q64
        self.assertIn(q16.quant, ("Q4_K_M", "UD-IQ4_XS", "IQ3_XXS"))
        self.assertEqual(q24.quant, "Q4_K_M")
        self.assertEqual(q64.quant, "Q8_0")

    def test_p0_excludes_mtp_and_dflash_draft_heads(self):
        """P0 #1: Real Qwen4 HF repo layout with 1.68 GiB MTP Q6_K head must never beat main model."""
        tree = [
            {"type": "file", "path": "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "size": int(0.22 * GIB)},
            {"type": "file", "path": "MTP/mtp-Qwen4-35B-A3B-BF16.gguf", "size": int(3.51 * GIB)},
            {"type": "file", "path": "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf", "size": int(1.68 * GIB)},
            {"type": "file", "path": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "size": int(1.87 * GIB)},
            {"type": "file", "path": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "size": int(19.11 * GIB)},
            {"type": "file", "path": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", "size": int(10.73 * GIB)},
            {"type": "file", "path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "size": int(23.02 * GIB)},
            {"type": "file", "path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "size": int(10.73 * GIB)},
            {"type": "file", "path": "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", "size": int(35.61 * GIB)},
            {"type": "file", "path": "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", "size": int(20.27 * GIB)},
            {"type": "file", "path": "mmproj-F16.gguf", "size": int(0.84 * GIB)},
        ]
        variants, mmprojs = group_repo_ggufs(tree)
        self.assertEqual(len(mmprojs), 1)
        for v in variants:
            for rpath, _ in v.files:
                self.assertNotIn("MTP/", rpath)
                self.assertNotIn("dflash", rpath.lower())
        q24 = select_best_quant(variants, _make_hw(24.0), "unsloth/Qwen4-35B-A3B-GGUF")
        assert q24 is not None
        self.assertEqual(q24.quant, "UD-Q4_K_XL")
        self.assertEqual(len(q24.files), 2)
        self.assertGreater(q24.total_bytes, 25 * GIB)


class TestMemoryAdmissionPool(unittest.TestCase):
    def test_p0_rejects_second_heavy_model_when_budget_exceeded(self):
        """P0 #2: Budget 16.32 GiB vs projected 18.62 GiB with pinned/busy first model must REJECT."""
        hw = _make_hw(24.0)  # budget = 24 * 0.68 = 16.32 GiB
        backend = _FakeBackend()
        pool = EnginePool(backend, budget_ratio=0.68, admission_wait_s=0.05)

        rec1 = ModelRecord(id="heavy-a", info=_make_model(name="HeavyA"), source="managed", pinned=True, managed=True)
        rec2 = ModelRecord(id="heavy-b", info=_make_model(name="HeavyB"), source="managed", pinned=False, managed=True)

        def plan_factory(rec: ModelRecord):
            pl = build_plan(hw, rec.info)
            pl.est_phys_gib = 9.31
            pl.tier = "heavy"
            return hw, pl

        async def run():
            await pool.preload(rec1, plan_factory)
            self.assertEqual(backend.started, ["heavy-a"])
            with self.assertRaises(MemoryAdmissionError) as ctx:
                async with pool.acquire(rec2, plan_factory, wait_timeout_s=0.05):
                    pass
            self.assertEqual(backend.started, ["heavy-a"])  # heavy-b was NEVER spawned!
            self.assertGreater(ctx.exception.details["projected_gib"], ctx.exception.details["budget_gib"])

        asyncio.run(run())

    def test_p0_evicts_idle_unpinned_and_protects_in_flight_lease(self):
        """P0 #2: Busy unpinned worker blocks eviction until its lease finishes, then cleanly yields."""
        hw = _make_hw(24.0)
        backend = _FakeBackend()
        pool = EnginePool(backend, budget_ratio=0.68, admission_wait_s=2.0)

        rec1 = ModelRecord(id="heavy-a", info=_make_model(name="HeavyA"), source="managed", pinned=False, managed=True)
        rec2 = ModelRecord(id="heavy-b", info=_make_model(name="HeavyB"), source="managed", pinned=False, managed=True)

        def plan_factory(rec: ModelRecord):
            pl = build_plan(hw, rec.info)
            pl.est_phys_gib = 9.31
            pl.tier = "heavy"
            return hw, pl

        async def run():
            events: list[str] = []

            async def hold_a():
                async with pool.acquire(rec1, plan_factory):
                    events.append("a-acquired")
                    await asyncio.sleep(0.12)
                    events.append("a-releasing")

            async def request_b():
                await asyncio.sleep(0.03)
                async with pool.acquire(rec2, plan_factory):
                    events.append("b-acquired")

            await asyncio.gather(hold_a(), request_b())
            self.assertEqual(events, ["a-acquired", "a-releasing", "b-acquired"])
            self.assertIn("heavy-a", backend.stopped)
            self.assertEqual(list(pool.workers.keys()), ["heavy-b"])

        asyncio.run(run())


class TestDeletionBoundaries(unittest.TestCase):
    def test_p0_rm_refuses_custom_dir_and_preserves_shared_mmproj(self):
        """P0 #4: Custom-dir models are read-only; shared mmproj is preserved until last referencing model is removed."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            managed_root = root / "managed_models"
            custom_root = root / "custom_models"

            # Unmanaged custom-dir model
            custom_model = custom_root / "custom-chat.gguf"
            _write_minimal_gguf(custom_model, b"custom")

            # Two managed models sharing one mmproj-F16.gguf
            vlm_dir = managed_root / "vlm-pack"
            m1 = vlm_dir / "vlm-q4.gguf"
            m2 = vlm_dir / "vlm-q6.gguf"
            mmproj = vlm_dir / "mmproj-F16.gguf"
            _write_minimal_gguf(m1, b"m1")
            _write_minimal_gguf(m2, b"m2")
            _write_minimal_gguf(mmproj, b"mm")

            cfg = {"model_dirs": [str(managed_root), str(custom_root)], "models": {}}

            # 1. Custom directory model MUST NOT be deleted
            ok_custom, msg_custom = remove_managed_model(
                "custom-chat", cfg=cfg, managed_root=managed_root, include_external=False
            )
            self.assertFalse(ok_custom)
            self.assertIn("unmanaged", msg_custom.lower())
            self.assertTrue(custom_model.exists())

            # 2. Deleting vlm-q4 MUST preserve shared mmproj-F16.gguf
            ok_m1, msg_m1 = remove_managed_model(
                "vlm-q4", cfg=cfg, managed_root=managed_root, include_external=False
            )
            self.assertTrue(ok_m1)
            self.assertFalse(m1.exists())
            self.assertTrue(m2.exists())
            self.assertTrue(mmproj.exists())
            self.assertIn("kept shared mmproj", msg_m1)

            # 3. Deleting vlm-q6 (last user) removes both vlm-q6 and unreferenced mmproj
            ok_m2, _ = remove_managed_model(
                "vlm-q6", cfg=cfg, managed_root=managed_root, include_external=False
            )
            self.assertTrue(ok_m2)
            self.assertFalse(m2.exists())
            self.assertFalse(mmproj.exists())


class TestCapabilityRouter(unittest.TestCase):
    def test_p1_unknown_model_404_and_capability_validation(self):
        """P1 #5: Unknown explicit model raises ModelNotFoundError (404); wrong capability raises 400."""
        chat_rec = ModelRecord(id="qwen4-chat", info=_make_model(role="chat"), source="managed")
        emb_rec = ModelRecord(id="bge-m3", info=_make_model(role="embedding", moe_layer_bytes={}), source="managed")
        records = {"qwen4-chat": chat_rec, "bge-m3": emb_rec}

        # Unknown model MUST NOT fall back to qwen4-chat
        with self.assertRaises(ModelNotFoundError):
            route_model(records, {}, "/v1/chat/completions", "does-not-exist-99b")

        # Default chat route picks chat model
        self.assertEqual(route_model(records, {}, "/v1/chat/completions", "default").id, "qwen4-chat")
        self.assertEqual(route_model(records, {}, "/v1/chat/completions", "").id, "qwen4-chat")

        # Requesting chat model on /v1/embeddings -> CapabilityMismatchError (400)
        with self.assertRaises(CapabilityMismatchError):
            route_model(records, {}, "/v1/embeddings", "qwen4-chat")

        # Requesting /v1/rerank default when no rerank model installed -> ModelNotFoundError (404), NOT chat model!
        with self.assertRaises(ModelNotFoundError):
            route_model(records, {}, "/v1/rerank", "default")


class TestMetricsAndHarvester(unittest.TestCase):
    def test_parse_and_harvest_online_pins(self):
        """Unbiased full-layer observation harvests correctly once min_tokens & coverage thresholds are met."""
        m = _make_model(n_layers=2, moe_layer_bytes={0: 10 * GIB, 5: 10 * GIB}, total_disk_bytes=22 * GIB)
        text = """
# HELP llamacpp:tokens_predicted_total test
llamacpp:tokens_predicted_total 600
macflash_moe_hits_small_total 900
macflash_moe_misses_small_total 100
macflash_moe_layer_hits_total{layer="0"} 90
macflash_moe_layer_hits_total{layer="5"} 50
macflash_moe_layer_misses_total{layer="0"} 10
macflash_moe_layer_misses_total{layer="5"} 50
"""
        scalars, lh, lm = parse_prometheus_metrics(text)
        self.assertEqual(scalars["llamacpp:tokens_predicted_total"], 600.0)
        self.assertEqual(lm[5], 50)
        rec = ModelRecord(id="test-moe", info=m, source="managed")
        pl_unpinned = build_plan(_make_hw(24.0), m)
        self.assertTrue(pl_unpinned.use_cmoe)
        self.assertEqual(pl_unpinned.pinned_layers, [])
        self.assertEqual(pl_unpinned.pin_source, "none")
        with tempfile.TemporaryDirectory() as td:
            # Too few tokens -> skip
            self.assertIsNone(
                harvest_online_pins(rec, {"llamacpp:tokens_predicted_total": 100}, lh, lm, plan=pl_unpinned, pins_dir=Path(td))
            )
            # Enough tokens + 100% layer coverage + unpinned run -> writes ranked [5, 0]
            saved = harvest_online_pins(rec, scalars, lh, lm, plan=pl_unpinned, pins_dir=Path(td))
            assert saved is not None and saved.exists()
            data = json.loads(saved.read_text(encoding="utf-8"))
            self.assertEqual(data["ranked_layers"], [5, 0])
            self.assertEqual(data["source"], "online-auto-learn")

    def test_p1_refuses_biased_harvest_from_partially_pinned_model(self):
        """P1 #6: Already-pinned 40L Qwen4 reporting only unpinned layers MUST NOT write biased pin file."""
        qwen4 = _make_model(
            arch="qwen4exp",
            n_layers=40,
            n_kv_layers=10,
            n_ssm_layers=30,
            non_moe_gpu_bytes=1200 * MIB,
            moe_layer_bytes={i: 416 * MIB for i in range(40)},
            total_disk_bytes=30 * GIB,
        )
        rec = ModelRecord(id="qwen4", info=qwen4, source="managed")
        pl_pinned = build_plan(_make_hw(24.0), qwen4)
        self.assertGreaterEqual(len(pl_pinned.pinned_layers), 8)

        # Simulate /metrics emitting only the 32 unpinned layers
        unpinned = [i for i in range(40) if i not in pl_pinned.pinned_layers]
        lh = {il: 900 for il in unpinned}
        lm = {il: 100 + il for il in unpinned}
        scalars = {"llamacpp:tokens_predicted_total": 2000.0}

        with tempfile.TemporaryDirectory() as td:
            # With plan passed -> refused because plan has pinned layers
            self.assertIsNone(harvest_online_pins(rec, scalars, lh, lm, plan=pl_pinned, pins_dir=Path(td)))
            # Even without plan passed -> refused because coverage is 32/40 (80% < 90%)!
            self.assertIsNone(harvest_online_pins(rec, scalars, lh, lm, pins_dir=Path(td)))


class TestCacheCompatibility(unittest.TestCase):
    def test_p1_cache_namespace_isolates_mtp_ctx_and_model_version(self):
        """P1 #7: Toggling MTP, changing ctx, or replacing model file produces distinct cache namespaces."""
        hw = _make_hw(24.0)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.gguf"
            _write_minimal_gguf(p, b"version-1-bytes")
            info_v1 = inspect_gguf(p)
            info_v1.has_mtp = True
            info_v1.ctx_train = 262144

            pl_mtp_on = build_plan(hw, info_v1, mtp_arg="on", ctx_arg="32768")
            pl_mtp_off = build_plan(hw, info_v1, mtp_arg="off", ctx_arg="32768")
            pl_ctx_64k = build_plan(hw, info_v1, mtp_arg="on", ctx_arg="65536")

            ns_mtp_on = prompt_cache_namespace(pl_mtp_on)
            ns_mtp_off = prompt_cache_namespace(pl_mtp_off)
            ns_ctx_64k = prompt_cache_namespace(pl_ctx_64k)

            self.assertNotEqual(ns_mtp_on, ns_mtp_off)
            self.assertNotEqual(ns_mtp_on, ns_ctx_64k)

            # Replace model file with updated version
            _write_minimal_gguf(p, b"version-2-different-weights-payload")
            info_v2 = inspect_gguf(p)
            info_v2.has_mtp = True
            info_v2.ctx_train = 262144
            pl_v2 = build_plan(hw, info_v2, mtp_arg="on", ctx_arg="32768")
            self.assertNotEqual(ns_mtp_on, prompt_cache_namespace(pl_v2))


class TestCliAndDocsConsistency(unittest.TestCase):
    def test_p2_serve_default_port_is_8000_and_readme_matches(self):
        """P2 #8: `serve` and `up` default to port 8000 and README docs have no stale 127.0.0.1:8080."""
        parser = build_parser()
        args_serve = parser.parse_args(["serve", "/tmp/x.gguf"])
        args_up = parser.parse_args(["up"])
        self.assertEqual(args_serve.port, 8000)
        self.assertEqual(args_up.port, 8000)
        repo_root = Path(__file__).resolve().parent.parent
        for doc in ("README.md", "README.zh-CN.md"):
            txt = (repo_root / doc).read_text(encoding="utf-8")
            self.assertNotIn("127.0.0.1:8080", txt, f"Stale port 8080 found in {doc}")


class TestRegistryEmpty(unittest.TestCase):
    def test_nonexistent_dir_safe(self):
        recs = discover_models({"model_dirs": ["/tmp/definitely_missing_mf_dir"], "models": {}}, include_external=False)
        self.assertEqual(recs, {})


class TestAstraAuditRegressions(unittest.TestCase):
    def _make_qwen4_model(self, *, ctx_train: int = 1048576) -> GGUFModelInfo:
        return _make_model(
            arch="qwen4exp",
            name="Qwen4-35B-A3B",
            n_layers=40,
            n_experts=256,
            n_expert_used=8,
            ctx_train=ctx_train,
            n_kv_layers=10,
            n_ssm_layers=30,
            has_mtp=True,
            engram_bytes=11 * GIB,
            non_moe_gpu_bytes=2048 * MIB,
            moe_layer_bytes={i: 416 * MIB for i in range(40)},
            total_disk_bytes=30 * GIB,
        )

    def test_p0_single_model_budget_blocks_1m_context_on_16g_and_24g_eco(self):
        """P0 #1: 16G 64K fits; 16G 1M and 24G Eco 1M exceed target_metal_mib and are blocked."""
        qwen4 = self._make_qwen4_model()
        hw16 = _make_hw(16.0)
        hw24 = _make_hw(24.0)

        pl_16_64k = build_plan(hw16, qwen4, profile="balanced", ctx_arg="65536")
        self.assertTrue(pl_16_64k.fits_budget)
        self.assertLessEqual(pl_16_64k.est_metal_total_mib, pl_16_64k.target_metal_mib)

        pl_16_1m = build_plan(hw16, qwen4, profile="balanced", ctx_arg="1048576")
        self.assertFalse(pl_16_1m.fits_budget)
        self.assertTrue(pl_16_1m.budget_error)

        pl_24_eco_1m = build_plan(hw24, qwen4, profile="eco", ctx_arg="1048576")
        self.assertFalse(pl_24_eco_1m.fits_budget)
        self.assertTrue(pl_24_eco_1m.budget_error)

        backend = _FakeBackend()
        pool = EnginePool(backend, budget_ratio=0.68, admission_wait_s=0.05)
        rec = ModelRecord(id="qwen4", info=qwen4, source="managed", managed=True)

        async def run():
            with self.assertRaises(MemoryAdmissionError) as ctx1:
                async with pool.acquire(rec, lambda r: (hw16, pl_16_1m)):
                    pass
            self.assertEqual(ctx1.exception.details.get("reason"), "single_model_over_budget")
            with self.assertRaises(MemoryAdmissionError) as ctx2:
                async with pool.acquire(rec, lambda r: (hw24, pl_24_eco_1m)):
                    pass
            self.assertEqual(ctx2.exception.details.get("reason"), "single_model_over_budget")
            self.assertEqual(backend.started, [])

        asyncio.run(run())

    def test_p0_rescan_syncs_pin_state_and_prevents_eviction(self):
        """P0 #2a: Load A -> Rescan (new ModelRecord) -> Pin A -> pressure sweep MUST keep A resident."""
        hw = _make_hw(24.0)
        backend = _FakeBackend()
        pool = EnginePool(backend, budget_ratio=0.68)

        info_a = _make_model(name="ModelA", content_fingerprint="fp-a-v1")
        rec_old = ModelRecord(id="model-a", info=info_a, source="managed", pinned=False, managed=True)
        rec_new = ModelRecord(id="model-a", info=info_a, source="managed", pinned=False, managed=True)

        def plan_factory(r: ModelRecord):
            pl = build_plan(hw, r.info)
            pl.est_phys_gib = 8.0
            pl.est_metal_total_mib = min(pl.est_metal_total_mib, pl.target_metal_mib)
            pl.fits_budget = True
            return hw, pl

        async def run():
            await pool.preload(rec_old, plan_factory)
            # Simulate rescan replacing records dict, then user clicking Pin A
            pool.sync_records({"model-a": rec_new})
            rec_new.pinned = True
            pool.sync_record(rec_new)
            evicted = await pool.sweep_idle(pressure=2, heavy_ttl_s=900, light_ttl_s=1800)
            self.assertEqual(evicted, [])
            self.assertIn("model-a", pool.workers)

        asyncio.run(run())

    def test_p0_weight_replacement_invalidates_stale_worker(self):
        """P0 #2b: Replacing weights on disk invalidates old worker and reloads v2 cleanly."""
        hw = _make_hw(24.0)
        backend = _FakeBackend()
        pool = EnginePool(backend, budget_ratio=0.68)

        rec_v1 = ModelRecord(id="model-a", info=_make_model(content_fingerprint="fp-v1"), source="managed", managed=True)
        rec_v2 = ModelRecord(id="model-a", info=_make_model(content_fingerprint="fp-v2"), source="managed", managed=True)

        def plan_factory(r: ModelRecord):
            pl = build_plan(hw, r.info)
            pl.est_phys_gib = 8.0
            pl.est_metal_total_mib = min(pl.est_metal_total_mib, pl.target_metal_mib)
            pl.fits_budget = True
            return hw, pl

        async def run():
            await pool.preload(rec_v1, plan_factory)
            self.assertEqual(pool.workers["model-a"].loaded_content_fingerprint, "fp-v1")
            pool.sync_records({"model-a": rec_v2})
            async with pool.acquire(rec_v2, plan_factory) as h:
                self.assertEqual(h.loaded_content_fingerprint, "fp-v2")
            self.assertEqual(backend.started, ["model-a", "model-a"])
            self.assertEqual(backend.stopped, ["model-a"])

        asyncio.run(run())

    def test_p1_lock_free_concurrent_serving_single_flight_and_cancel_cleanup(self):
        """P1 #3: Slow cold load does not block loaded embedding model; single-flight dedups; cancel cleans up."""
        hw = _make_hw(24.0)

        class _SlowBackend(_FakeBackend):
            def __init__(self):
                super().__init__()
                self.cancelled_starts: list[str] = []

            async def start(self, record, plan, *, prompt_cache_dir, log_dir):
                delay = 0.20 if plan.tier == "heavy" else 0.01
                try:
                    await asyncio.sleep(delay)
                except asyncio.CancelledError:
                    self.cancelled_starts.append(record.id)
                    raise
                return await super().start(record, plan, prompt_cache_dir=prompt_cache_dir, log_dir=log_dir)

        backend = _SlowBackend()
        pool = EnginePool(backend, budget_ratio=0.68)

        emb_rec = ModelRecord(
            id="bge-m3",
            info=_make_model(role="embedding", moe_layer_bytes={}, non_moe_gpu_bytes=512 * MIB, total_disk_bytes=512 * MIB),
            source="managed",
            pinned=True,
            managed=True,
        )
        heavy_rec = ModelRecord(id="heavy-a", info=_make_model(name="HeavyA"), source="managed", managed=True)
        cancel_rec = ModelRecord(id="heavy-cancel", info=_make_model(name="HeavyCancel"), source="managed", managed=True)

        def plan_factory(r: ModelRecord):
            pl = build_plan(hw, r.info)
            pl.est_phys_gib = 0.6 if r.info.role == "embedding" else 8.0
            pl.tier = "light" if r.info.role == "embedding" else "heavy"
            pl.est_metal_total_mib = min(pl.est_metal_total_mib, pl.target_metal_mib)
            pl.fits_budget = True
            return hw, pl

        async def run():
            # Preload embedding model
            await pool.preload(emb_rec, plan_factory)

            # Start heavy model cold load + concurrently hit already-loaded embedding model
            emb_elapsed = 0.0

            async def load_heavy_twice():
                async def one():
                    async with pool.acquire(heavy_rec, plan_factory) as h:
                        return h.port
                return await asyncio.gather(one(), one())

            async def ping_emb():
                nonlocal emb_elapsed
                await asyncio.sleep(0.03)
                t0 = time.monotonic()
                async with pool.acquire(emb_rec, plan_factory) as h:
                    self.assertEqual(h.record.id, "bge-m3")
                emb_elapsed = time.monotonic() - t0

            ports, _ = await asyncio.gather(load_heavy_twice(), ping_emb())
            # 1. Loaded embedding model was NOT blocked by 200ms heavy cold load
            self.assertLess(emb_elapsed, 0.08)
            # 2. Single-flight: both heavy requests shared 1 start() call and same port
            self.assertEqual(ports[0], ports[1])
            self.assertEqual(backend.started.count("heavy-a"), 1)

            # 3. Cancel sole waiter mid-start -> backend cancelled cleanly, 0 leaked reservations
            await pool.unload("heavy-a")
            t_cancel = asyncio.create_task(pool.preload(cancel_rec, plan_factory))
            await asyncio.sleep(0.04)
            t_cancel.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_cancel
            self.assertEqual(backend.cancelled_starts, ["heavy-cancel"])
            self.assertNotIn("heavy-cancel", pool.workers)
            self.assertAlmostEqual(pool.active_reserved_gib(), 0.6, places=1)

        asyncio.run(run())

    def test_p1_legacy_biased_pin_file_rejected_on_load(self):
        """P1 #4: Legacy 256-token 32/40-layer pin file is ignored and falls back to builtin Qwen4 pins."""
        qwen4 = self._make_qwen4_model()
        with tempfile.TemporaryDirectory() as td:
            pins_dir = Path(td)
            bad_pin = pins_dir / f"{qwen4.fingerprint}.json"
            bad_pin.write_text(json.dumps({
                "model": qwen4.primary_path.name,
                "arch": "qwen4exp",
                "fingerprint": qwen4.fingerprint,
                "source": "online-auto-learn",
                "tokens_observed": 256,
                "ranked_layers": [i for i in range(40) if i not in BUILTIN_QWEN4_40L_PINS[:8]],
            }), encoding="utf-8")
            layers, src = _load_calibrated_pins(qwen4, pins_dir=pins_dir)
            self.assertEqual(src, "builtin-qwen4-entropy")
            self.assertEqual(layers[:8], BUILTIN_QWEN4_40L_PINS[:8])

    def test_p1_incomplete_sharded_gguf_skipped_on_discovery(self):
        """P1 #5a: Missing shard 2 raises FileNotFoundError and is NOT registered by discover_models."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s1 = d / "Qwen4-Test-00001-of-00002.gguf"
            _write_minimal_gguf(s1, b"shard1-only")
            with self.assertRaises(FileNotFoundError):
                discover_shards(s1)
            recs = discover_models({"model_dirs": [str(d)], "models": {}}, include_external=False)
            self.assertEqual(recs, {})

    def test_p1_resumable_download_handles_range_200_and_206(self):
        """P1 #5b: Server ignoring Range (HTTP 200) overwrites instead of appending; 206 validates Content-Range."""
        class _FakeResp:
            def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None):
                self.status = status
                self._buf = io.BytesIO(body)
                self.headers = headers or {}

            def getcode(self):
                return self.status

            def read(self, n: int = -1):
                return self._buf.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        full_payload = b"0123456789ABCDEF"
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "model.gguf"
            part = dest.with_suffix(".gguf.part")

            # Case 1: Server ignores Range and responds 200 OK with full payload -> must overwrite, not corrupt!
            part.write_bytes(full_payload[:6])
            with mock.patch("urllib.request.urlopen", return_value=_FakeResp(200, full_payload, {"Content-Length": str(len(full_payload))})):
                download_file_resumable("https://example.invalid/model.gguf", dest, expected_size=len(full_payload))
            self.assertEqual(dest.read_bytes(), full_payload)

            # Case 2: Server honors Range with 206 + matching Content-Range -> appends tail cleanly
            dest.unlink()
            part.write_bytes(full_payload[:6])
            with mock.patch(
                "urllib.request.urlopen",
                return_value=_FakeResp(
                    206,
                    full_payload[6:],
                    {"Content-Range": f"bytes 6-{len(full_payload)-1}/{len(full_payload)}", "Content-Length": str(len(full_payload) - 6)},
                ),
            ):
                download_file_resumable("https://example.invalid/model.gguf", dest, expected_size=len(full_payload))
            self.assertEqual(dest.read_bytes(), full_payload)

            # Case 3: Server returns 206 with mismatched Content-Range -> fails without producing corrupt file
            dest.unlink()
            part.write_bytes(full_payload[:6])
            with mock.patch(
                "urllib.request.urlopen",
                return_value=_FakeResp(206, full_payload[2:], {"Content-Range": f"bytes 2-{len(full_payload)-1}/{len(full_payload)}"}),
            ):
                with self.assertRaises(RuntimeError):
                    download_file_resumable("https://example.invalid/model.gguf", dest, expected_size=len(full_payload))
            self.assertFalse(dest.exists())

    def test_p1_rm_disallows_fuzzy_substring_match(self):
        """P1 #5c: `rm` refuses unique substring 'qwen' and only deletes on exact ID/alias/filename."""
        with tempfile.TemporaryDirectory() as td:
            managed_root = Path(td) / "managed"
            model_file = managed_root / "qwen4-35b-a3b-ud-iq4_xs.gguf"
            _write_minimal_gguf(model_file, b"qwen4")
            cfg = {"model_dirs": [str(managed_root)], "models": {}}

            # Substring 'qwen' MUST be rejected!
            ok_sub, msg_sub = remove_managed_model("qwen", cfg=cfg, managed_root=managed_root, include_external=False)
            self.assertFalse(ok_sub)
            self.assertIn("exact model match not found", msg_sub.lower())
            self.assertTrue(model_file.exists())

            # Exact ID succeeds
            ok_exact, _ = remove_managed_model("qwen4-35b-a3b-ud-iq4_xs", cfg=cfg, managed_root=managed_root, include_external=False)
            self.assertTrue(ok_exact)
            self.assertFalse(model_file.exists())


class TestDynamicMemoryAndAlgorithms(unittest.TestCase):
    def test_parse_vm_stat_and_os_reserve_floors(self):
        sample = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100000.
Pages active:                             400000.
Pages inactive:                           200000.
Pages speculative:                         50000.
Pages purgeable:                           50000.
"""
        avail_b = parse_vm_stat_available_bytes(sample)
        self.assertEqual(avail_b, 400000 * 16384)
        self.assertEqual(compute_os_reserve_gib(16.0), 3.25)
        self.assertEqual(compute_os_reserve_gib(24.0), 4.0)
        self.assertEqual(compute_os_reserve_gib(64.0), 5.5)

    def test_host_aware_planner_tightens_under_low_available_ram_with_hard_floor(self):
        m = _make_model(
            arch="qwen4exp",
            n_layers=40,
            n_kv_layers=10,
            n_ssm_layers=30,
            non_moe_gpu_bytes=2048 * MIB,
            moe_layer_bytes={i: 416 * MIB for i in range(40)},
            total_disk_bytes=30 * GIB,
        )
        hw_clean = _make_hw(24.0)
        hw_clean.available_ram_gib = 19.0
        pl_clean = build_plan(hw_clean, m)
        self.assertGreaterEqual(pl_clean.moe_cache_mib, 5000)

        hw_tight = _make_hw(24.0)
        hw_tight.available_ram_gib = 7.5  # usable = 7.5 - 4.0 = 3.5 GiB < static est_phys
        pl_tight = build_plan(hw_tight, m)
        self.assertEqual(pl_tight.cache_ram_mib, 0)
        self.assertLess(pl_tight.moe_cache_mib, pl_clean.moe_cache_mib)
        self.assertGreaterEqual(pl_tight.moe_cache_mib, 1024)  # Model Hard Floor respected!

    def test_aimd_controller_shrink_deadband_grow_and_hard_floors(self):
        hw = _make_hw(24.0)
        hw.available_ram_gib = 18.0
        backend = _FakeBackend()
        pool = EnginePool(backend, budget_ratio=0.68)
        ctrl = DynamicMemoryController(shrink_cooldown_s=5.0, grow_hysteresis_s=30.0, grow_margin_gib=2.5, grow_step_mib=1024)

        m = _make_model(
            arch="qwen4exp",
            n_layers=40,
            n_kv_layers=10,
            n_ssm_layers=30,
            non_moe_gpu_bytes=2048 * MIB,
            moe_layer_bytes={i: 416 * MIB for i in range(40)},
            total_disk_bytes=30 * GIB,
        )
        rec = ModelRecord(id="qwen4", info=m, source="managed", managed=True)

        def plan_factory(r: ModelRecord):
            pl = build_plan(hw, r.info)
            pl.est_phys_gib = 9.0
            pl.moe_cache_mib = 5888
            pl.min_moe_cache_mib = 1472
            pl.cache_ram_mib = 512
            pl.cache_ssd_mib = 16384
            return hw, pl

        async def run():
            await pool.preload(rec, plan_factory)
            w = pool.workers["qwen4"]
            self.assertEqual(w.current_moe_cache_mib, 5888)
            self.assertEqual(w.current_cache_ram_mib, 512)

            # 1. Pressure warning / below OS reserve -> sheds cram=0 and halves MoE cache
            hw.available_ram_gib = 3.2
            hw.vm_pressure_level = 2
            a1 = await ctrl.evaluate(pool, hw, now=100.0)
            self.assertEqual(len(a1), 1)
            self.assertEqual(a1[0]["action"], "shrink")
            self.assertEqual(w.current_cache_ram_mib, 0)
            self.assertEqual(w.current_moe_cache_mib, 2560)

            # 2. Critical pressure after cooldown -> drops straight to Model Hard Floor (1472 MiB), NEVER below!
            hw.vm_pressure_level = 4
            a2 = await ctrl.evaluate(pool, hw, now=106.0)
            self.assertEqual(len(a2), 1)
            self.assertEqual(w.current_moe_cache_mib, 1472)

            # 3. Deadband (avail=5.5 GiB: above 4.0 OS floor, below 6.5 grow threshold) -> NO thrashing!
            hw.vm_pressure_level = 1
            hw.available_ram_gib = 5.5
            self.assertEqual(await ctrl.evaluate(pool, hw, now=200.0), [])
            self.assertEqual(w.current_moe_cache_mib, 1472)

            # 4. Ample headroom (avail=12 GiB >= 6.5 GiB): must hold for 30s hysteresis before growing +1024 MiB
            hw.available_ram_gib = 12.0
            self.assertEqual(await ctrl.evaluate(pool, hw, now=210.0), [])  # starts timer
            self.assertEqual(await ctrl.evaluate(pool, hw, now=235.0), [])  # only 25s elapsed
            a3 = await ctrl.evaluate(pool, hw, now=241.0)                   # 31s elapsed -> +1024 MiB!
            self.assertEqual(len(a3), 1)
            self.assertEqual(a3[0]["action"], "grow")
            self.assertEqual(w.current_moe_cache_mib, 2496)

        asyncio.run(run())


class TestReleaseAndSafetyRegressions(unittest.TestCase):
    def test_issue1_doctor_detects_broken_binary_and_rpath_issues(self):
        """Issue 1: doctor detects dyld-broken binaries (rc=1) and flags hardcoded LC_RPATH / Homebrew dylibs."""
        with tempfile.TemporaryDirectory() as td:
            llama_dir = Path(td) / "llama.cpp"
            bin_dir = llama_dir / "build" / "bin"
            bin_dir.mkdir(parents=True)
            for b in ("llama-server", "llama-cli", "llama-completion", "llama-tokenize"):
                (bin_dir / b).write_bytes(b"fake")

            fake_fail = mock.Mock(
                returncode=134,
                stdout="",
                stderr="dyld[1234]: Library not loaded: @rpath/libllama-server-impl.dylib\n",
            )
            with mock.patch("macflash_pkg.cli.subprocess.run", return_value=fake_fail):
                status, broken, reloc = _check_binary_runtime(bin_dir / "llama-server")
                self.assertTrue(broken)
                self.assertFalse(reloc)
                self.assertIn("BROKEN", status)
                self.assertIn("libllama-server-impl.dylib", status)

                args = build_parser().parse_args(["doctor", "--llama-dir", str(llama_dir)])
                with mock.patch("sys.stdout", new_callable=io.StringIO):
                    self.assertEqual(cmd_doctor(args), 1)

            # Binary runs on build machine, but still embeds hardcoded LC_RPATH and Homebrew OpenSSL
            fake_ok = mock.Mock(returncode=0, stdout="version: 1.1.1\n", stderr="")
            with mock.patch("macflash_pkg.cli.subprocess.run", return_value=fake_ok), \
                 mock.patch("macflash_pkg.cli.platform.system", return_value="Darwin"), \
                 mock.patch("macflash_pkg.cli.shutil.which", return_value="/usr/bin/otool"), \
                 mock.patch(
                     "macflash_pkg.cli._inspect_macho_binary",
                     return_value=(
                         ["/build/machine/llama.cpp/build/bin"],
                         [],
                         ["/build/machine/llama.cpp/build/bin"],
                         ["/opt/homebrew/opt/openssl@4/lib/libssl.4.dylib"],
                     ),
                 ):
                status, broken, reloc = _check_binary_runtime(bin_dir / "llama-server")
                self.assertFalse(broken)
                self.assertFalse(reloc)
                self.assertIn("non-relocatable", status)

                strict_args = build_parser().parse_args(["doctor", "--strict", "--llama-dir", str(llama_dir)])
                with mock.patch("sys.stdout", new_callable=io.StringIO):
                    self.assertEqual(cmd_doctor(strict_args), 1)

            # Clean relocatable @loader_path binary passes doctor --strict with rc=0
            with mock.patch("macflash_pkg.cli.subprocess.run", return_value=fake_ok), \
                 mock.patch("macflash_pkg.cli.platform.system", return_value="Darwin"), \
                 mock.patch("macflash_pkg.cli.shutil.which", return_value="/usr/bin/otool"), \
                 mock.patch("macflash_pkg.cli._inspect_macho_binary", return_value=(["@loader_path"], [], [], [])):
                status, broken, reloc = _check_binary_runtime(bin_dir / "llama-server")
                self.assertFalse(broken)
                self.assertTrue(reloc)
                self.assertEqual(status, "READY (relocatable)")

                strict_args = build_parser().parse_args(["doctor", "--strict", "--llama-dir", str(llama_dir)])
                with mock.patch("sys.stdout", new_callable=io.StringIO):
                    self.assertEqual(cmd_doctor(strict_args), 0)

    def test_issue2_rm_refuses_ambiguous_duplicate_gguf_name_and_duplicate_filename(self):
        """Issue 2: Two quants sharing GGUF general.name (or same filename) must NEVER delete first match."""
        with tempfile.TemporaryDirectory() as td:
            managed_root = Path(td) / "managed"
            q1 = managed_root / "Qwen4-UD-IQ4_XS.gguf"
            q2 = managed_root / "Qwen4-UD-Q4_K_XL.gguf"
            _write_gguf_with_name(q1, "Qwen4-35B-A3B", b"quant-iq4")
            _write_gguf_with_name(q2, "Qwen4-35B-A3B", b"quant-q4xl")
            cfg = {"model_dirs": [str(managed_root)], "models": {}}

            # Querying the shared GGUF general.name MUST be refused as ambiguous; BOTH files survive!
            ok_amb, msg_amb = remove_managed_model(
                "Qwen4-35B-A3B", cfg=cfg, managed_root=managed_root, include_external=False
            )
            self.assertFalse(ok_amb)
            self.assertIn("ambiguous", msg_amb.lower())
            self.assertIn("qwen4-ud-iq4_xs", msg_amb)
            self.assertIn("qwen4-ud-q4_k_xl", msg_amb)
            self.assertTrue(q1.exists())
            self.assertTrue(q2.exists())

            # Router also refuses ambiguous shared GGUF name instead of picking first
            recs = discover_models(cfg=cfg, include_external=False, managed_root=managed_root)
            with self.assertRaises(AmbiguousModelError):
                route_model(recs, {}, "/v1/chat/completions", "Qwen4-35B-A3B")

            # Exact unique ID deletes ONLY the targeted quant
            ok_one, _ = remove_managed_model(
                "qwen4-ud-iq4_xs", cfg=cfg, managed_root=managed_root, include_external=False
            )
            self.assertTrue(ok_one)
            self.assertFalse(q1.exists())
            self.assertTrue(q2.exists())

            # Duplicate filename across subdirectories: both get disambiguated IDs
            f1 = managed_root / "dir_a" / "shared.gguf"
            f2 = managed_root / "dir_b" / "shared.gguf"
            _write_gguf_with_name(f1, "SharedA", b"file-a-bytes")
            _write_gguf_with_name(f2, "SharedB", b"file-b-bytes-longer")
            recs2 = discover_models(cfg=cfg, include_external=False, managed_root=managed_root)
            shared_ids = sorted(mid for mid in recs2 if mid.startswith("shared-"))
            self.assertEqual(len(shared_ids), 2)
            self.assertNotIn("shared", recs2)

            for ambiguous_q in ("shared", "shared.gguf"):
                ok_d, msg_d = remove_managed_model(
                    ambiguous_q, cfg=cfg, managed_root=managed_root, include_external=False
                )
                self.assertFalse(ok_d)
                self.assertIn("ambiguous", msg_d.lower())
                self.assertTrue(f1.exists())
                self.assertTrue(f2.exists())

            ok_id, _ = remove_managed_model(
                shared_ids[0], cfg=cfg, managed_root=managed_root, include_external=False
            )
            self.assertTrue(ok_id)
            self.assertEqual(sum(1 for p in (f1, f2) if p.exists()), 1)

    def test_issue3a_controller_recovers_prefix_cache_despite_slot_alignment_gap(self):
        """Issue 3a: 5888 MiB planned vs 5885 MiB actual C++ slot max MUST still recover 512 MiB prefix cache."""
        for report_max in (True, False):
            with self.subTest(report_max=report_max):
                hw = _make_hw(24.0)
                hw.available_ram_gib = 18.0

                class _SlotAlignedBackend(_FakeBackend):
                    async def adjust_memory(self, handle, *, cache_ram_mib=None, moe_cache_mib=None):
                        if cache_ram_mib is not None:
                            handle.current_cache_ram_mib = int(cache_ram_mib)
                        if moe_cache_mib is not None:
                            # Simulate C++ whole-slot floor: max 5885 MiB for 5888 MiB plan (3 MiB gap)
                            clamped = min(5885, max(1470, int(moe_cache_mib) - (2 if int(moe_cache_mib) < 5885 else 0)))
                            handle.current_moe_cache_mib = clamped
                        res = {
                            "ok": True,
                            "moe_active_mib": handle.current_moe_cache_mib,
                        }
                        if report_max:
                            res["moe_max_mib"] = 5885
                        return res

                backend = _SlotAlignedBackend()
                pool = EnginePool(backend, budget_ratio=0.68)
                ctrl = DynamicMemoryController(
                    shrink_cooldown_s=5.0, grow_hysteresis_s=30.0, grow_margin_gib=2.5, grow_step_mib=1024
                )
                m = _make_model(
                    arch="qwen4exp",
                    n_layers=40,
                    n_kv_layers=10,
                    n_ssm_layers=30,
                    non_moe_gpu_bytes=2048 * MIB,
                    moe_layer_bytes={i: 416 * MIB for i in range(40)},
                    total_disk_bytes=30 * GIB,
                )
                rec = ModelRecord(id="qwen4", info=m, source="managed", managed=True)

                def plan_factory(r: ModelRecord):
                    pl = build_plan(hw, r.info)
                    pl.est_phys_gib = 9.0
                    pl.moe_cache_mib = 5888
                    pl.min_moe_cache_mib = 1472
                    pl.cache_ram_mib = 512
                    pl.cache_ssd_mib = 16384
                    return hw, pl

                async def run():
                    await pool.preload(rec, plan_factory)
                    w = pool.workers["qwen4"]

                    # Shrink under pressure -> cram drops to 0, MoE drops to ~2558 MiB
                    hw.available_ram_gib = 3.0
                    hw.vm_pressure_level = 2
                    a_shrink = await ctrl.evaluate(pool, hw, now=100.0)
                    self.assertEqual(len(a_shrink), 1)
                    self.assertEqual(w.current_cache_ram_mib, 0)
                    self.assertLess(w.current_moe_cache_mib, 3000)

                    # Sustained high headroom -> grow MoE back to 5885 MiB AND recover cram back to 512 MiB!
                    hw.available_ram_gib = 14.0
                    hw.vm_pressure_level = 1
                    t = 200.0
                    await ctrl.evaluate(pool, hw, now=t)  # start hysteresis timer
                    for _ in range(10):
                        t += 31.0
                        await ctrl.evaluate(pool, hw, now=t)

                    self.assertEqual(w.current_moe_cache_mib, 5885)
                    self.assertEqual(w.max_moe_cache_mib, 5885)
                    self.assertEqual(w.current_cache_ram_mib, 512)

                    # Fully converged: subsequent ticks emit NO spurious grow actions
                    t += 31.0
                    self.assertEqual(await ctrl.evaluate(pool, hw, now=t), [])

                asyncio.run(run())

    def test_issue3b_cli_serve_run_bench_enforce_single_model_budget(self):
        """Issue 3b: Direct CLI `serve`, `run`, and `bench` MUST block over-budget configs before launch."""
        qwen4 = _make_model(
            arch="qwen4exp",
            n_layers=40,
            n_kv_layers=10,
            n_ssm_layers=30,
            ctx_train=1048576,
            non_moe_gpu_bytes=2048 * MIB,
            moe_layer_bytes={i: 416 * MIB for i in range(40)},
            total_disk_bytes=30 * GIB,
        )
        parser = build_parser()

        for ram_s, profile in (("16", "balanced"), ("24", "eco")):
            hw = _make_hw(float(ram_s))
            with mock.patch("macflash_pkg.cli.probe_hardware", return_value=hw), \
                 mock.patch("macflash_pkg.cli.inspect_gguf", return_value=qwen4), \
                 mock.patch("macflash_pkg.cli.os.execv") as m_execv, \
                 mock.patch("macflash_pkg.cli.subprocess.call") as m_call:

                # serve (flags before model so argparse.REMAINDER does not swallow them)
                srv_args = parser.parse_args(["serve", "--ram-gib", ram_s, "--profile", profile, "--ctx", "1048576", "/tmp/qwen4.gguf"])
                err_buf = io.StringIO()
                with mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch("sys.stderr", err_buf):
                    rc_srv = cmd_serve_or_run(srv_args, "serve")
                self.assertEqual(rc_srv, 1)
                self.assertIn("budget", err_buf.getvalue().lower())
                m_execv.assert_not_called()

                # run
                run_args = parser.parse_args(["run", "--ram-gib", ram_s, "--profile", profile, "--ctx", "1048576", "/tmp/qwen4.gguf"])
                err_buf = io.StringIO()
                with mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch("sys.stderr", err_buf):
                    rc_run = cmd_serve_or_run(run_args, "run")
                self.assertEqual(rc_run, 1)
                self.assertIn("budget", err_buf.getvalue().lower())
                m_execv.assert_not_called()

                # bench
                ben_args = parser.parse_args(["bench", "/tmp/qwen4.gguf", "--ram-gib", ram_s, "--profile", profile, "--ctx", "1048576"])
                err_buf = io.StringIO()
                with mock.patch("sys.stdout", new_callable=io.StringIO), mock.patch("sys.stderr", err_buf):
                    rc_ben = cmd_bench(ben_args)
                self.assertEqual(rc_ben, 1)
                self.assertIn("budget", err_buf.getvalue().lower())
                m_call.assert_not_called()

        # Also verify over-RAM dense model with huge KV cache > target_metal_mib marks fits_budget=False
        dense = _make_model(
            arch="llama",
            n_layers=32,
            n_kv_layers=32,
            n_head_kv=8,
            head_k=128,
            head_v=128,
            ctx_train=1048576,
            n_experts=0,
            n_expert_used=0,
            moe_layer_bytes={},
            non_moe_gpu_bytes=20 * GIB,
            total_disk_bytes=20 * GIB,
        )
        pl_dense_1m = build_plan(_make_hw(16.0), dense, ctx_arg="1048576")
        self.assertFalse(pl_dense_1m.fits_budget)
        self.assertIn("non-offloadable", pl_dense_1m.budget_error.lower())


if __name__ == "__main__":
    unittest.main()
