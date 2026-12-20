"""Unit & regression tests for MacFlash (Qwen4-35B-A3B single-model planner, pull, elastic guard, CLI)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from macflash_pkg import cli, planner
from macflash_pkg.cache_manager import prompt_cache_namespace
from macflash_pkg.cli import (
    _check_binary_runtime,
    build_parser,
    cmd_bench,
    cmd_doctor,
    cmd_install,
    cmd_serve_or_run,
    find_default_model,
)
from macflash_pkg.elastic import ElasticMemoryGuard, post_memory_control
from macflash_pkg.gguf import GGUFModelInfo, discover_shards, inspect_gguf, is_auxiliary_gguf
from macflash_pkg.hardware import GIB, MIB, HardwareInfo, compute_os_reserve_gib, parse_vm_stat_available_bytes
from macflash_pkg.planner import (
    BUILTIN_QWEN4_40L_PINS,
    _load_calibrated_pins,
    build_llama_args,
    build_plan,
    check_plan_budget,
)
from macflash_pkg.pull import (
    DEFAULT_QWEN4_REPO,
    MODEL_ALIASES,
    download_file_resumable,
    group_repo_ggufs,
    pull_model,
    resolve_repo_and_quant,
    select_best_quant,
)


def _make_hw(ram_gib: float, pressure: int = 1, available_ram_gib: float | None = None) -> HardwareInfo:
    ratio = 0.74 if ram_gib <= 24.5 else (0.75 if ram_gib <= 96.5 else 0.80)
    chip = "Apple M4" if ram_gib <= 16.5 else ("Apple M4 Pro" if ram_gib <= 48.5 else "Apple M4 Max")
    hw = HardwareInfo(
        chip=chip,
        macos_version="15.0",
        ram_bytes=int(ram_gib * GIB),
        metal_rec_bytes=int(ram_gib * GIB * ratio),
        metal_probed=True,
        swap_used_mib=0.0,
        vm_pressure_level=pressure,
    )
    if available_ram_gib is not None:
        hw.available_ram_gib = available_ram_gib
    return hw


def _make_qwen4(**kwargs) -> GGUFModelInfo:
    defaults = dict(
        primary_path=Path("/tmp/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        shards=[
            Path("/tmp/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
            Path("/tmp/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
        ],
        arch="qwen4exp",
        name="Qwen4-35B-A3B",
        n_layers=40,
        n_experts=256,
        n_expert_used=8,
        ctx_train=262144,
        n_embd=2048,
        n_head_kv=2,
        head_k=256,
        head_v=256,
        n_kv_layers=10,
        n_ssm_layers=30,
        has_mtp=True,
        engram_bytes=11 * GIB,
        non_moe_gpu_bytes=2880 * MIB,
        moe_layer_bytes={i: 416 * MIB for i in range(40)},
        total_disk_bytes=int(29.84 * GIB),
    )
    defaults.update(kwargs)
    return GGUFModelInfo(**defaults)


def _write_minimal_gguf(path: Path, arch: str = "qwen4exp", payload: bytes = b"") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = b"general.architecture"
    val = arch.encode("utf-8")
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


class TestHardwareTelemetry(unittest.TestCase):
    def test_vm_stat_parsing_and_os_reserve_tiers(self):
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
        self.assertEqual(compute_os_reserve_gib(32.0), 4.5)
        self.assertEqual(compute_os_reserve_gib(64.0), 5.5)


class TestGGUFInspector(unittest.TestCase):
    def test_incomplete_sharded_gguf_raises(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            _write_minimal_gguf(p1)
            with self.assertRaises(FileNotFoundError):
                discover_shards(p1)

    def test_complete_shards_discovered_in_order(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            p2 = Path(td) / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            _write_minimal_gguf(p1)
            _write_minimal_gguf(p2)
            self.assertEqual(discover_shards(p1), [p1, p2])

    def test_auxiliary_gguf_filter(self):
        self.assertTrue(is_auxiliary_gguf("MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf"))
        self.assertTrue(is_auxiliary_gguf("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"))
        self.assertFalse(is_auxiliary_gguf("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))

    def test_cli_preserves_hf_snapshot_symlink_filenames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            blobs = root / "blobs"
            snap = root / "snapshots/abc"
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            b1 = blobs / "sha256-aaa"
            b2 = blobs / "sha256-bbb"
            _write_minimal_gguf(b1)
            _write_minimal_gguf(b2)
            s1 = snap / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            s2 = snap / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            s1.symlink_to(b1)
            s2.symlink_to(b2)
            args = build_parser().parse_args(["plan", str(s1)])
            pl = cli._make_plan(args)
            self.assertEqual(len(pl.model.shards), 2)
            self.assertEqual(pl.model.primary_path.name, s1.name)


class TestQwen4Planner(unittest.TestCase):
    def test_qwen4_across_ram_tiers(self):
        qwen4 = _make_qwen4()

        pl16 = build_plan(_make_hw(16.0), qwen4, profile="balanced")
        self.assertTrue(pl16.fits_budget)
        self.assertTrue(pl16.use_cmoe)
        self.assertEqual(pl16.ctx_size, 65536)
        self.assertFalse(pl16.use_mtp)
        self.assertEqual(len(pl16.pinned_layers), 5)
        self.assertEqual(pl16.moe_cache_mib, 3648)

        pl24 = build_plan(_make_hw(24.0), qwen4, profile="balanced")
        self.assertTrue(pl24.fits_budget)
        self.assertTrue(pl24.use_cmoe)
        self.assertEqual(pl24.ctx_size, 262144)
        self.assertTrue(pl24.use_mtp)
        self.assertEqual(len(pl24.pinned_layers), 8)
        self.assertEqual(pl24.moe_cache_mib, 5888)
        self.assertEqual(pl24.min_moe_cache_mib, 3584)
        self.assertGreater(pl24.est_decode_tps, 25.0)
        # No experimental warning for qwen4exp
        self.assertFalse(any("Experimental:" in n for n in pl24.notes))

        pl32 = build_plan(_make_hw(32.0), qwen4, profile="balanced")
        self.assertTrue(pl32.fits_budget)
        self.assertTrue(pl32.use_cmoe)
        self.assertEqual(pl32.ctx_size, 262144)
        self.assertEqual(len(pl32.pinned_layers), 12)
        self.assertGreaterEqual(pl32.ideal_moe_cache_mib, 9000)
        # Pure model physics floor (3136 MiB for 28 unpinned layers), NOT inflated by 60% of static
        self.assertEqual(pl32.min_moe_cache_mib, 3136)
        self.assertLess(pl32.min_moe_cache_mib, pl24.min_moe_cache_mib)

        for ram in (36.0, 48.0, 64.0, 128.0):
            pl = build_plan(_make_hw(ram), qwen4, profile="balanced")
            self.assertTrue(pl.fits_budget)
            self.assertFalse(pl.use_cmoe)
            self.assertFalse(pl.use_fit_on)
            self.assertEqual(pl.ctx_size, 262144)
            self.assertGreater(pl.est_decode_tps, 40.0)

    def test_soft_convergence_warns_but_allows_non_qwen4_gguf(self):
        other = _make_qwen4(
            arch="qwen3moe",
            name="OtherMoE",
            engram_bytes=0,
            n_layers=32,
            n_kv_layers=32,
            n_ssm_layers=0,
            n_experts=128,
            moe_layer_bytes={i: 512 * MIB for i in range(32)},
        )
        pl = build_plan(_make_hw(24.0), other, profile="balanced")
        self.assertTrue(pl.fits_budget)
        self.assertTrue(any("Experimental:" in n and "qwen3moe" in n for n in pl.notes))

    def test_fused_gate_up_pin_regex_and_default_qwen4_alias(self):
        qwen4 = _make_qwen4(has_fused_gate_up=True)
        pl = build_plan(_make_hw(24.0), qwen4, pin_layers_arg="1,5,9")
        self.assertTrue(pl.use_cmoe)
        self.assertIn(r"ffn_(gate|up|down|gate_up)_exps\.weight=MTL0", pl.ot_spec)
        with tempfile.TemporaryDirectory() as td:
            cmd = build_llama_args(
                pl, "serve", Path("/tmp/llama"),
                slot_dir=Path(td) / "slots",
                prompt_cache_dir=Path(td) / "pc",
            )
            self.assertEqual(cmd[cmd.index("--alias") + 1], "qwen4-35b-a3b")
            self.assertIn("--cache-ssd-dir", cmd)
            self.assertIn("--metrics", cmd)

    def test_single_model_budget_blocks_1m_context_on_16g_and_24g_eco(self):
        qwen4 = _make_qwen4(ctx_train=1048576)
        pl16_64k = build_plan(_make_hw(16.0), qwen4, profile="balanced", ctx_arg="65536")
        self.assertTrue(pl16_64k.fits_budget)

        pl16_1m = build_plan(_make_hw(16.0), qwen4, profile="balanced", ctx_arg="1048576")
        self.assertFalse(pl16_1m.fits_budget)
        self.assertFalse(check_plan_budget(pl16_1m)[0])

        pl24_eco_1m = build_plan(_make_hw(24.0), qwen4, profile="eco", ctx_arg="1048576")
        self.assertFalse(pl24_eco_1m.fits_budget)
        self.assertFalse(check_plan_budget(pl24_eco_1m)[0])

    def test_host_aware_cold_start_tightens_with_basic_floor_and_os_reserve(self):
        qwen4 = _make_qwen4()
        pl_clean = build_plan(_make_hw(24.0, available_ram_gib=19.0), qwen4)
        self.assertEqual(pl_clean.moe_cache_mib, 5888)
        self.assertEqual(pl_clean.min_moe_cache_mib, 3584)
        self.assertTrue(pl_clean.fits_budget)

        # Moderate RAM pressure: tightens cleanly above Basic floor and still fits
        pl_mid = build_plan(_make_hw(24.0, available_ram_gib=12.0), qwen4)
        self.assertEqual(pl_mid.cache_ram_mib, 0)
        self.assertLess(pl_mid.moe_cache_mib, pl_clean.moe_cache_mib)
        self.assertGreaterEqual(pl_mid.moe_cache_mib, pl_clean.min_moe_cache_mib)
        self.assertTrue(pl_mid.fits_budget)
        self.assertTrue(pl_mid.host_tightened)

        # Severe RAM pressure: stops at Basic floor and refuses to protect OS reserve
        pl_tight = build_plan(_make_hw(24.0, available_ram_gib=7.5), qwen4)
        self.assertEqual(pl_tight.cache_ram_mib, 0)
        self.assertEqual(pl_tight.moe_cache_mib, pl_clean.min_moe_cache_mib)
        self.assertFalse(pl_tight.fits_budget)
        self.assertIn("reserved for macOS", pl_tight.budget_error)

    def test_pressure_drops_cram_and_never_increases_auto_batch(self):
        qwen4 = _make_qwen4()
        normal = build_plan(_make_hw(24.0, pressure=1), qwen4)
        pressure = build_plan(_make_hw(24.0, pressure=2), qwen4)
        self.assertEqual(pressure.cache_ram_mib, 0)
        self.assertGreater(pressure.cache_ssd_mib, 0)
        self.assertLessEqual(pressure.n_batch, normal.n_batch)
        self.assertEqual(build_plan(_make_hw(24.0, pressure=2), qwen4, batch_override=24576).n_batch, 24576)

    def test_legacy_biased_pin_file_rejected_on_load(self):
        qwen4 = _make_qwen4()
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            bad_pin = pdir / f"{qwen4.fingerprint}.json"
            bad_pin.write_text(json.dumps({
                "source": "online-auto-learn",
                "tokens_observed": 256,
                "ranked_layers": list(range(32)),  # only 32/40 layers (< 90%)
            }), encoding="utf-8")
            layers, src = _load_calibrated_pins(qwen4, pins_dir=pdir)
            self.assertEqual(src, "builtin-qwen4-entropy")
            self.assertEqual(layers, BUILTIN_QWEN4_40L_PINS)


class TestAutoQuant(unittest.TestCase):
    def test_qwen4_default_aliases_and_pareto_selection(self):
        self.assertEqual(resolve_repo_and_quant("qwen4-35b"), (DEFAULT_QWEN4_REPO, None))
        self.assertEqual(resolve_repo_and_quant("qwen4:UD-Q4_K_XL"), (DEFAULT_QWEN4_REPO, "UD-Q4_K_XL"))
        self.assertEqual(set(MODEL_ALIASES.keys()), {"qwen4-35b", "qwen4"})

        tree = [
            {"type": "file", "path": "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "size": int(0.22 * GIB)},
            {"type": "file", "path": "MTP/mtp-Qwen4-35B-A3B-BF16.gguf", "size": int(3.51 * GIB)},
            {"type": "file", "path": "MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf", "size": int(1.68 * GIB)},
            {"type": "file", "path": "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "size": int(16.03 * GIB)},
            {"type": "file", "path": "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "size": int(10.73 * GIB)},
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

        # Strictly monotonic across all Mac RAM tiers (16–128 GB): always defaults to UD-IQ4_XS (29.84 GiB)
        for ram in (16.0, 18.0, 24.0, 32.0, 36.0, 48.0, 64.0, 128.0):
            chosen = select_best_quant(variants, _make_hw(ram), DEFAULT_QWEN4_REPO)
            assert chosen is not None
            self.assertEqual(chosen.quant, "UD-IQ4_XS", f"Unexpected quant on {ram} GB")
            self.assertEqual(len(chosen.files), 2)

        # Explicit user overrides still work verbatim
        self.assertEqual(select_best_quant(variants, _make_hw(16.0), DEFAULT_QWEN4_REPO, "UD-IQ3_XXS").quant, "UD-IQ3_XXS")
        self.assertEqual(select_best_quant(variants, _make_hw(24.0), DEFAULT_QWEN4_REPO, "UD-Q4_K_XL").quant, "UD-Q4_K_XL")
        self.assertEqual(select_best_quant(variants, _make_hw(64.0), DEFAULT_QWEN4_REPO, "Q8_0").quant, "Q8_0")

    def test_shard_grouping_edge_cases(self):
        unrelated = [
            {"path": "same/left-Q4_K_M-00001-of-00002.gguf", "type": "file", "size": 500},
            {"path": "same/right-Q4_K_M-00002-of-00002.gguf", "type": "file", "size": 500},
        ]
        self.assertEqual(group_repo_ggufs(unrelated)[0], [])

        mixed = [
            {"type": "file", "size": 100, "path": "same/a-Q4_K_M-00001-of-00002.gguf"},
            {"type": "file", "size": 100, "path": "same/a-Q4_K_M-00002-of-00002.gguf"},
            {"type": "file", "size": 100, "path": "same/a-Q4_K_M-00001-of-00003.gguf"},
            {"type": "file", "size": 100, "path": "same/b-Q4_K_M.gguf"},
        ]
        variants, _ = group_repo_ggufs(mixed)
        self.assertEqual(sorted(v.total_bytes for v in variants), [100, 200])

    def test_soft_convergence_notice_on_non_qwen4_pull(self):
        tree = [{"type": "file", "path": "Other-IQ4_XS.gguf", "size": 10 * GIB}]
        buf = io.StringIO()
        with mock.patch("macflash_pkg.pull.fetch_repo_tree", return_value=tree), \
             contextlib.redirect_stdout(buf):
            pull_model("org/Other-Model-GGUF", _make_hw(24.0), dry_run=True)
        out = buf.getvalue()
        self.assertIn("experimental mode", out)
        self.assertIn("IQ4_XS", out)

    def test_resumable_download_handles_range_200_and_206(self):
        full_data = b"0123456789ABCDEF"

        class _FakeResp:
            def __init__(self, status: int, body: bytes, headers: dict[str, str]):
                self.status = status
                self._buf = io.BytesIO(body)
                self.headers = headers

            def read(self, n: int = -1) -> bytes:
                return self._buf.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "model.gguf"
            part = Path(td) / "model.gguf.part"

            # Case 1: Server ignores Range (HTTP 200) -> overwrites from byte 0
            part.write_bytes(b"0123")
            with mock.patch(
                "urllib.request.urlopen",
                return_value=_FakeResp(200, full_data, {"Content-Length": str(len(full_data))}),
            ), contextlib.redirect_stdout(io.StringIO()):
                download_file_resumable("https://example.invalid/m.gguf", dest, expected_size=len(full_data))
            self.assertEqual(dest.read_bytes(), full_data)

            # Case 2: Valid HTTP 206 resumes cleanly
            dest.unlink()
            part.write_bytes(full_data[:6])
            with mock.patch(
                "urllib.request.urlopen",
                return_value=_FakeResp(
                    206, full_data[6:],
                    {"Content-Range": f"bytes 6-{len(full_data)-1}/{len(full_data)}"},
                ),
            ), contextlib.redirect_stdout(io.StringIO()):
                download_file_resumable("https://example.invalid/m.gguf", dest, expected_size=len(full_data))
            self.assertEqual(dest.read_bytes(), full_data)

            # Case 3: Mismatched Content-Range raises
            dest.unlink()
            part.write_bytes(full_data[:6])
            with mock.patch(
                "urllib.request.urlopen",
                return_value=_FakeResp(206, full_data[2:], {"Content-Range": "bytes 2-15/16"}),
            ), self.assertRaises(RuntimeError):
                download_file_resumable("https://example.invalid/m.gguf", dest, expected_size=len(full_data))


class TestCacheCompatibility(unittest.TestCase):
    def test_cache_namespace_isolates_mtp_ctx_and_model_version(self):
        hw = _make_hw(24.0)
        m_v1 = _make_qwen4(content_fingerprint="fp-v1")
        m_v2 = _make_qwen4(content_fingerprint="fp-v2")
        p_mtp_on = build_plan(hw, m_v1, mtp_arg="on")
        p_mtp_off = build_plan(hw, m_v1, mtp_arg="off")
        p_ctx_32k = build_plan(hw, m_v1, ctx_arg="32768", mtp_arg="on")
        p_v2 = build_plan(hw, m_v2, mtp_arg="on")

        ns = {
            prompt_cache_namespace(p_mtp_on),
            prompt_cache_namespace(p_mtp_off),
            prompt_cache_namespace(p_ctx_32k),
            prompt_cache_namespace(p_v2),
        }
        self.assertEqual(len(ns), 4)


class TestElasticMemoryGuard(unittest.TestCase):
    def test_aimd_shrink_backend_floor_latch_and_alignment_gap_cram_recovery(self):
        hw_clean = _make_hw(24.0, available_ram_gib=19.0)
        plan = build_plan(hw_clean, _make_qwen4(), profile="balanced")
        self.assertEqual(plan.moe_cache_mib, 5888)
        self.assertEqual(plan.min_moe_cache_mib, 3584)
        self.assertEqual(plan.cache_ram_mib, 512)

        calls: list[dict] = []

        def fake_adjust(payload: dict) -> dict:
            calls.append(dict(payload))
            res = {"ok": True}
            if "moe_cache_mib" in payload:
                req = payload["moe_cache_mib"]
                # Simulate real C++ slot alignment: 3584 -> 3668 floor, 5888 -> 5885 max!
                if req <= 3668:
                    res["moe_active_mib"] = 3668
                elif req >= 5885:
                    res["moe_active_mib"] = 5885
                else:
                    res["moe_active_mib"] = req
                res["moe_max_mib"] = 5885
            if "cache_ram_mib" in payload:
                res["cache_ram_mib"] = payload["cache_ram_mib"]
            return res

        guard = ElasticMemoryGuard(
            plan,
            adjust_fn=fake_adjust,
            shrink_cooldown_s=5.0,
            grow_hysteresis_s=30.0,
            grow_margin_gib=2.5,
            grow_step_mib=1024,
        )

        # 1. Severe pressure shrinks cram -> 0 and MoE -> 3668 (latched backend floor!)
        act1 = guard.step(_make_hw(24.0, pressure=4, available_ram_gib=3.0), now=100.0)
        self.assertIsNotNone(act1)
        self.assertEqual(act1["action"], "shrink")
        self.assertEqual(guard.current_cache_ram_mib, 0)
        self.assertEqual(guard.current_moe_cache_mib, 3668)
        self.assertEqual(guard.backend_min_moe_cache_mib, 3668)
        self.assertEqual(len(calls), 1)

        # 2. Continued pressure after cooldown MUST NOT send repeated shrink requests (backend floor latched!)
        act2 = guard.step(_make_hw(24.0, pressure=4, available_ram_gib=3.0), now=110.0)
        self.assertIsNone(act2)
        self.assertEqual(len(calls), 1)

        # 3. Deadband (avail=5.0 < 4.0 + 2.5) holds steady
        self.assertIsNone(guard.step(_make_hw(24.0, pressure=1, available_ram_gib=5.0), now=150.0))

        # 4. Sustained headroom grows MoE back to 5885 (slot-aligned max), then recovers 512 MiB cram!
        hw_ok = _make_hw(24.0, pressure=1, available_ram_gib=14.0)
        self.assertIsNone(guard.step(hw_ok, now=200.0))  # starts hysteresis timer
        act_g1 = guard.step(hw_ok, now=231.0)
        self.assertEqual(act_g1["action"], "grow")
        self.assertEqual(guard.current_moe_cache_mib, 4692)
        act_g2 = guard.step(hw_ok, now=262.0)
        self.assertEqual(act_g2["action"], "grow")
        self.assertEqual(guard.current_moe_cache_mib, 5716)
        act_g3 = guard.step(hw_ok, now=293.0)
        self.assertEqual(act_g3["action"], "grow")
        self.assertEqual(guard.current_moe_cache_mib, 5885)
        self.assertEqual(guard.max_moe_cache_mib, 5885)

        # Next grow tick MUST recover 512 MiB RAM prefix cache despite 5885 vs 5888 alignment gap!
        act_cram = guard.step(hw_ok, now=324.0)
        self.assertIsNotNone(act_cram)
        self.assertEqual(act_cram["action"], "grow")
        self.assertEqual(guard.current_cache_ram_mib, 512)

    def test_failed_resize_keeps_ceiling_and_retries(self):
        plan = build_plan(_make_hw(24.0, available_ram_gib=19.0), _make_qwen4())
        fail_once = [True]

        def flaky_adjust(payload: dict) -> dict:
            if fail_once[0]:
                fail_once[0] = False
                return {"ok": False, "error": "timeout"}
            return {"ok": True, "moe_active_mib": payload.get("moe_cache_mib", 5888), "moe_max_mib": 5888}

        guard = ElasticMemoryGuard(plan, adjust_fn=flaky_adjust, grow_hysteresis_s=30.0)
        guard.current_moe_cache_mib = 4864
        hw_ok = _make_hw(24.0, pressure=1, available_ram_gib=16.0)
        self.assertIsNone(guard.step(hw_ok, now=10.0))
        # First grow fails -> ceiling stays 5888 and current stays 4864
        self.assertIsNone(guard.step(hw_ok, now=41.0))
        self.assertEqual(guard.max_moe_cache_mib, 5888)
        self.assertEqual(guard.current_moe_cache_mib, 4864)
        # Next tick retries and succeeds
        act = guard.step(hw_ok, now=46.0)
        self.assertIsNotNone(act)
        self.assertEqual(guard.current_moe_cache_mib, 5888)

    def test_post_memory_control_handles_split_header_and_body(self):
        import http.client

        body = b'{"ok":true,"moe_active_mib":3668,"moe_max_mib":5885}'
        chunks = [
            f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode(),
            body[:15],
            body[15:],
        ]

        class _ChunkedStream(io.RawIOBase):
            def __init__(self, parts: list[bytes]):
                self._parts = list(parts)

            def readable(self) -> bool:
                return True

            def readinto(self, b: bytearray) -> int:
                if not self._parts:
                    return 0
                cur = self._parts.pop(0)
                n = min(len(b), len(cur))
                b[:n] = cur[:n]
                if n < len(cur):
                    self._parts.insert(0, cur[n:])
                return n

        class _FakeSock:
            def makefile(self, _mode: str):
                return io.BufferedReader(_ChunkedStream(chunks))

        resp = http.client.HTTPResponse(_FakeSock())
        resp.begin()

        class _FakeConn:
            def __init__(self, *_a, **_kw):
                pass

            def request(self, *_a, **_kw):
                pass

            def getresponse(self):
                return resp

            def close(self):
                pass

        with mock.patch("http.client.HTTPConnection", _FakeConn):
            res = post_memory_control("127.0.0.1", 8000, {"moe_cache_mib": 3584})
        self.assertTrue(res["ok"])
        self.assertEqual(res["moe_active_mib"], 3668)
        self.assertEqual(res["moe_max_mib"], 5885)

    def test_patch15_reservation_flags_and_elastic_full_recovery(self):
        # Tightened boot (12.0 GiB avail on 24 GB Mac): reserves ideal 5888 MiB, activates ~4416 MiB
        hw_boot = _make_hw(24.0, available_ram_gib=12.0)
        plan = build_plan(hw_boot, _make_qwen4(), profile="balanced")
        self.assertTrue(plan.fits_budget)
        self.assertTrue(plan.host_tightened)
        self.assertEqual(plan.ideal_moe_cache_mib, 5888)
        self.assertLess(plan.moe_cache_mib, 5888)
        self.assertGreaterEqual(plan.moe_cache_mib, 3584)
        self.assertEqual(plan.cache_ram_mib, 0)
        self.assertEqual(plan.ideal_cache_ram_mib, 512)

        with tempfile.TemporaryDirectory() as td:
            cmd = build_llama_args(
                plan, "serve", Path("/tmp/llama"),
                slot_dir=Path(td) / "slots",
                prompt_cache_dir=Path(td) / "pc",
            )
            self.assertEqual(cmd[cmd.index("--moe-cache-mib") + 1], "5888")
            self.assertIn("--moe-cache-initial-mib", cmd)
            self.assertEqual(cmd[cmd.index("--moe-cache-initial-mib") + 1], str(plan.moe_cache_mib))

        # Simulate Patch 15 live recovery when background apps close (avail -> 15.0 GiB)
        plan.moe_cache_mib = 4416
        backend_active = [4414]

        def fake_backend(payload: dict) -> dict:
            if "moe_cache_mib" in payload:
                req = payload["moe_cache_mib"]
                backend_active[0] = 5885 if req >= 5885 else req
            res = {"ok": True, "moe_active_mib": backend_active[0], "moe_max_mib": 5885}
            if "cache_ram_mib" in payload:
                res["cache_ram_mib"] = payload["cache_ram_mib"]
            return res

        guard = ElasticMemoryGuard(
            plan,
            adjust_fn=fake_backend,
            grow_hysteresis_s=30.0,
            grow_margin_gib=2.5,
            grow_step_mib=1024,
        )
        guard.sync_from_backend()
        self.assertEqual(guard.current_moe_cache_mib, 4414)
        self.assertEqual(guard.max_moe_cache_mib, 5885)

        hw_recovered = _make_hw(24.0, pressure=1, available_ram_gib=15.0)
        self.assertIsNone(guard.step(hw_recovered, now=0.0))  # starts hysteresis timer
        act30 = guard.step(hw_recovered, now=30.0)
        self.assertEqual(act30["action"], "grow")
        self.assertEqual(guard.current_moe_cache_mib, 5438)

        act60 = guard.step(hw_recovered, now=60.0)
        self.assertEqual(act60["action"], "grow")
        self.assertEqual(guard.current_moe_cache_mib, 5885)

        act90 = guard.step(hw_recovered, now=90.0)
        self.assertEqual(act90["action"], "grow")
        self.assertEqual(guard.current_cache_ram_mib, 512)


class TestCLIAndReleaseSafety(unittest.TestCase):
    def test_find_default_model_prefers_qwen4_shard_1_and_skips_aux(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_minimal_gguf(root / "MTP" / "mtp-Qwen4-35B-Q6_K.gguf")
            _write_minimal_gguf(root / "mmproj-F16.gguf")
            _write_minimal_gguf(root / "other" / "Other-Q4_K_M.gguf", arch="qwen3moe")
            p1 = root / "qwen4" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            p2 = root / "qwen4" / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            _write_minimal_gguf(p1)
            _write_minimal_gguf(p2)
            self.assertEqual(find_default_model(root), p1)

    def test_serve_run_bench_refuse_over_budget_before_launch(self):
        hw = _make_hw(16.0)
        qwen4 = _make_qwen4(ctx_train=1048576)
        bad = build_plan(hw, qwen4, ctx_arg="1048576")
        self.assertFalse(bad.fits_budget)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bins = root / "build/bin"
            bins.mkdir(parents=True)
            for exe in ("llama-server", "llama-cli", "llama-completion"):
                (bins / exe).touch()
            for mode in ("run", "serve", "bench"):
                args = build_parser().parse_args([mode, "--llama-dir", str(root), str(qwen4.primary_path)])
                if hasattr(args, "slot_dir"):
                    args.slot_dir = str(root / "slots")
                with mock.patch.object(cli, "_make_plan", return_value=bad), \
                     mock.patch("os.execv") as m_exec, \
                     mock.patch("subprocess.Popen") as m_popen, \
                     mock.patch("subprocess.call", return_value=0) as m_call, \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    rc = cmd_bench(args) if mode == "bench" else cmd_serve_or_run(args, mode)
                    self.assertEqual(rc, 1)
                    m_exec.assert_not_called()
                    m_popen.assert_not_called()
                    m_call.assert_not_called()

    def test_serve_uses_elastic_guard_unless_disabled(self):
        pl = build_plan(_make_hw(24.0, available_ram_gib=19.0), _make_qwen4())
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            srv_bin = root / "build/bin/llama-server"
            srv_bin.parent.mkdir(parents=True)
            srv_bin.touch()

            args = build_parser().parse_args(["serve", "--llama-dir", str(root), str(pl.model.primary_path)])
            args.slot_dir = str(root / "slots")
            with mock.patch.object(cli, "_make_plan", return_value=pl), \
                 mock.patch.object(cli, "_run_server_with_elastic_guard", return_value=0) as m_guard, \
                 mock.patch("os.execv") as m_exec, \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = cmd_serve_or_run(args, "serve")
            self.assertEqual(rc, 0)
            m_guard.assert_called_once()
            m_exec.assert_not_called()

            # --no-elastic bypasses guard and execs directly
            args_no = build_parser().parse_args(["serve", "--no-elastic", "--llama-dir", str(root), str(pl.model.primary_path)])
            args_no.slot_dir = str(root / "slots")
            with mock.patch.object(cli, "_make_plan", return_value=pl), \
                 mock.patch.object(cli, "_run_server_with_elastic_guard", return_value=0) as m_guard2, \
                 mock.patch("os.execv") as m_exec2, \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = cmd_serve_or_run(args_no, "serve")
            self.assertEqual(rc, 0)
            m_guard2.assert_not_called()
            m_exec2.assert_called_once()

    def test_doctor_detects_broken_binary_and_rpath_issues(self):
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "build/bin"
            bdir.mkdir(parents=True)
            fake_bin = bdir / "llama-server"
            fake_bin.write_text("#!/bin/sh\necho 'dyld: Library not loaded: @rpath/libllama.dylib' >&2\nexit 134\n")
            fake_bin.chmod(0o755)
            status, is_broken, is_reloc = _check_binary_runtime(fake_bin)
            self.assertTrue(is_broken)
            self.assertFalse(is_reloc)
            self.assertIn("Library not loaded", status)

            ok_bin = bdir / "llama-cli"
            ok_bin.write_text("#!/bin/sh\necho 'version: 1'\nexit 0\n")
            ok_bin.chmod(0o755)
            with mock.patch("platform.system", return_value="Darwin"), \
                 mock.patch("shutil.which", return_value="/usr/bin/otool"), \
                 mock.patch.object(
                     cli, "_inspect_macho_binary",
                     return_value=(["/Users/builder/llama/build/bin"], ["libllama.dylib"], ["/Users/builder/llama/build/bin"], []),
                 ):
                st2, br2, rel2 = _check_binary_runtime(ok_bin)
                self.assertFalse(br2)
                self.assertFalse(rel2)
                self.assertIn("non-relocatable", st2)

            args = build_parser().parse_args(["doctor", "--strict", "--llama-dir", str(td)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cmd_doctor(args), 1)

    def test_install_migrates_only_known_patch_and_preserves_local_edits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ll = root / "llama.cpp"
            ll.mkdir()

            def git(*args):
                return subprocess.check_output(["git", "-C", str(ll), *args])

            git("init", "-q")
            source = ll / "sample.cpp"
            source.write_text("base\n")
            git("add", "sample.cpp")
            git("-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false", "commit", "-qm", "base")
            base = git("rev-parse", "HEAD").decode().strip()
            source.write_text("new\n")
            new_patch = root / "update.patch"
            new_patch.write_bytes(git("diff"))
            source.write_text("old\n")
            known = hashlib.sha256(git("diff", "--binary", "HEAD")).hexdigest()

            args = build_parser().parse_args(["install", "--llama-dir", str(ll)])
            real_call = subprocess.check_call

            def skip_compile(cmd, *a, **kw):
                if cmd[0] == "cmake":
                    (ll / "build/bin").mkdir(parents=True, exist_ok=True)
                    return 0
                return real_call(cmd, *a, **kw)

            with mock.patch.object(cli, "PATCH_FILE", new_patch), \
                 mock.patch.object(cli, "LLAMA_BASE_COMMIT", base), \
                 mock.patch.object(cli, "LEGACY_PATCH_DIGESTS", {known}), \
                 mock.patch.object(cli.subprocess, "check_call", side_effect=skip_compile), \
                 contextlib.redirect_stderr(io.StringIO()), \
                 contextlib.redirect_stdout(io.StringIO()):
                source.write_text("old with local edits\n")
                self.assertNotEqual(cmd_install(args), 0)
                self.assertEqual(source.read_text(), "old with local edits\n")
                source.write_text("old\n")
                self.assertEqual(cmd_install(args), 0)
                self.assertEqual(source.read_text(), "new\n")
                self.assertEqual(cmd_install(args), 0)
                self.assertEqual(git("diff", "--cached"), b"")


if __name__ == "__main__":
    unittest.main()
