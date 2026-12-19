"""Additional regression cases for a MacFlash 0.2 checkout.

Run from the macflash repository root with python3 -B tests/test_macflash_integration_edges.py -v.
Uses the project's test fixtures, temporary mock GGUFs and fake backend.
No weights, network access, live model deletions or inference processes needed.
"""

import asyncio
import contextlib
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

REPO = Path(__file__).resolve().parents[1]
if not (REPO / "macflash_pkg").is_dir() or not (REPO / "tests/test_macflash_pkg.py").is_file():
    raise SystemExit("Run from the MacFlash checkout containing macflash_pkg and tests.")
sys.path[:0] = [str(REPO), str(REPO / "tests")]
sys.dont_write_bytecode = True

from test_macflash_pkg import _FakeBackend, _make_hw, _make_model, _write_minimal_gguf
from macflash_pkg import cli, engine, planner, pull, registry
from macflash_pkg.hardware import GIB
from macflash_pkg.memory_manager import EnginePool, MemoryAdmissionError


def record(mid, light=False, pinned=False):
    info = _make_model(name=mid)
    if light:
        info = _make_model(name=mid, role="embedding", n_experts=0, n_expert_used=0,
                           moe_layer_bytes={}, non_moe_gpu_bytes=GIB, total_disk_bytes=GIB)
    return registry.ModelRecord(mid, info, "custom", pinned=pinned)


def plan_for(rec):
    h = _make_hw(24)
    return h, planner.build_plan(h, rec.info)


class EdgeCases(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="macflash-review-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for mod, name in ((planner, "PINS_DIR"), (planner, "PROMPT_CACHE_DIR")):
            p = patch.object(mod, name, self.root / name)
            p.start()
            self.addCleanup(p.stop)

    def pool(self, backend):
        return EnginePool(backend, prompt_cache_base=self.root / "pc", log_dir=self.root / "logs")

    def test_direct_commands_enforce_refused_plan(self):
        # Intercept startup and use empty placeholder binaries in a temporary tree.
        hw = _make_hw(16)
        m = _make_model(arch="qwen4exp", ctx_train=1048576, n_kv_layers=10,
                        non_moe_gpu_bytes=3*GIB, n_layers=40)
        bad = planner.build_plan(hw, m, ctx_arg="1048576")
        self.assertFalse(bad.fits_budget)
        binaries = self.root / "build/bin"
        binaries.mkdir(parents=True)
        for executable in ("llama-server", "llama-cli", "llama-completion"):
            (binaries / executable).touch()
        attempted = []
        for mode in ("run", "serve", "bench"):
            args = cli.build_parser().parse_args([mode, "--llama-dir", str(self.root), str(m.primary_path)])
            args.slot_dir = str(self.root / "slots")
            with patch.object(cli, "_make_plan", return_value=bad), \
                    patch("os.execv") as execute, patch("subprocess.call", return_value=0) as call, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                try:
                    if mode == "bench":
                        cli.cmd_bench(args)
                    else:
                        cli.cmd_serve_or_run(args, mode)
                except (MemoryAdmissionError, ValueError, SystemExit):
                    pass
                if execute.called or call.called:
                    attempted.append(mode)
        self.assertEqual(attempted, [], "a refused plan must never launch a process")

    def test_rm_rejects_duplicate_display_name(self):
        def field(value):
            return struct.pack("<Q", len(value)) + value
        for quant in ("Q4_0", "Q8_0"):
            raw = b"GGUF" + struct.pack("<IQQ",3,0,1)
            raw += field(b"general.name") + struct.pack("<I",8) + field(b"Shared Chat")
            (self.root / ("shared-" + quant + ".gguf")).write_bytes(raw)
        cfg = {"model_dirs":[str(self.root)], "models":{}}
        with patch.object(Path,"unlink",autospec=True) as unlink:
            ok, _ = cli.remove_managed_model("Shared Chat", cfg=cfg, managed_root=self.root, include_external=False)
            unlink.assert_not_called()
            self.assertFalse(ok)

    def test_unrelated_shards_cannot_form_a_model(self):
        tree = [{"path":path,"type":"file","size":500} for path in
                ("same/left-Q4_K_M-00001-of-00002.gguf", "same/right-Q4_K_M-00002-of-00002.gguf")]
        self.assertEqual(pull.group_repo_ggufs(tree)[0], [])

    def test_two_complete_variants_do_not_swallow_a_partial_set(self):
        tree = [{"type": "file", "size": 100, "path": "same/" + filename} for filename in (
            "a-Q4_K_M-00001-of-00002.gguf", "a-Q4_K_M-00002-of-00002.gguf",
            "a-Q4_K_M-00001-of-00003.gguf", "b-Q4_K_M.gguf")]
        variants, _ = pull.group_repo_ggufs(tree)
        self.assertEqual(sorted(v.total_bytes for v in variants), [100, 200])

    def test_local_draft_directory_filtered_without_hiding_main_vision_model(self):
        _write_minimal_gguf(self.root / "MTP/head-Q8_0.gguf")
        _write_minimal_gguf(self.root / "Llama-Vision-Q4_K_M.gguf")
        recs = registry.discover_models({"model_dirs": [str(self.root)]}, include_external=False)
        self.assertEqual([m.info.primary_path.name for m in recs.values()], ["Llama-Vision-Q4_K_M.gguf"])

    def test_local_draft_is_not_a_chat_model(self):
        _write_minimal_gguf(self.root / "MTP/mtp-example-Q6_K.gguf")
        models = registry.discover_models({"model_dirs":[str(self.root)]}, include_external=False)
        self.assertFalse([k for k,r in models.items() if r.info.role == "chat"])

    def test_cli_preserves_hf_snapshot_filenames(self):
        for i in (1,2):
            blob = self.root / "blobs" / str(i)
            _write_minimal_gguf(blob)
            path = self.root / f"demo-{i:05d}-of-00002.gguf"
            path.symlink_to(blob)
        args = cli.build_parser().parse_args(["plan","--ram-gib","24",str(self.root / "demo-00001-of-00002.gguf")])
        self.assertEqual(len(cli._make_plan(args).model.shards),2)

    async def test_stop_does_not_block_unrelated_worker(self):
        stopping, release = asyncio.Event(), asyncio.Event()
        class SlowStop(_FakeBackend):
            async def stop(self, handle):
                if handle.record.id == "a":
                    stopping.set()
                    await release.wait()
                await super().stop(handle)
        pool = self.pool(SlowStop())
        emb = record("embedding", light=True, pinned=True)
        await pool.preload(emb, plan_for)
        await pool.preload(record("a"), plan_for)
        swap = asyncio.create_task(pool.preload(record("b"), plan_for))
        try:
            await asyncio.wait_for(stopping.wait(), 1)
            ready = asyncio.create_task(pool.preload(emb, plan_for))
            done, _ = await asyncio.wait({ready}, timeout=0.1)
            self.assertTrue(done, "ready worker waited on another model's stop")
        finally:
            release.set()
            await asyncio.gather(swap, *([ready] if 'ready' in locals() else []))
            await pool.stop_all()

    async def test_rejected_request_preserves_unrelated_light_model(self):
        pool = self.pool(_FakeBackend())
        await pool.preload(record("a",pinned=True),plan_for)
        await pool.preload(record("light",light=True),plan_for)
        with self.assertRaises(MemoryAdmissionError):
            await pool.preload(record("b"),plan_for,wait_timeout_s=0)
        self.assertIn("light", list(pool.workers), "unrelated worker evicted during a rejected request")

    async def test_rescan_and_pin_while_loading(self):
        started, release = asyncio.Event(), asyncio.Event()
        class SlowLoad(_FakeBackend):
            async def start(self, rec, plan, **kwargs):
                started.set()
                await release.wait()
                return await super().start(rec,plan,**kwargs)
        pool = self.pool(SlowLoad())
        task = asyncio.create_task(pool.preload(record("a"),plan_for))
        await asyncio.wait_for(started.wait(),1)
        current = record("a",pinned=True)
        pool.sync_records({"a":current})
        pool.sync_record(current)
        release.set()
        handle = await task
        self.assertTrue(handle.record.pinned,"pending load lost updated pin policy")

    async def test_rescan_removing_pending_load_discards_worker(self):
        started, release = asyncio.Event(), asyncio.Event()
        class SlowLoad(_FakeBackend):
            async def start(self, rec, plan, **kwargs):
                started.set()
                await release.wait()
                return await super().start(rec, plan, **kwargs)
        backend = SlowLoad()
        pool = self.pool(backend)
        task = asyncio.create_task(pool.preload(record("gone"), plan_for))
        await asyncio.wait_for(started.wait(), 1)
        pool.sync_records({})
        release.set()
        with self.assertRaises(MemoryAdmissionError):
            await task
        self.assertEqual(backend.stopped, ["gone"])
        self.assertFalse(pool.workers)
        self.assertEqual(pool.active_reserved_gib(), 0)

    async def test_cancelled_unload_keeps_reservation_until_worker_stops(self):
        started, release = asyncio.Event(), asyncio.Event()
        class SlowStop(_FakeBackend):
            async def stop(self, handle):
                started.set()
                await release.wait()
                await super().stop(handle)
        backend = SlowStop()
        pool = self.pool(backend)
        await pool.preload(record("a"), plan_for)
        before = pool.active_reserved_gib()
        task = asyncio.create_task(pool.unload("a"))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        try:
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(pool.active_reserved_gib(), before)
            with self.assertRaises(MemoryAdmissionError):
                await pool.preload(record("b"), plan_for, wait_timeout_s=0)
        finally:
            release.set()
            await asyncio.wait_for(pool.stop_all(), 1)
        self.assertEqual(backend.stopped, ["a"])
        self.assertEqual(pool.active_reserved_gib(), 0)

    async def test_parallel_loads_cannot_both_spend_same_os_headroom(self):
        started, release = asyncio.Event(), asyncio.Event()
        class SlowStart(_FakeBackend):
            async def start(self, rec, plan, **kwargs):
                if rec.id == "first":
                    started.set()
                    await release.wait()
                return await super().start(rec, plan, **kwargs)
        hw = _make_hw(24)
        hw.available_ram_gib = 8
        def plan_light(rec):
            pl = planner.build_plan(hw, rec.info)
            pl.est_phys_gib = 3
            return hw, pl
        pool = self.pool(SlowStart())
        task = asyncio.create_task(pool.preload(record("first", light=True), plan_light))
        await asyncio.wait_for(started.wait(), 1)
        try:
            with self.assertRaises(MemoryAdmissionError):
                await pool.preload(record("second", light=True), plan_light, wait_timeout_s=0)
        finally:
            release.set()
            await task
            await pool.stop_all()

    async def test_metrics_handles_separate_header_and_body(self):
        reader = asyncio.StreamReader()
        writer = AsyncMock()
        writer.write = lambda _chunk: None
        writer.close = lambda: None
        body = b"llamacpp:tokens_predicted_total 700\n"
        async def deliver():
            reader.feed_data(f"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {len(body)}\r\n\r\n".encode())
            await asyncio.sleep(.005)
            reader.feed_data(body)
            reader.feed_eof()
        rec = record("a")
        handle = engine.EngineHandle(rec,plan_for(rec)[1],"test",12345,None)
        backend = engine.LlamaCppEngine()
        delivery = asyncio.create_task(deliver())
        with patch.object(backend,"is_alive",return_value=True), \
                patch.object(asyncio,"open_connection",return_value=(reader,writer)):
            scalars,_,_ = await backend.scrape_metrics(handle)
        await delivery
        self.assertEqual(scalars.get("llamacpp:tokens_predicted_total"),700)


if __name__ == "__main__":
    unittest.main()
