"""Run from a MacFlash checkout with python3 -B tests/test_macflash_release_paths.py -v.

Only temporary files and the repository's fake model fixture are used.
Signals, TCP connections, binding, startup and process checks are mocked.
"""
from __future__ import annotations
import asyncio
import contextlib
import errno
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

repo = Path(__file__).resolve().parents[1]
if not (repo / "macflash_pkg/cli.py").is_file():
    raise SystemExit("Run from the MacFlash repository root.")
sys.path[:0] = [str(repo), str(repo / "tests")]
sys.dont_write_bytecode = True

from test_macflash_pkg import _make_hw, _make_model, _FakeBackend
from macflash_pkg import cli, daemon, engine, planner, registry
from macflash_pkg.memory_manager import DynamicMemoryController, EnginePool, MemoryAdmissionError


class ReleasePaths(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ctx = contextlib.ExitStack()
        self.addCleanup(self.ctx.close)
        root = Path(self.ctx.enter_context(tempfile.TemporaryDirectory(prefix="mf-review-")))
        self.pid = root / "daemon.pid"
        self.state = root / "daemon.json"
        for mod in (daemon, cli):
            self.ctx.enter_context(patch.multiple(
                mod, CONFIG_DIR=root, DAEMON_PID_FILE=self.pid, DAEMON_STATE_FILE=self.state
            ))
        self.ctx.enter_context(patch.object(planner, "PINS_DIR", root / "pins"))
        self.ctx.enter_context(patch.object(planner, "PROMPT_CACHE_DIR", root / "pc"))

    def test_install_migrates_only_known_patch_and_preserves_local_edits(self):
        root = self.pid.parent
        ll = root / "llama.cpp"
        ll.mkdir()

        def git(*args):
            return subprocess.check_output(["git", "-C", str(ll), *args])

        git("init", "-q")
        source = ll / "sample.cpp"
        source.write_text("base\n")
        git("add", "sample.cpp")
        git("-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
            "commit", "-qm", "base")
        base = git("rev-parse", "HEAD").decode().strip()
        source.write_text("new\n")
        new_patch = root / "update.patch"
        new_patch.write_bytes(git("diff"))
        source.write_text("old\n")
        known = hashlib.sha256(git("diff", "--binary", "HEAD")).hexdigest()
        args = cli.build_parser().parse_args(["install", "--llama-dir", str(ll)])
        real_call = subprocess.check_call

        def skip_compile(cmd, *a, **kw):
            if cmd[0] == "cmake":
                (ll / "build/bin").mkdir(parents=True, exist_ok=True)
                return 0
            return real_call(cmd, *a, **kw)

        with patch.object(cli, "PATCH_FILE", new_patch), patch.object(cli, "LLAMA_BASE_COMMIT", base), \
             patch.object(cli, "LEGACY_PATCH_DIGESTS", {known}, create=True), \
             patch.object(cli.subprocess, "check_call", side_effect=skip_compile), \
             contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            source.write_text("old with local edits\n")
            self.assertNotEqual(cli.cmd_install(args), 0)
            self.assertEqual(source.read_text(), "old with local edits\n")
            source.write_text("old\n")
            self.assertEqual(cli.cmd_install(args), 0)
            self.assertEqual(source.read_text(), "new\n")
            self.assertEqual(cli.cmd_install(args), 0)
            self.assertEqual(git("diff", "--cached"), b"")

    def test_warn_pressure_does_not_increase_auto_batch(self):
        m = _make_model(has_mtp=True)
        normal = planner.build_plan(_make_hw(24), m)
        pressure = planner.build_plan(_make_hw(24, pressure=2), m)
        self.assertLessEqual(pressure.n_batch, normal.n_batch)
        self.assertEqual(planner.build_plan(_make_hw(24, 2), m, batch_override=24576).n_batch, 24576)

    def test_reserve_checks_the_live_snapshot_and_honors_zero_available(self):
        from dataclasses import replace
        hw = _make_hw(24)
        rec = registry.ModelRecord("test", _make_model(), "custom")
        plan = planner.build_plan(hw, rec.info)
        self.assertTrue(planner.check_plan_budget(plan)[0])
        tight = replace(hw, available_ram_gib=0)
        with self.assertRaises(MemoryAdmissionError):
            EnginePool(_FakeBackend()).check_single_model_budget(rec, plan, tight)
        hw.available_ram_gib = 7.5
        cold = planner.build_plan(hw, rec.info)
        self.assertFalse(cold.fits_budget)
        self.assertGreaterEqual(cold.moe_cache_mib, 1024)
        self.assertIn("reserve", cold.budget_error)

    def test_down_ignores_stale_pid_with_no_daemon_state(self):
        # Simulate a PID now owned by another running application.
        self.pid.write_text("43210\n")
        with patch.object(os, "kill") as signal_call, patch.object(cli.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.cmd_down(cli.build_parser().parse_args(["down"]))
        attempts = [(pid, sig.name if hasattr(sig, "name") else sig)
                    for (pid, sig), _ in signal_call.call_args_list if sig]
        self.assertEqual(attempts, [], "No termination signal before verifying daemon identity")

    def test_up_does_not_trust_another_services_health_reply(self):
        # A different application at this port says "healthy". The child
        # has not bound the port or written state and exits on its next poll.
        root = self.pid.parent
        fake_server = root / "build/bin/llama-server"
        fake_server.parent.mkdir(parents=True)
        fake_server.touch()
        args = cli.build_parser().parse_args(["up", "--llama-dir", str(root), "--no-external"])
        child = Mock(pid=43210)
        child.poll.side_effect = [None, 1] + [1] * 50
        with patch.object(cli, "DAEMON_LOG_FILE", root / "daemon.log"), \
             patch.object(cli.subprocess, "Popen", return_value=child), \
             patch.object(cli.time, "sleep"), patch.object(cli.urllib.request, "urlopen") as health, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            health.return_value.__enter__.return_value.status = 200
            rc = cli.cmd_up(args)
        self.assertNotEqual(rc, 0, "An unrelated HTTP 200 was reported as a successful MacFlash startup")

    async def test_failed_bind_does_not_publish_live_daemon_state(self):
        with patch.object(daemon.MacFlashDaemon, "rescan_models"), \
             patch.object(daemon, "load_config", return_value={}), \
             patch.object(daemon, "probe_hardware", return_value=_make_hw(24)):
            d = daemon.MacFlashDaemon(backend=_FakeBackend())
        busy = OSError(errno.EADDRINUSE, "address already in use")
        with patch.object(asyncio.get_running_loop(), "add_signal_handler"), \
             patch.object(asyncio, "start_server", new=AsyncMock(side_effect=busy)):
            try:
                await d.serve_forever()
            except OSError as exc:
                self.assertEqual(exc.errno, errno.EADDRINUSE)
        self.assertEqual([p.name for p in [self.pid, self.state] if p.exists()], [])

    def test_cold_start_protects_os_reserve(self):
        hw = _make_hw(24, pressure=4)
        hw.available_ram_gib = 3.0
        model = _make_model()
        rec = registry.ModelRecord("test", model, "custom")
        pool = EnginePool(_FakeBackend())
        plan = planner.build_plan(hw, model)
        accepted = []
        if planner.check_plan_budget(plan)[0]:
            accepted.append("cli")
        try:
            pool.check_single_model_budget(rec, plan, hw)
            accepted.append("daemon")
        except MemoryAdmissionError:
            pass
        self.assertEqual(accepted, [], f"available={hw.available_ram_gib}, reserve={hw.os_reserve_gib}, new={plan.est_phys_gib:.2f} GiB")

    async def test_memory_response_split_after_headers(self):
        hw = _make_hw(24)
        rec = registry.ModelRecord("demo", _make_model(), "custom")
        handle = engine.EngineHandle(rec, planner.build_plan(hw, rec.info), "test", 1, None)
        backend = engine.LlamaCppEngine()
        reader = asyncio.StreamReader()
        writer = Mock()
        writer.drain = AsyncMock()
        writer.wait_closed = AsyncMock()
        data = json.dumps({"ok": True, "moe_active_mib": 2047, "moe_max_mib": 5885}).encode()
        reader.feed_data(f"HTTP/1.1 200 OK\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode())
        async def body():
            await asyncio.sleep(0.005)
            reader.feed_data(data)
            reader.feed_eof()
        task = asyncio.create_task(body())
        try:
            with patch.object(backend, "is_alive", return_value=True), \
                 patch.object(backend, "refresh_footprint", return_value=0), \
                 patch.object(asyncio, "open_connection", new=AsyncMock(return_value=(reader, writer))):
                result = await backend.adjust_memory(handle, moe_cache_mib=2048)
        finally:
            await task
        self.assertTrue(result["ok"])
        self.assertEqual((handle.current_moe_cache_mib, handle.max_moe_cache_mib), (2047, 5885))

    async def test_failed_resize_keeps_ceiling_and_retries(self):
        hw = _make_hw(24)
        rec = registry.ModelRecord("demo", _make_model(), "custom")
        backend = _FakeBackend()
        pool = EnginePool(backend, prompt_cache_base=self.pid.parent)
        h = await pool.preload(rec, lambda r: (hw, planner.build_plan(hw, r.info)))
        ctl = DynamicMemoryController(grow_hysteresis_s=1)
        limit = h.max_moe_cache_mib
        h.current_moe_cache_mib = limit - 300
        await ctl.evaluate(pool, hw, now=10)
        with patch.object(backend, "adjust_memory", new=AsyncMock(return_value={"ok": False})):
            self.assertEqual(await ctl.evaluate(pool, hw, now=12), [])
            self.assertEqual(h.max_moe_cache_mib, limit)
        await ctl.evaluate(pool, hw, now=14)
        self.assertEqual(h.current_moe_cache_mib, limit)
        await pool.stop_all()

    async def test_cancel_during_first_metrics_closes_the_child(self):
        rec = registry.ModelRecord("demo", _make_model(), "custom")
        plan = planner.build_plan(_make_hw(24), rec.info)
        backend = engine.LlamaCppEngine()
        reader = asyncio.StreamReader()
        reader.feed_data(b"HTTP/1.1 200 OK\r\n\r\n")
        writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
        child = Mock(pid=43210)
        child.poll.return_value = None
        child.terminate.side_effect = lambda: setattr(child.poll, "return_value", 0)
        root = self.pid.parent
        with patch.object(engine, "_free_port", return_value=1), \
             patch.object(engine, "get_pid_phys_footprint_bytes", return_value=0), \
             patch.object(engine, "build_llama_args", return_value=["fake"]), \
             patch.object(engine.subprocess, "Popen", return_value=child), \
             patch.object(asyncio, "open_connection", new=AsyncMock(return_value=(reader, writer))), \
             patch.object(backend, "scrape_metrics", new=AsyncMock(side_effect=asyncio.CancelledError)):
            with self.assertRaises(asyncio.CancelledError):
                await backend.start(rec, plan, prompt_cache_dir=root, log_dir=root)
        child.terminate.assert_called_once()

    async def test_private_stop_ignores_unverified_command(self):
        reader = asyncio.StreamReader()
        reader.feed_data(b"stop\n")
        writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
        with patch.object(daemon.MacFlashDaemon, "rescan_models"), \
             patch.object(daemon, "load_config", return_value={}), \
             patch.object(daemon, "probe_hardware", return_value=_make_hw(24)):
            d = daemon.MacFlashDaemon(backend=_FakeBackend())
        await d._control_client(reader, writer)
        self.assertFalse(d._stop_event.is_set())

    async def test_metrics_respects_http_framing_and_rejects_bad_responses(self):
        rec = registry.ModelRecord("demo", _make_model(), "custom")
        h = engine.EngineHandle(rec, planner.build_plan(_make_hw(24), rec.info), "test", 1, None)
        backend = engine.LlamaCppEngine()
        data = b"macflash_hits 700\n"
        for wire, valid in (
            (b"200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nmacfl\r\nd\r\nash_hits 700\n\r\n0\r\n\r\n", True),
            (b"200 OK\r\nConnection: close\r\n\r\n" + data, True),
            (b"500 Error\r\n\r\n" + data, False),
            (b"200 OK\r\nContent-Length: 19\r\n\r\n" + data, False),
            (b"200 OK\r\nContent-Length: 900000\r\n\r\n" + data, False),
        ):
            with self.subTest(wire=wire[:40]):
                reader = asyncio.StreamReader()
                reader.feed_data(b"HTTP/1.1 " + wire)
                reader.feed_eof()
                writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
                with patch.object(backend, "is_alive", return_value=True), \
                     patch.object(asyncio, "open_connection", new=AsyncMock(return_value=(reader, writer))):
                    if valid:
                        self.assertEqual((await backend.scrape_metrics(h))[0]["macflash_hits"], 700)
                    else:
                        with self.assertRaises((ValueError, OSError, EOFError)):
                            await backend.scrape_metrics(h)
                writer.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
