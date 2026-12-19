"""Pure-stdlib asyncio multi-model Daemon wired onto MacFlash Core (Registry, Router, EnginePool, CacheManager, EngineBackend)."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import signal
import socket
import tempfile
import time
import urllib.request
from functools import cached_property
from pathlib import Path
from typing import Any

from .cache_manager import harvest_online_pins
from .dashboard import render_dashboard_html
from .engine import EngineBackend, EngineHandle, LlamaCppEngine, parse_prometheus_metrics
from .hardware import GIB, HardwareInfo, get_available_ram_gib, get_swap_used_mib, get_vm_pressure_level, probe_hardware
from .memory_manager import DynamicMemoryController, EnginePool, MemoryAdmissionError
from .planner import DEFAULT_LLAMA_DIR, ExecutionPlan, build_plan
from .registry import (
    CONFIG_DIR,
    AmbiguousModelError,
    ModelRecord,
    discover_models,
    load_config,
    resolve_model_record,
    update_model_override,
)
from .router import CapabilityMismatchError, ModelNotFoundError, route_model

# Re-export for backward compatibility
WorkerState = EngineHandle

DAEMON_PID_FILE = CONFIG_DIR / "daemon.pid"
DAEMON_STATE_FILE = CONFIG_DIR / "daemon.json"
DAEMON_LOG_FILE = CONFIG_DIR / "daemon.log"

PROXY_POST_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/responses",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/reranking",
    "/embeddings",
    "/embedding",
    "/rerank",
    "/reranking",
    "/completion",
    "/completions",
    "/tokenize",
    "/detokenize",
}


class MacFlashDaemon:
    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        profile: str = "balanced",
        llama_dir: Path = DEFAULT_LLAMA_DIR,
        extra_model_dirs: list[Path] | None = None,
        include_external: bool | None = None,
        backend: EngineBackend | None = None,
    ) -> None:
        self.cfg = load_config()
        self.host = host
        self.port = port
        self.profile = profile
        self.llama_dir = llama_dir
        self.extra_model_dirs = extra_model_dirs or []
        self.include_external = include_external

        self.hw = probe_hardware()
        self.baseline_swap_mib = self.hw.swap_used_mib
        self.records: dict[str, ModelRecord] = {}
        self.plans: dict[str, ExecutionPlan] = {}

        self.backend: EngineBackend = backend or LlamaCppEngine(llama_dir=self.llama_dir)
        self.pool = EnginePool(self.backend, log_dir=CONFIG_DIR / "logs")
        self.mem_ctrl = DynamicMemoryController()
        self._server: asyncio.AbstractServer | None = None
        self._bg_tasks: list[asyncio.Task[Any]] = []
        self.rescan_models()

    @cached_property
    def _stop_event(self) -> asyncio.Event:
        return asyncio.Event()

    @property
    def workers(self) -> dict[str, EngineHandle]:
        return self.pool.workers

    def rescan_models(self) -> None:
        self.cfg = load_config()
        self.hw = probe_hardware()
        self.records = discover_models(
            self.cfg,
            extra_dirs=self.extra_model_dirs,
            include_external=self.include_external,
        )
        self.plans = {}
        for mid, rec in self.records.items():
            self.plans[mid] = build_plan(
                hw=self.hw,
                model=rec.info,
                profile=self.profile,
                ctx_arg=rec.ctx_override,
                mtp_arg=rec.mtp_override,
                cache_ssd_mib=int(self.cfg.get("cache_ssd_mib", 16384)),
            )
        self.pool.sync_records(self.records)

    def _plan_for_record(self, rec: ModelRecord) -> tuple[HardwareInfo, ExecutionPlan]:
        self.hw = probe_hardware()
        plan = build_plan(
            hw=self.hw,
            model=rec.info,
            profile=self.profile,
            ctx_arg=rec.ctx_override,
            mtp_arg=rec.mtp_override,
            cache_ssd_mib=int(self.cfg.get("cache_ssd_mib", 16384)),
        )
        self.plans[rec.id] = plan
        return self.hw, plan

    async def ensure_loaded(self, model_id: str) -> EngineHandle:
        rec = self.records.get(model_id)
        if rec is None:
            raise ModelNotFoundError(f"Unknown model: {model_id}")
        return await self.pool.preload(rec, self._plan_for_record)

    async def _scrape_worker_metrics(self, ws: EngineHandle) -> None:
        if not self.backend.is_alive(ws):
            return
        try:
            scalars, lh, lm = await self.backend.scrape_metrics(ws)
            if not scalars:
                return
            ws.metrics = scalars
            ws.sync_moe_metrics(scalars)
            if not ws.pins_harvested and ws.record.info.is_moe:
                saved = harvest_online_pins(ws.record, scalars, lh, lm, plan=ws.plan)
                if saved is not None:
                    ws.pins_harvested = True
                    print(f"[macflash daemon] Auto-learned optimal MoE pins -> {saved}", flush=True)
        except Exception:
            pass

    async def _watchdog_loop(self) -> None:
        tick = 0
        while not self._stop_event.is_set():
            await asyncio.sleep(5.0)
            tick += 1
            pressure = get_vm_pressure_level()
            self.hw.vm_pressure_level = pressure
            self.hw.swap_used_mib = get_swap_used_mib()
            self.hw.available_ram_gib = get_available_ram_gib(self.hw.ram_gib)

            try:
                actions = await self.mem_ctrl.evaluate(self.pool, self.hw)
                for act in actions:
                    print(
                        f"[macflash daemon] Dynamic {act['action']} {act['model_id']}: "
                        f"moe={act.get('moe_cache_mib')} MiB, cram={act.get('cache_ram_mib')} MiB",
                        flush=True,
                    )
            except Exception:
                pass

            if tick % 3 == 0:
                for w in list(self.pool.workers.values()):
                    await self._scrape_worker_metrics(w)

            await self.pool.sweep_idle(
                pressure=pressure,
                heavy_ttl_s=int(self.cfg.get("heavy_idle_ttl_s", 900)),
                light_ttl_s=int(self.cfg.get("light_idle_ttl_s", 1800)),
            )

    def _status_payload(self) -> dict[str, Any]:
        cur_swap = get_swap_used_mib()
        self.hw.swap_used_mib = cur_swap
        self.hw.vm_pressure_level = get_vm_pressure_level()
        self.hw.available_ram_gib = get_available_ram_gib(self.hw.ram_gib)
        models_out = []
        for mid, rec in sorted(self.records.items()):
            pl = self.plans[mid]
            models_out.append({
                "id": mid,
                "aliases": rec.aliases,
                "source": rec.source,
                "managed": rec.managed,
                "shards": len(rec.info.shards),
                "arch": rec.info.arch,
                "role": rec.info.role,
                "tier": pl.tier,
                "disk_gib": round(rec.info.total_disk_bytes / GIB, 2),
                "ctx_size": pl.ctx_size,
                "use_cmoe": pl.use_cmoe,
                "use_fit_on": pl.use_fit_on,
                "moe_cache_mib": pl.moe_cache_mib,
                "pinned_layers_count": len(pl.pinned_layers),
                "pin_source": pl.pin_source,
                "est_phys_gib": round(pl.est_phys_gib, 2),
                "pinned": rec.pinned,
                "loaded": mid in self.pool.workers,
            })
        workers_out = []
        for mid, w in self.pool.workers.items():
            self.backend.refresh_footprint(w)
            workers_out.append({
                "model_id": mid,
                "backend": w.backend_name,
                "pid": w.proc.pid if w.proc is not None else 0,
                "port": w.port,
                "tier": w.plan.tier,
                "in_flight": w.in_flight,
                "phys_footprint_gib": round(w.phys_footprint_bytes / GIB, 3),
                "reserved_gib": round(w.reserved_bytes / GIB, 3),
                "moe_active_mib": w.current_moe_cache_mib,
                "moe_max_mib": w.max_moe_cache_mib,
                "moe_floor_mib": w.plan.min_moe_cache_mib,
                "cache_ram_mib": w.current_cache_ram_mib,
                "last_compacted_experts": w.last_compacted_experts,
                "idle_s": round(max(0.0, time.time() - w.last_used), 1),
                "metrics": w.metrics,
            })
        return {
            "hardware": {
                "chip": self.hw.chip,
                "macos_version": self.hw.macos_version,
                "ram_gib": round(self.hw.ram_gib, 2),
                "available_ram_gib": round(self.hw.available_ram_gib, 2),
                "os_reserve_gib": round(self.hw.os_reserve_gib, 2),
                "metal_rec_mib": round(self.hw.metal_rec_mib, 1),
                "budget_gib": round(self.pool.budget_gib(self.hw), 2),
                "swap_used_mib": round(cur_swap, 1),
                "vm_pressure_level": self.hw.vm_pressure_level,
            },
            "swap_delta_mib": round(cur_swap - self.baseline_swap_mib, 1),
            "models": models_out,
            "workers": workers_out,
        }

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        obj: Any,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(obj).encode("utf-8")
        reason = {
            200: "OK",
            400: "Bad Request",
            404: "Not Found",
            409: "Conflict",
            500: "Internal Server Error",
            503: "Service Unavailable",
        }.get(status, "OK")
        lines = [
            f"HTTP/1.1 {status} {reason}",
            "Content-Type: application/json",
            f"Content-Length: {len(body)}",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        lines.append("Connection: close")
        hdr = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
        writer.write(hdr + body)
        await writer.drain()

    async def _send_html(self, writer: asyncio.StreamWriter, html: str) -> None:
        body = html.encode("utf-8")
        hdr = (
            f"HTTP/1.1 200 OK\r\n"
            f"Content-Type: text/html; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr + body)
        await writer.drain()

    async def _read_http_request(self, reader: asyncio.StreamReader) -> tuple[str, str, dict[str, str], bytes] | None:
        head = bytearray()
        while b"\r\n\r\n" not in head:
            chunk = await reader.read(4096)
            if not chunk:
                return None
            head.extend(chunk)
            if len(head) > 1024 * 1024:
                return None
        sep = head.find(b"\r\n\r\n")
        header_bytes = bytes(head[:sep])
        rem = bytearray(head[sep + 4:])
        lines = header_bytes.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ", 2)
        if len(parts) < 2:
            return None
        method, target = parts[0], parts[1]
        headers: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        cl = int(headers.get("content-length", "0") or "0")
        while len(rem) < cl:
            chunk = await reader.read(min(65536, cl - len(rem)))
            if not chunk:
                break
            rem.extend(chunk)
        return method, target, headers, bytes(rem[:cl]) if cl > 0 else bytes(rem)

    async def _proxy_request(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        target: str,
        headers: dict[str, str],
        body: bytes,
    ) -> None:
        path = target.split("?", 1)[0]
        req_model = ""
        if body and "json" in headers.get("content-type", "application/json"):
            try:
                j = json.loads(body.decode("utf-8"))
                if isinstance(j, dict) and isinstance(j.get("model"), str):
                    req_model = j["model"]
            except Exception:
                pass

        try:
            rec = route_model(self.records, self.pool.workers, path, req_model)
        except ModelNotFoundError as e:
            await self._send_json(
                writer,
                404,
                {"error": {"type": "invalid_request_error", "code": "model_not_found", "message": str(e)}},
            )
            return
        except AmbiguousModelError as e:
            await self._send_json(
                writer,
                400,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "code": "ambiguous_model",
                        "message": str(e),
                        "matches": [m.id for m in e.matches],
                    }
                },
            )
            return
        except CapabilityMismatchError as e:
            await self._send_json(
                writer,
                400,
                {"error": {"type": "invalid_request_error", "code": "capability_mismatch", "message": str(e)}},
            )
            return

        try:
            async with self.pool.acquire(rec, self._plan_for_record) as ws:
                await self.backend.proxy_http(ws, method, target, headers, body, writer)
        except MemoryAdmissionError as e:
            await self._send_json(
                writer,
                503,
                {"error": {"type": "server_error", "code": "insufficient_memory", "message": str(e), "details": e.details}},
                extra_headers={"Retry-After": "5"},
            )
        except Exception as e:
            try:
                await self._send_json(writer, 503, {"error": {"message": f"Upstream proxy error: {e}"}})
            except Exception:
                pass

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req = await self._read_http_request(reader)
            if req is None:
                return
            method, target, headers, body = req
            path = target.split("?", 1)[0]

            if method == "GET" and path in ("/", "/ui"):
                await self._send_html(writer, render_dashboard_html(self.port))
                return
            if method == "GET" and path == "/health":
                await self._send_json(writer, 200, {"status": "ok", "pid": os.getpid()})
                return
            if method == "GET" and path == "/api/status":
                await self._send_json(writer, 200, self._status_payload())
                return
            if method == "GET" and path in ("/v1/models", "/models", "/api/models"):
                data = []
                for mid, rec in sorted(self.records.items()):
                    data.append({
                        "id": mid,
                        "object": "model",
                        "owned_by": "macflash",
                        "role": rec.info.role,
                        "arch": rec.info.arch,
                        "managed": rec.managed,
                        "loaded": mid in self.pool.workers,
                        "pinned": rec.pinned,
                        "ctx_size": self.plans[mid].ctx_size,
                    })
                await self._send_json(writer, 200, {"object": "list", "data": data})
                return
            if method == "POST" and path == "/api/models/rescan":
                self.rescan_models()
                await self._send_json(writer, 200, {"ok": True, "count": len(self.records)})
                return
            if method == "POST" and path == "/api/models/load":
                j = json.loads(body.decode("utf-8") or "{}")
                try:
                    rec = resolve_model_record(self.records, str(j.get("model", "")), raise_on_ambiguous=True)
                except AmbiguousModelError as e:
                    await self._send_json(writer, 400, {"error": str(e), "matches": [m.id for m in e.matches]})
                    return
                if rec is None:
                    await self._send_json(writer, 404, {"error": "model not found"})
                    return
                try:
                    ws = await self.ensure_loaded(rec.id)
                except MemoryAdmissionError as e:
                    await self._send_json(writer, 503, {"error": str(e), "details": e.details})
                    return
                await self._send_json(writer, 200, {"ok": True, "model": rec.id, "port": ws.port})
                return
            if method == "POST" and path == "/api/models/unload":
                j = json.loads(body.decode("utf-8") or "{}")
                try:
                    rec = resolve_model_record(self.records, str(j.get("model", "")), raise_on_ambiguous=True)
                except AmbiguousModelError as e:
                    await self._send_json(writer, 400, {"error": str(e), "matches": [m.id for m in e.matches]})
                    return
                mid = rec.id if rec else str(j.get("model", ""))
                force = bool(j.get("force", False))
                try:
                    ok = await self.pool.unload(mid, force=force)
                except MemoryAdmissionError as e:
                    await self._send_json(writer, 409, {"error": str(e), "details": e.details})
                    return
                await self._send_json(writer, 200, {"ok": ok, "model": mid})
                return
            if method == "POST" and path == "/api/models/pin":
                j = json.loads(body.decode("utf-8") or "{}")
                try:
                    rec = resolve_model_record(self.records, str(j.get("model", "")), raise_on_ambiguous=True)
                except AmbiguousModelError as e:
                    await self._send_json(writer, 400, {"error": str(e), "matches": [m.id for m in e.matches]})
                    return
                if rec is None:
                    await self._send_json(writer, 404, {"error": "model not found"})
                    return
                pin = bool(j.get("pin", True))
                rec.pinned = pin
                self.pool.sync_record(rec)
                update_model_override(rec.id, {"pin": pin})
                await self._send_json(writer, 200, {"ok": True, "model": rec.id, "pinned": pin})
                return
            if method == "POST" and path in PROXY_POST_PATHS:
                await self._proxy_request(writer, method, target, headers, body)
                return

            await self._send_json(writer, 404, {"error": {"message": f"Unknown route: {method} {path}"}})
        except Exception as e:
            try:
                await self._send_json(writer, 500, {"error": {"message": str(e)}})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _control_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Only the owner of the private local socket can request shutdown."""
        try:
            command = await asyncio.wait_for(reader.readline(), 2)
            stop = f"stop {os.getpid()}\n".encode()
            if command not in (b"ping\n", stop):
                return
            writer.write(f"{os.getpid()}\n".encode())
            await writer.drain()
            if command == stop:
                self._stop_event.set()
        except (ConnectionError, asyncio.TimeoutError, ValueError):
            pass
        finally:
            writer.close()

    async def serve_forever(self) -> None:
        CONFIG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Keep the lock until the last worker and all state files have been closed.
        with (CONFIG_DIR / "daemon.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another MacFlash daemon is running or shutting down.") from None
            for p in (DAEMON_PID_FILE, DAEMON_STATE_FILE):
                p.unlink(missing_ok=True)
            # A short, private directory avoids macOS's Unix socket path length limit.
            with tempfile.TemporaryDirectory(prefix="macflash-", dir="/tmp") as tmp:
                control = str(Path(tmp) / "control.sock")
                self._server = await asyncio.start_server(
                    self._handle_client, self.host, self.port, limit=16 * 1024 * 1024
                )
                async with self._server, await asyncio.start_unix_server(
                    self._control_client, path=control, limit=64
                ):
                    self.port = self._server.sockets[0].getsockname()[1]
                    loop = asyncio.get_running_loop()
                    signals = []
                    try:
                        for sig in (signal.SIGINT, signal.SIGTERM):
                            try:
                                loop.add_signal_handler(sig, self._stop_event.set)
                                signals.append(sig)
                            except NotImplementedError:
                                pass
                        state = dict(host=self.host, port=self.port, pid=os.getpid(),
                                     profile=self.profile, control=control)
                        DAEMON_STATE_FILE.write_text(json.dumps(state) + "\n", encoding="utf-8")
                        DAEMON_PID_FILE.write_text(str(os.getpid()) + "\n", encoding="utf-8")
                        self._bg_tasks.append(asyncio.create_task(self._watchdog_loop()))
                        print(f"[macflash daemon] Listening on http://{self.host}:{self.port} (Dashboard: /ui)", flush=True)
                        print(f"[macflash daemon] Discovered {len(self.records)} model(s); profile={self.profile}; backend={self.backend.name}", flush=True)
                        await self._stop_event.wait()
                    finally:
                        self._server.close()
                        for t in self._bg_tasks:
                            t.cancel()
                        try:
                            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
                            await self.pool.stop_all()
                        finally:
                            for p in (DAEMON_PID_FILE, DAEMON_STATE_FILE):
                                p.unlink(missing_ok=True)
                            for sig in signals:
                                loop.remove_signal_handler(sig)


def _daemon_state(*, stop_pid: int | None = None) -> dict[str, Any] | None:
    """Confirm the instance on its private socket. Never signal a PID read from disk."""
    try:
        pid = int(DAEMON_PID_FILE.read_text().strip())
        st = json.loads(DAEMON_STATE_FILE.read_text())
        if pid <= 0 or st["pid"] != pid or (stop_pid is not None and stop_pid != pid):
            return None
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(1)
            client.connect(st["control"])
            client.sendall(f"stop {stop_pid}\n".encode() if stop_pid is not None else b"ping\n")
            with client.makefile("rb") as response:
                if response.readline(32) != f"{pid}\n".encode():
                    return None
        return st
    except (OSError, ValueError, TypeError, KeyError):
        return None


def daemon_api_url(path: str) -> str | None:
    st = _daemon_state()
    if not st:
        return None
    host = st["host"]
    if host == "0.0.0.0":
        host = "127.0.0.1"
    if host == "::":
        host = "::1"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{st['port']}{path}"


def daemon_is_running() -> int | None:
    st = _daemon_state()
    return st["pid"] if st else None


def request_daemon_stop(pid: int) -> bool:
    return _daemon_state(stop_pid=pid) is not None


def daemon_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = daemon_api_url(path)
    if not url:
        raise RuntimeError("MacFlash daemon is not running (start with `./macflash up`).")
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=130) as r:
        return json.loads(r.read().decode("utf-8"))


def daemon_get(path: str) -> dict[str, Any]:
    url = daemon_api_url(path)
    if not url:
        raise RuntimeError("MacFlash daemon is not running (start with `./macflash up`).")
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))
