"""Unified Inference Engine Interface (EngineBackend ABC + LlamaCppEngine implementation)."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hardware import GIB, get_pid_phys_footprint_bytes
from .planner import DEFAULT_LLAMA_DIR, ExecutionPlan, build_llama_args
from .registry import ModelRecord


def parse_prometheus_metrics(text: str) -> tuple[dict[str, float], dict[int, int], dict[int, int]]:
    """Parse Prometheus text into scalar metrics + per-layer hits/misses dicts."""
    scalars: dict[str, float] = {}
    layer_hits: dict[int, int] = {}
    layer_misses: dict[int, int] = {}
    re_layer = re.compile(r'^(macflash_moe_layer_(?:hits|misses)_total)\{layer="(\d+)"\}\s+([0-9eE.+\-]+)$')
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        ml = re_layer.match(line.strip())
        if ml:
            kind, il_s, val_s = ml.groups()
            il = int(il_s)
            val = int(float(val_s))
            if "hits" in kind:
                layer_hits[il] = val
            else:
                layer_misses[il] = val
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            name, val_s = parts
            if name.startswith("macflash_") or name.startswith("llamacpp:"):
                try:
                    scalars[name] = float(val_s)
                except ValueError:
                    pass
    return scalars, layer_hits, layer_misses


async def _read_http_body(reader: asyncio.StreamReader, limit: int) -> bytes:
    """Read one complete local worker response, bounded by the caller's timeout and size limit."""
    head = await reader.readuntil(b"\r\n\r\n")
    status, *lines = head[:-4].split(b"\r\n")
    if status.split()[1:2] != [b"200"]:
        raise OSError(f"Worker HTTP failure: {status[:100]!r}")
    headers = {}
    for line in lines:
        name, value = line.split(b":", 1)
        headers[name.strip().lower()] = value.strip().lower()
    if b"transfer-encoding" in headers:
        if headers[b"transfer-encoding"] != b"chunked" or b"content-length" in headers:
            raise ValueError("Unsupported HTTP response framing")
        data = bytearray()
        while True:
            line = await reader.readuntil(b"\r\n")
            size = int(line.split(b";", 1)[0].strip(), 16)
            if size < 0 or len(data) + size > limit:
                raise ValueError("Invalid worker response chunk size")
            if size == 0:
                while await reader.readuntil(b"\r\n") != b"\r\n":
                    pass
                return bytes(data)
            data.extend(await reader.readexactly(size))
            if await reader.readexactly(2) != b"\r\n":
                raise ValueError("Invalid worker response chunk")
    if b"content-length" in headers:
        size = int(headers[b"content-length"])
        if not 0 <= size <= limit:
            raise ValueError("Invalid worker response length")
        return await reader.readexactly(size)
    data = bytearray()
    while len(data) <= limit:
        chunk = await reader.read(min(65536, limit + 1 - len(data)))
        if not chunk:
            return bytes(data)
        data.extend(chunk)
    raise ValueError("Worker response exceeds limit")


async def _worker_request(port: int, request: bytes, limit: int) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(request)
        await writer.drain()
        return await _read_http_body(reader, limit)
    finally:
        writer.close()
        await writer.wait_closed()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class EngineHandle:
    """Live runtime handle for a loaded model instance across any EngineBackend."""

    record: ModelRecord
    plan: ExecutionPlan
    backend_name: str
    port: int
    proc: Any  # subprocess.Popen[bytes] for process-backed engines (or backend handle)
    started_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    in_flight: int = 0
    phys_footprint_bytes: int = 0
    reserved_bytes: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    log_handle: Any = None
    pins_harvested: bool = False
    loaded_content_fingerprint: str = ""
    loaded_mmproj_fingerprint: str = ""
    loaded_ctx_override: str = ""
    loaded_mtp_override: str = ""
    pending_handoffs: int = 0
    draining: bool = False
    current_moe_cache_mib: int = -1
    max_moe_cache_mib: int = -1
    current_cache_ram_mib: int = -1
    last_compacted_experts: int = 0
    last_reclaimed_bytes: int = 0

    def __post_init__(self) -> None:
        if self.reserved_bytes <= 0:
            self.reserved_bytes = max(self.phys_footprint_bytes, int(self.plan.est_phys_gib * GIB))
        if not self.loaded_content_fingerprint:
            self.loaded_content_fingerprint = self.record.info.effective_content_fingerprint
        if not self.loaded_mmproj_fingerprint:
            self.loaded_mmproj_fingerprint = self.record.info.mmproj_fingerprint
        if not self.loaded_ctx_override:
            self.loaded_ctx_override = self.record.ctx_override
        if not self.loaded_mtp_override:
            self.loaded_mtp_override = self.record.mtp_override
        if self.current_moe_cache_mib < 0:
            self.current_moe_cache_mib = self.plan.moe_cache_mib
        if self.max_moe_cache_mib < 0:
            self.max_moe_cache_mib = self.plan.moe_cache_mib
        if self.current_cache_ram_mib < 0:
            self.current_cache_ram_mib = self.plan.cache_ram_mib

    def sync_moe_metrics(self, scalars: dict[str, float]) -> None:
        """Calibrate effective hardware MoE cache ceiling & active MiB from Prometheus telemetry."""
        if not self.plan.use_cmoe:
            return
        max_b = scalars.get("macflash_moe_cache_max_bytes", 0.0)
        if max_b > 0:
            self.max_moe_cache_mib = int(max_b // (1024 * 1024))
        act_b = scalars.get("macflash_moe_cache_active_bytes", 0.0)
        if act_b > 0:
            self.current_moe_cache_mib = int(act_b // (1024 * 1024))

    def is_stale_for(self, record: ModelRecord) -> bool:
        return (
            self.loaded_content_fingerprint != record.info.effective_content_fingerprint
            or self.loaded_mmproj_fingerprint != record.info.mmproj_fingerprint
            or self.loaded_ctx_override != record.ctx_override
            or self.loaded_mtp_override != record.mtp_override
        )


class EngineBackend(ABC):
    """Abstract inference engine interface so llama.cpp and future MLX backends share MacFlash Core."""

    name: str = "abstract"

    @abstractmethod
    async def start(
        self,
        record: ModelRecord,
        plan: ExecutionPlan,
        *,
        prompt_cache_dir: Path,
        log_dir: Path,
    ) -> EngineHandle:
        ...

    @abstractmethod
    async def stop(self, handle: EngineHandle) -> None:
        ...

    @abstractmethod
    def is_alive(self, handle: EngineHandle) -> bool:
        ...

    @abstractmethod
    def refresh_footprint(self, handle: EngineHandle) -> int:
        ...

    @abstractmethod
    async def scrape_metrics(self, handle: EngineHandle) -> tuple[dict[str, float], dict[int, int], dict[int, int]]:
        ...

    @abstractmethod
    async def proxy_http(
        self,
        handle: EngineHandle,
        method: str,
        target: str,
        headers: dict[str, str],
        body: bytes,
        writer: asyncio.StreamWriter,
    ) -> None:
        ...

    async def adjust_memory(
        self,
        handle: EngineHandle,
        *,
        cache_ram_mib: int | None = None,
        moe_cache_mib: int | None = None,
    ) -> dict[str, Any]:
        """Optional live dynamic memory adjustment (Patch 14: RAM prefix shed & elastic MoE cache)."""
        if cache_ram_mib is not None:
            handle.current_cache_ram_mib = cache_ram_mib
        if moe_cache_mib is not None:
            handle.current_moe_cache_mib = moe_cache_mib
        return {"ok": True}


class LlamaCppEngine(EngineBackend):
    """MacFlash-patched llama.cpp Metal + F_NOCACHE SSD streaming engine backend."""

    name: str = "llama.cpp"

    def __init__(self, llama_dir: Path = DEFAULT_LLAMA_DIR) -> None:
        self.llama_dir = llama_dir

    async def start(
        self,
        record: ModelRecord,
        plan: ExecutionPlan,
        *,
        prompt_cache_dir: Path,
        log_dir: Path,
    ) -> EngineHandle:
        wport = _free_port()
        log_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_llama_args(
            plan,
            "serve",
            self.llama_dir,
            host="127.0.0.1",
            port=wport,
            alias=record.id,
            prompt_cache_dir=prompt_cache_dir,
        )
        log_fh = open(log_dir / f"{record.id}.log", "ab")
        try:
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        except BaseException:
            log_fh.close()
            raise

        t0 = time.monotonic()
        healthy = False
        try:
            while time.monotonic() - t0 < 120.0:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Worker for {record.id} exited rc={proc.returncode} (see {log_dir / (record.id + '.log')})"
                    )
                try:
                    reader, writer = await asyncio.open_connection("127.0.0.1", wport)
                    try:
                        writer.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                        await writer.drain()
                        first = await asyncio.wait_for(reader.readline(), timeout=2.0)
                    finally:
                        writer.close()
                        await writer.wait_closed()
                    if b" 200 " in first:
                        healthy = True
                        break
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
                await asyncio.sleep(0.35)

            if not healthy:
                raise TimeoutError(f"Timed out waiting for worker {record.id} /health")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, timeout=3)
                except Exception:
                    proc.kill()
                    try:
                        await asyncio.to_thread(proc.wait, timeout=3)
                    except Exception:
                        pass
            try:
                log_fh.close()
            except Exception:
                pass
            raise

        fp = get_pid_phys_footprint_bytes(proc.pid)
        handle = EngineHandle(
            record=record,
            plan=plan,
            backend_name=self.name,
            port=wport,
            proc=proc,
            log_handle=log_fh,
            phys_footprint_bytes=fp,
            reserved_bytes=max(fp, int(plan.est_phys_gib * GIB)),
        )
        if plan.use_cmoe:
            try:
                scalars, _, _ = await self.scrape_metrics(handle)
                handle.metrics = scalars
                handle.sync_moe_metrics(scalars)
            except asyncio.CancelledError:
                await self.stop(handle)
                raise
            except Exception:
                pass
        return handle

    async def stop(self, handle: EngineHandle) -> None:
        proc = handle.proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            for _ in range(30):
                if proc.poll() is not None:
                    break
                await asyncio.sleep(0.25)
            if proc.poll() is None:
                proc.kill()
                try:
                    await asyncio.to_thread(proc.wait, timeout=5)
                except Exception:
                    pass
        if handle.log_handle is not None:
            try:
                handle.log_handle.close()
            except Exception:
                pass

    def is_alive(self, handle: EngineHandle) -> bool:
        return handle.proc is not None and handle.proc.poll() is None

    def refresh_footprint(self, handle: EngineHandle) -> int:
        if not self.is_alive(handle):
            return 0
        fp = get_pid_phys_footprint_bytes(handle.proc.pid)
        if fp > 0:
            handle.phys_footprint_bytes = fp
            handle.reserved_bytes = max(fp, int(handle.plan.est_phys_gib * GIB))
        return handle.phys_footprint_bytes

    async def scrape_metrics(self, handle: EngineHandle) -> tuple[dict[str, float], dict[int, int], dict[int, int]]:
        if not self.is_alive(handle):
            return {}, {}, {}
        request = b"GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        body = await asyncio.wait_for(_worker_request(handle.port, request, 512 * 1024), timeout=3)
        return parse_prometheus_metrics(body.decode("utf-8"))

    async def adjust_memory(
        self,
        handle: EngineHandle,
        *,
        cache_ram_mib: int | None = None,
        moe_cache_mib: int | None = None,
    ) -> dict[str, Any]:
        if not self.is_alive(handle):
            return {"ok": False}
        payload: dict[str, Any] = {}
        if cache_ram_mib is not None:
            payload["cache_ram_mib"] = int(cache_ram_mib)
        if moe_cache_mib is not None:
            payload["moe_cache_mib"] = int(moe_cache_mib)
        if not payload:
            return {"ok": True}

        body = json.dumps(payload).encode("utf-8")
        request = (
            f"POST /macflash/memory HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{handle.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + body
        raw = await asyncio.wait_for(_worker_request(handle.port, request, 65536), timeout=15)
        res = json.loads(raw)
        if res.get("ok", False):
            if cache_ram_mib is not None:
                handle.current_cache_ram_mib = int(cache_ram_mib)
            if handle.plan.use_cmoe:
                if "moe_max_mib" in res:
                    max_mib = int(res["moe_max_mib"] or 0)
                    if max_mib > 0:
                        handle.max_moe_cache_mib = max_mib
                if "moe_active_mib" in res:
                    handle.current_moe_cache_mib = int(res["moe_active_mib"])
            handle.last_compacted_experts = int(res.get("moe_compacted_experts", 0) or 0)
            handle.last_reclaimed_bytes = int(res.get("moe_reclaimed_bytes", 0) or 0)
        self.refresh_footprint(handle)
        return res

    async def proxy_http(
        self,
        handle: EngineHandle,
        method: str,
        target: str,
        headers: dict[str, str],
        body: bytes,
        writer: asyncio.StreamWriter,
    ) -> None:
        up_writer: asyncio.StreamWriter | None = None
        try:
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", handle.port)
            fwd_lines = [f"{method} {target} HTTP/1.1"]
            skip_hdrs = {"host", "connection", "content-length", "transfer-encoding"}
            for k, v in headers.items():
                if k not in skip_hdrs:
                    fwd_lines.append(f"{k}: {v}")
            fwd_lines.append(f"Host: 127.0.0.1:{handle.port}")
            fwd_lines.append(f"Content-Length: {len(body)}")
            fwd_lines.append("Connection: close")
            up_writer.write(("\r\n".join(fwd_lines) + "\r\n\r\n").encode("latin-1") + body)
            await up_writer.drain()

            while True:
                chunk = await up_reader.read(8192)
                if not chunk:
                    break
                writer.write(chunk)
                await writer.drain()
        finally:
            if up_writer is not None:
                try:
                    up_writer.close()
                    await up_writer.wait_closed()
                except Exception:
                    pass
