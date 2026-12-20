"""Single-model Patch 14 live elastic memory guard for `macflash serve` (pure Python stdlib)."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from typing import Any, Callable

from .hardware import HardwareInfo, compute_os_reserve_gib, probe_hardware
from .planner import ExecutionPlan


def _connect_host(host: str) -> str:
    h = (host or "").strip()
    if h in ("", "0.0.0.0", "::", "[::]"):
        return "127.0.0.1"
    return h


def post_memory_control(
    host: str,
    port: int,
    payload: dict[str, Any],
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Send a Patch 14 live control request to llama-server's `POST /macflash/memory`."""
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(_connect_host(host), port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            "/macflash/memory",
            body=body,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return {"ok": False, "status": resp.status, "error": raw.decode("utf-8", errors="replace")[:200]}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            return {"ok": False, "error": "invalid JSON response"}
        parsed.setdefault("ok", True)
        return parsed
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def wait_server_health(
    host: str,
    port: int,
    stop_event: threading.Event,
    timeout_s: float = 120.0,
) -> bool:
    """Wait until local llama-server responds HTTP 200 on `GET /health`."""
    deadline = time.monotonic() + timeout_s
    target = _connect_host(host)
    while not stop_event.is_set() and time.monotonic() < deadline:
        conn = http.client.HTTPConnection(target, port, timeout=2.0)
        try:
            conn.request("GET", "/health", headers={"Connection": "close"})
            resp = conn.getresponse()
            resp.read()
            if resp.status == 200:
                return True
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
        stop_event.wait(0.5)
    return False


class ElasticMemoryGuard:
    """AIMD + dual-threshold hysteresis elastic memory controller for a single llama-server process.

    Protects two hard floors:
      1. Host OS reserve (`os_reserve_gib`): sheds RAM prefix cache to SSD (`cram=0`) and shrinks
         MoE cache via `madvise(MADV_FREE_REUSABLE)` when host memory tightens.
      2. Basic MoE decode floor (`min_moe_cache_mib`, e.g. 3,584 MiB on 24 GB Qwen4-35B) plus
         observed backend slot-rounding floor (`backend_min_moe_cache_mib`) to avoid repeat retries.
    """

    def __init__(
        self,
        plan: ExecutionPlan,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        adjust_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        shrink_cooldown_s: float = 5.0,
        grow_hysteresis_s: float = 30.0,
        grow_margin_gib: float = 2.5,
        grow_step_mib: int = 1024,
        swap_spike_mib: float = 256.0,
        poll_interval_s: float = 5.0,
    ) -> None:
        self.plan = plan
        self.host = host
        self.port = port
        self._adjust_fn = adjust_fn or (lambda payload: post_memory_control(self.host, self.port, payload))

        self.shrink_cooldown_s = shrink_cooldown_s
        self.grow_hysteresis_s = grow_hysteresis_s
        self.grow_margin_gib = grow_margin_gib
        self.grow_step_mib = grow_step_mib
        self.swap_spike_mib = swap_spike_mib
        self.poll_interval_s = poll_interval_s

        self.current_moe_cache_mib: int = plan.moe_cache_mib
        self.max_moe_cache_mib: int = max(plan.moe_cache_mib, plan.ideal_moe_cache_mib)
        self.min_moe_cache_mib: int = plan.min_moe_cache_mib
        self.backend_min_moe_cache_mib: int = 0
        self.current_cache_ram_mib: int = plan.cache_ram_mib
        self.ideal_cache_ram_mib: int = max(plan.cache_ram_mib, plan.ideal_cache_ram_mib)

        self._last_shrink_ts: float = 0.0
        self._headroom_since_ts: float | None = None
        self._last_swap_mib: float | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def sync_from_backend(self) -> dict[str, Any] | None:
        """Query llama-server's actual slot-aligned active/max MoE cache MiB on startup."""
        res = self._adjust_fn({})
        if not isinstance(res, dict) or not res.get("ok"):
            return None
        if res.get("moe_max_mib"):
            rmax = int(res["moe_max_mib"])
            if rmax > 0:
                self.max_moe_cache_mib = rmax
        if res.get("moe_active_mib") is not None:
            ract = int(res["moe_active_mib"])
            if ract > 0:
                self.current_moe_cache_mib = ract
        return res

    def _apply_control(
        self,
        *,
        cache_ram_mib: int | None = None,
        moe_cache_mib: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if cache_ram_mib is not None:
            payload["cache_ram_mib"] = int(cache_ram_mib)
        if moe_cache_mib is not None:
            payload["moe_cache_mib"] = int(moe_cache_mib)
        if not payload:
            return {"ok": True}
        res = self._adjust_fn(payload)
        if not isinstance(res, dict) or not res.get("ok"):
            return res if isinstance(res, dict) else {"ok": False, "error": "invalid response"}
        if moe_cache_mib is not None:
            if "moe_active_mib" in res and res["moe_active_mib"] is not None:
                self.current_moe_cache_mib = int(res["moe_active_mib"])
            else:
                self.current_moe_cache_mib = int(moe_cache_mib)
            if res.get("moe_max_mib"):
                rmax = int(res["moe_max_mib"])
                if rmax > 0:
                    self.max_moe_cache_mib = rmax
        if cache_ram_mib is not None:
            if "cache_ram_mib" in res and res["cache_ram_mib"] is not None:
                self.current_cache_ram_mib = int(res["cache_ram_mib"])
            else:
                self.current_cache_ram_mib = int(cache_ram_mib)
        return res

    def step(self, hw: HardwareInfo, *, now: float | None = None) -> dict[str, Any] | None:
        """Evaluate one control tick against `hw` and issue a live resize/spill if needed."""
        ts = time.time() if now is None else now
        os_reserve = hw.os_reserve_gib if hw.os_reserve_gib > 0 else compute_os_reserve_gib(hw.ram_gib)
        avail = hw.available_ram_gib
        pressure = hw.vm_pressure_level
        swap_step = 0.0 if self._last_swap_mib is None else max(0.0, hw.swap_used_mib - self._last_swap_mib)
        self._last_swap_mib = hw.swap_used_mib

        need_shrink = (pressure >= 2) or (avail < os_reserve) or (swap_step >= self.swap_spike_mib)
        if need_shrink:
            self._headroom_since_ts = None
            if (ts - self._last_shrink_ts) < self.shrink_cooldown_s:
                return None

            target_cram: int | None = None
            target_moe: int | None = None

            if self.current_cache_ram_mib > 0 and self.plan.cache_ssd_mib > 0:
                target_cram = 0

            planned_min = max(1024, self.min_moe_cache_mib)
            effective_min = max(planned_min, self.backend_min_moe_cache_mib)
            if self.plan.use_cmoe and self.plan.moe_cache_mib > 0:
                cur_moe = self.current_moe_cache_mib
                if cur_moe > effective_min:
                    if pressure >= 4:
                        nxt = effective_min
                    else:
                        half = max(effective_min, (cur_moe // 2 // 512) * 512)
                        if half >= cur_moe:
                            half = max(effective_min, cur_moe - 512)
                        nxt = max(effective_min, half)
                    if nxt < cur_moe:
                        target_moe = nxt

            if target_cram is None and target_moe is None:
                return None

            prev_moe = self.current_moe_cache_mib
            prev_cram = self.current_cache_ram_mib
            res = self._apply_control(cache_ram_mib=target_cram, moe_cache_mib=target_moe)
            if not res.get("ok"):
                return None

            if target_moe is not None:
                # Latch actual backend floor when C++ rounds above requested floor or makes no progress
                if (target_moe <= planned_min and self.current_moe_cache_mib > target_moe) or (
                    self.current_moe_cache_mib >= prev_moe
                ):
                    self.backend_min_moe_cache_mib = max(
                        self.backend_min_moe_cache_mib, self.current_moe_cache_mib
                    )

            moe_dropped = target_moe is not None and self.current_moe_cache_mib < prev_moe
            cram_dropped = target_cram is not None and self.current_cache_ram_mib < prev_cram
            if moe_dropped or cram_dropped:
                self._last_shrink_ts = ts
                return {
                    "action": "shrink",
                    "cache_ram_mib": self.current_cache_ram_mib if cram_dropped else None,
                    "moe_cache_mib": self.current_moe_cache_mib if moe_dropped else None,
                    "result": res,
                }
            return None

        # Grow path: require sustained headroom above (os_reserve + grow_margin_gib) for grow_hysteresis_s
        has_grow_headroom = (pressure <= 1) and (avail >= (os_reserve + self.grow_margin_gib))
        if not has_grow_headroom:
            self._headroom_since_ts = None
            return None

        if self._headroom_since_ts is None:
            self._headroom_since_ts = ts
            return None

        if (ts - self._headroom_since_ts) < self.grow_hysteresis_s:
            return None

        moe_ceiling = self.max_moe_cache_mib if self.max_moe_cache_mib > 0 else max(self.plan.moe_cache_mib, self.plan.ideal_moe_cache_mib)

        # Step 1: Online MoE hot grow up to backend's actual reserved ceiling (re-checking usable RAM!)
        if self.plan.use_cmoe and self.current_moe_cache_mib < moe_ceiling:
            prev_moe = self.current_moe_cache_mib
            usable_mib = max(0, int(hw.usable_ram_gib * 1024))
            max_affordable = prev_moe + (usable_mib // 64) * 64
            target_moe = prev_moe
            if max_affordable > prev_moe:
                next_step = min(prev_moe + self.grow_step_mib, max_affordable)
                if next_step >= moe_ceiling:
                    target_moe = max(moe_ceiling, self.plan.ideal_moe_cache_mib, self.plan.moe_cache_mib)
                elif (next_step - prev_moe) >= 256:
                    target_moe = next_step
            if target_moe > prev_moe:
                res = self._apply_control(moe_cache_mib=target_moe)
                if not res.get("ok"):
                    return None
                moe_ceiling = self.max_moe_cache_mib if self.max_moe_cache_mib > 0 else max(self.plan.moe_cache_mib, self.plan.ideal_moe_cache_mib)
                if target_moe >= moe_ceiling and self.current_moe_cache_mib < moe_ceiling:
                    self.max_moe_cache_mib = self.current_moe_cache_mib
                if self.current_moe_cache_mib > prev_moe:
                    self.backend_min_moe_cache_mib = 0
                    self._headroom_since_ts = ts
                    return {
                        "action": "grow",
                        "cache_ram_mib": None,
                        "moe_cache_mib": self.current_moe_cache_mib,
                        "result": res,
                    }

        # Step 2: MoE is at ceiling (including slot-rounded ceilings like 5885 vs 5888 MiB) -> recover cram
        if self.current_cache_ram_mib < self.ideal_cache_ram_mib:
            extra_cram_gib = (self.ideal_cache_ram_mib - self.current_cache_ram_mib) / 1024.0
            if hw.usable_ram_gib >= extra_cram_gib:
                res = self._apply_control(cache_ram_mib=self.ideal_cache_ram_mib)
                if not res.get("ok"):
                    return None
                self._headroom_since_ts = ts
                return {
                    "action": "grow",
                    "cache_ram_mib": self.current_cache_ram_mib,
                    "moe_cache_mib": None,
                    "result": res,
                }

        return None

    def _run_loop(self) -> None:
        if not wait_server_health(self.host, self.port, self._stop_event):
            return
        try:
            self.sync_from_backend()
        except Exception:
            pass
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                hw = probe_hardware()
                act = self.step(hw)
                if act:
                    parts: list[str] = []
                    if act["moe_cache_mib"] is not None:
                        parts.append(f"moe_cache={act['moe_cache_mib']} MiB")
                    if act["cache_ram_mib"] is not None:
                        parts.append(f"cram={act['cache_ram_mib']} MiB")
                    print(
                        f"[macflash elastic] {act['action']}: {', '.join(parts)} "
                        f"(avail={hw.available_ram_gib:.1f} GiB, pressure={hw.vm_pressure_level})",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception:
                continue

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="macflash-elastic-guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
