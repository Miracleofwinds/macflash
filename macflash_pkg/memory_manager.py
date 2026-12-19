"""Unified Memory Manager & Request Scheduler (oMLX EnginePool-inspired admission, single-flight & lease protection)."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from functools import cached_property
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from .cache_manager import prompt_cache_dir_for_plan
from .engine import EngineBackend, EngineHandle
from .hardware import GIB, HardwareInfo, compute_os_reserve_gib
from .planner import PROMPT_CACHE_DIR, ExecutionPlan, check_plan_budget
from .registry import CONFIG_DIR, ModelRecord


class MemoryAdmissionError(RuntimeError):
    """Raised when loading a model would breach the unified memory budget and no victim can be evicted."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = details or {}


class EnginePool:
    """Shared unified-memory resource pool with lock-free loading, single-flight dedup, and strict admission."""

    def __init__(
        self,
        backend: EngineBackend,
        *,
        budget_ratio: float = 0.68,
        admission_wait_s: float = 15.0,
        prompt_cache_base: Path = PROMPT_CACHE_DIR,
        log_dir: Path | None = None,
    ) -> None:
        self.backend = backend
        self.budget_ratio = budget_ratio
        self.admission_wait_s = admission_wait_s
        self.prompt_cache_base = prompt_cache_base
        self.log_dir = log_dir or (CONFIG_DIR / "logs")

        self.workers: dict[str, EngineHandle] = {}

        # In-flight lock-free load reservations and single-flight tasks (protected by self._cond)
        self._pending_reserved: dict[str, int] = {}
        self._pending_tier: dict[str, str] = {}
        self._pending_fingerprint: dict[str, str] = {}
        self._pending_config: dict[str, tuple[str, str, str]] = {}
        self._loading_tasks: dict[str, asyncio.Task[EngineHandle]] = {}
        self._loading_waiters: dict[str, int] = {}
        self._stopping: dict[str, asyncio.Task[None]] = {}
        self._closing = False
        self._pending_records: dict[str, ModelRecord | None] = {}

    @cached_property
    def _cond(self) -> asyncio.Condition:
        # Python 3.9 binds the condition to the event loop at construction.
        return asyncio.Condition()

    def budget_gib(self, hw: HardwareInfo) -> float:
        return hw.ram_gib * self.budget_ratio

    def _is_worker_busy(self, w: EngineHandle) -> bool:
        return (w.in_flight + w.pending_handoffs) > 0

    def active_reserved_gib(self, *, exclude_id: str | None = None) -> float:
        total_bytes = 0
        for wid, w in self.workers.items():
            if exclude_id is not None and wid == exclude_id:
                continue
            if wid in self._stopping:
                total_bytes += w.reserved_bytes
                continue
            if not self.backend.is_alive(w):
                continue
            fp = self.backend.refresh_footprint(w)
            est_bytes = int(w.plan.est_phys_gib * GIB)
            w.reserved_bytes = max(fp, est_bytes)
            total_bytes += w.reserved_bytes
        for wid, res_b in self._pending_reserved.items():
            if exclude_id is not None and wid == exclude_id:
                continue
            if wid not in self.workers:
                total_bytes += res_b
        return total_bytes / GIB

    def check_single_model_budget(self, record: ModelRecord, plan: ExecutionPlan, hw: HardwareInfo) -> None:
        """Fail fast before evicting any worker if a single model cannot fit within hardware/profile budgets."""
        ok, msg, details = check_plan_budget(
            plan, budget_ratio=self.budget_ratio, model_id=record.id, hardware=hw,
        )
        if not ok:
            raise MemoryAdmissionError(msg, details=details)

    def _eviction_plan(
        self, target_id: str, plan: ExecutionPlan, hw: HardwareInfo
    ) -> tuple[list[str], str]:
        """Simulate all constraints before releasing any idle worker."""
        projected = self.active_reserved_gib(exclude_id=target_id) + plan.est_phys_gib
        budget = self.budget_gib(hw)
        pending = sum(self._pending_reserved.values()) / GIB
        if pending + plan.est_phys_gib > hw.usable_ram_gib:
            return [], "pending_memory"
        exclusive = plan.tier == "heavy" and hw.ram_gib <= 32.5
        if exclusive and "heavy" in self._pending_tier.values():
            return [], "heavy_model_busy"
        candidates = []
        required = []
        for wid, w in self.workers.items():
            if wid == target_id:
                continue
            eligible = wid not in self._stopping and not self._is_worker_busy(w) and not w.record.pinned
            if exclusive and w.plan.tier == "heavy":
                if not eligible:
                    return [], "heavy_model_busy"
                required.append(wid)
                projected -= w.reserved_bytes / GIB
            elif eligible:
                candidates.append((wid, w))
        if projected > budget:
            # Wait for memory already being released before choosing more victims.
            if self._stopping:
                return [], "worker_stopping"
            candidates.sort(key=lambda item: (item[1].plan.tier != "heavy", item[1].last_used))
            for wid, w in candidates:
                required.append(wid)
                projected -= w.reserved_bytes / GIB
                if projected <= budget:
                    break
            if projected > budget:
                return [], "multi_model_over_budget"
        return required, ""

    def needs_eviction(self, target_id: str, target_plan: ExecutionPlan, hw: HardwareInfo) -> bool:
        existing = self.workers.get(target_id)
        if existing and self.backend.is_alive(existing) and not existing.draining:
            return False
        victims, reason = self._eviction_plan(target_id, target_plan, hw)
        return bool(victims or reason)

    def sync_record(self, record: ModelRecord) -> None:
        """Keep live worker policy/metadata synchronized with the latest ModelRecord."""
        if record.id in self._pending_records:
            self._pending_records[record.id] = record
        w = self.workers.get(record.id)
        if w is None:
            return
        w.record = record
        if w.is_stale_for(record):
            w.draining = True

    def sync_records(self, records: dict[str, ModelRecord]) -> None:
        """Synchronize all active workers after a model registry rescan."""
        for mid in self._pending_records:
            self._pending_records[mid] = records.get(mid)
        for mid, w in list(self.workers.items()):
            rec = records.get(mid)
            if rec is None:
                w.draining = True
            else:
                w.record = rec
                if w.is_stale_for(rec):
                    w.draining = True

    def _blocking_models(self, target_id: str) -> list[dict[str, Any]]:
        out = []
        for wid, w in self.workers.items():
            if wid == target_id or not self.backend.is_alive(w):
                continue
            if self._is_worker_busy(w) or w.record.pinned:
                out.append({
                    "id": wid,
                    "tier": w.plan.tier,
                    "in_flight": w.in_flight,
                    "pinned": w.record.pinned,
                    "reserved_gib": round(w.reserved_bytes / GIB, 2),
                })
        for wid, res_b in self._pending_reserved.items():
            if wid != target_id and wid not in self.workers:
                out.append({
                    "id": wid,
                    "tier": self._pending_tier.get(wid, "heavy"),
                    "loading": True,
                    "reserved_gib": round(res_b / GIB, 2),
                })
        return out

    def _clear_pending_locked(self, model_id: str) -> None:
        self._pending_records.pop(model_id, None)
        self._pending_reserved.pop(model_id, None)
        self._pending_tier.pop(model_id, None)
        self._pending_fingerprint.pop(model_id, None)
        self._pending_config.pop(model_id, None)
        self._loading_tasks.pop(model_id, None)

    async def _finish_stop(self, mid: str, worker: EngineHandle) -> None:
        # No pool lock while the backend waits for process exit. Keep its
        # reservation and ID until the backend has actually released them.
        try:
            await self.backend.stop(worker)
            if self.backend.is_alive(worker):
                raise RuntimeError(f"Worker {mid} is still running after stop")
        finally:
            async with self._cond:
                if self.workers.get(mid) is worker and not self.backend.is_alive(worker):
                    self.workers.pop(mid)
                self._stopping.pop(mid, None)
                self._cond.notify_all()

    async def _stop_worker_locked(self, model_id: str) -> bool:
        worker = self.workers.get(model_id)
        if worker is None:
            return False
        task = self._stopping.get(model_id)
        if task is None:
            worker.draining = True
            task = asyncio.create_task(self._finish_stop(model_id, worker))
            self._stopping[model_id] = task
        # Condition.wait_for releases the lock while waiting. A cancelled
        # request cannot cancel the shared cleanup task or free memory early.
        await self._cond.wait_for(lambda: self._stopping.get(model_id) is not task)
        await asyncio.shield(task)
        return True

    async def _reap_dead_locked(self) -> None:
        for mid, w in list(self.workers.items()):
            if (self.workers.get(mid) is w and mid not in self._stopping
                    and not self.backend.is_alive(w)):
                await self._stop_worker_locked(mid)

    async def _run_start_task(self, record: ModelRecord, plan: ExecutionPlan) -> EngineHandle:
        """Execute backend.start() OUTSIDE self._cond so already-loaded models stay 100% unblocked."""
        mid = record.id
        pc_dir = prompt_cache_dir_for_plan(plan, self.prompt_cache_base)
        handle: EngineHandle | None = None
        registered = False
        try:
            handle = await self.backend.start(
                record,
                plan,
                prompt_cache_dir=pc_dir,
                log_dir=self.log_dir,
            )
            async with self._cond:
                current = self._pending_records.get(mid)
                if current is None or handle.is_stale_for(current):
                    raise MemoryAdmissionError(
                        f"Model '{mid}' was removed or changed while loading. Retry with the current model.",
                        details={"reason": "model_changed", "model_id": mid},
                    )
                handle.record = current
                handle.last_used = time.time()
                handle.pending_handoffs = self._loading_waiters.get(mid, 0)
                self.workers[mid] = handle
                registered = True
                self._clear_pending_locked(mid)
                self._cond.notify_all()
            return handle
        except BaseException:
            if handle is not None and not registered:
                try:
                    await self.backend.stop(handle)
                except Exception:
                    pass
            raise
        finally:
            if not registered:
                async with self._cond:
                    self._clear_pending_locked(mid)
                    self._cond.notify_all()

    async def _acquire_or_preload(
        self,
        record: ModelRecord,
        plan_factory: Callable[[ModelRecord], tuple[HardwareInfo, ExecutionPlan]],
        *,
        wait_timeout_s: float | None = None,
        acquire_lease: bool,
    ) -> EngineHandle:
        mid = record.id
        timeout = self.admission_wait_s if wait_timeout_s is None else max(0.0, wait_timeout_s)
        deadline = time.monotonic() + timeout
        want_fp = record.info.effective_content_fingerprint
        want_cfg = (record.info.mmproj_fingerprint, record.ctx_override, record.mtp_override)

        load_task: asyncio.Task[EngineHandle] | None = None

        async with self._cond:
            while True:
                await self._reap_dead_locked()
                if self._closing:
                    raise MemoryAdmissionError("MacFlash is shutting down.")
                if mid in self._stopping:
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        try:
                            await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                            continue
                        except asyncio.TimeoutError:
                            pass
                    raise MemoryAdmissionError(f"Worker '{mid}' is still stopping.")

                # 1. Fast path: already loaded and alive
                existing = self.workers.get(mid)
                if existing is not None and self.backend.is_alive(existing):
                    existing.record = record
                    if not existing.is_stale_for(record) and not existing.draining:
                        existing.last_used = time.time()
                        if acquire_lease:
                            existing.in_flight += 1
                        return existing

                    # Stale weights/config or draining: replace safely once in_flight reaches 0
                    existing.draining = True
                    if not self._is_worker_busy(existing):
                        await self._stop_worker_locked(mid)
                        continue
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        try:
                            await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                            continue
                        except asyncio.TimeoutError:
                            pass
                    raise MemoryAdmissionError(
                        f"Model '{mid}' has a newer version pending reload, but previous worker is still busy.",
                        details={"reason": "draining_busy", "model_id": mid, "in_flight": existing.in_flight},
                    )

                # 2. Single-flight: share in-progress load task if same model version/config
                running_task = self._loading_tasks.get(mid)
                if running_task is not None:
                    if (
                        self._pending_fingerprint.get(mid) == want_fp
                        and self._pending_config.get(mid) == want_cfg
                    ):
                        self._loading_waiters[mid] = self._loading_waiters.get(mid, 0) + 1
                        load_task = running_task
                        break
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        try:
                            await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                            continue
                        except asyncio.TimeoutError:
                            pass
                    raise MemoryAdmissionError(
                        f"Timed out waiting for previous load of '{mid}' to complete before reloading new version.",
                        details={"reason": "previous_load_busy", "model_id": mid},
                    )

                # 3. Build plan & enforce single-model budget BEFORE evicting anything
                hw, plan = plan_factory(record)
                self.check_single_model_budget(record, plan, hw)

                victims, reason = self._eviction_plan(mid, plan, hw)
                if victims:
                    await self._stop_worker_locked(victims[0])
                    # State, pin policy and free memory may have changed while waiting.
                    continue
                if not reason:
                    self._pending_records[mid] = record
                    # Reserve memory inside lock and launch backend.start() outside lock!
                    self._pending_reserved[mid] = int(plan.est_phys_gib * GIB)
                    self._pending_tier[mid] = plan.tier
                    self._pending_fingerprint[mid] = want_fp
                    self._pending_config[mid] = want_cfg
                    self._loading_waiters[mid] = 1
                    load_task = asyncio.create_task(self._run_start_task(record, plan))
                    self._loading_tasks[mid] = load_task
                    break

                # Still over budget: wait ONLY if an unpinned busy worker or another in-progress load can free room
                busy_unpinned = any(
                    wid != mid and self._is_worker_busy(w) and not w.record.pinned
                    for wid, w in self.workers.items()
                )
                other_loading = any(wid != mid for wid in self._loading_tasks)
                remaining = deadline - time.monotonic()
                if (busy_unpinned or other_loading or self._stopping) and remaining > 0:
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                        continue
                    except asyncio.TimeoutError:
                        pass

                active_gib = self.active_reserved_gib(exclude_id=mid)
                budget = self.budget_gib(hw)
                blockers = self._blocking_models(mid)
                raise MemoryAdmissionError(
                    f"Insufficient unified memory to load '{mid}': "
                    f"active {active_gib:.2f} GiB + requested {plan.est_phys_gib:.2f} GiB "
                    f"= {active_gib + plan.est_phys_gib:.2f} GiB, budget {budget:.2f} GiB, constraint {reason} "
                    f"(blocking: {[b['id'] for b in blockers] or 'none'})",
                    details={
                        "reason": reason,
                        "model_id": mid,
                        "active_gib": round(active_gib, 2),
                        "requested_gib": round(plan.est_phys_gib, 2),
                        "projected_gib": round(active_gib + plan.est_phys_gib, 2),
                        "budget_gib": round(budget, 2),
                        "blocking_models": blockers,
                    },
                )

        # Phase 2: Wait for load_task OUTSIDE self._cond (zero blocking on other models!)
        assert load_task is not None
        try:
            handle = await asyncio.shield(load_task)
        except BaseException:
            should_await_cancelled = False
            async with self._cond:
                self._loading_waiters[mid] = max(0, self._loading_waiters.get(mid, 1) - 1)
                if self._loading_waiters[mid] == 0:
                    self._loading_waiters.pop(mid, None)
                if load_task.done():
                    if not load_task.cancelled() and load_task.exception() is None:
                        h = load_task.result()
                        h.pending_handoffs = max(0, h.pending_handoffs - 1)
                        self._cond.notify_all()
                elif mid not in self._loading_waiters:
                    load_task.cancel()
                    should_await_cancelled = True
            if should_await_cancelled:
                try:
                    await load_task
                except BaseException:
                    pass
            raise

        # Phase 3: Atomic handoff from pending_handoffs -> in_flight (or idle for preload)
        async with self._cond:
            self._loading_waiters[mid] = max(0, self._loading_waiters.get(mid, 1) - 1)
            if self._loading_waiters[mid] == 0:
                self._loading_waiters.pop(mid, None)
            handle.pending_handoffs = max(0, handle.pending_handoffs - 1)
            handle.last_used = time.time()
            if acquire_lease:
                handle.in_flight += 1
            else:
                self._cond.notify_all()
            return handle

    @asynccontextmanager
    async def acquire(
        self,
        record: ModelRecord,
        plan_factory: Callable[[ModelRecord], tuple[HardwareInfo, ExecutionPlan]],
        *,
        wait_timeout_s: float | None = None,
    ) -> AsyncIterator[EngineHandle]:
        """Atomically admit/load a model (outside lock) and hold an active in_flight lease."""
        handle = await self._acquire_or_preload(
            record,
            plan_factory,
            wait_timeout_s=wait_timeout_s,
            acquire_lease=True,
        )
        try:
            yield handle
        finally:
            async with self._cond:
                handle.in_flight = max(0, handle.in_flight - 1)
                handle.last_used = time.time()
                if handle.draining and not self._is_worker_busy(handle):
                    if self.workers.get(handle.record.id) is handle:
                        await self._stop_worker_locked(handle.record.id)
                self._cond.notify_all()

    async def preload(
        self,
        record: ModelRecord,
        plan_factory: Callable[[ModelRecord], tuple[HardwareInfo, ExecutionPlan]],
        *,
        wait_timeout_s: float | None = None,
    ) -> EngineHandle:
        """Load a model into the pool without holding an active request lease."""
        return await self._acquire_or_preload(
            record,
            plan_factory,
            wait_timeout_s=wait_timeout_s,
            acquire_lease=False,
        )

    async def unload(self, model_id: str, *, force: bool = False) -> bool:
        async with self._cond:
            w = self.workers.get(model_id)
            if w is None:
                return False
            if self._is_worker_busy(w) and not force:
                raise MemoryAdmissionError(
                    f"Cannot unload '{model_id}' while {w.in_flight} request(s) are in flight.",
                    details={"model_id": model_id, "in_flight": w.in_flight},
                )
            return await self._stop_worker_locked(model_id)

    async def stop_all(self) -> None:
        tasks: list[asyncio.Task[EngineHandle]] = []
        async with self._cond:
            self._closing = True
            self._cond.notify_all()
            for t in self._loading_tasks.values():
                t.cancel()
                tasks.append(t)
        for t in tasks:
            try:
                await t
            except BaseException:
                pass
        async with self._cond:
            for mid in list(self.workers.keys()):
                await self._stop_worker_locked(mid)

    async def sweep_idle(
        self,
        *,
        pressure: int,
        heavy_ttl_s: int,
        light_ttl_s: int,
        now: float | None = None,
    ) -> list[str]:
        evicted: list[str] = []
        ts = time.time() if now is None else now
        async with self._cond:
            await self._reap_dead_locked()
            for mid, w in list(self.workers.items()):
                self.backend.refresh_footprint(w)
                if self.workers.get(mid) is not w or self._is_worker_busy(w) or mid in self._stopping:
                    continue
                if w.draining:
                    await self._stop_worker_locked(mid)
                    evicted.append(mid)
                    continue
                if w.record.pinned:
                    continue
                default_ttl = light_ttl_s if w.plan.tier == "light" else heavy_ttl_s
                ttl = w.record.ttl_s if w.record.ttl_s is not None else default_ttl
                if pressure >= 2 or (ttl > 0 and (ts - w.last_used) >= ttl):
                    await self._stop_worker_locked(mid)
                    evicted.append(mid)
        return evicted


class DynamicMemoryController:
    """AIMD + Dual-Threshold Hysteresis Elastic Memory Controller with Two Hard Floors.

    Hard Floor 1: `os_reserve_gib` (never starve macOS / WindowServer).
    Hard Floor 2: `model_min_moe_mib` (>= 1024 MiB, never push MoE cache into SSD thrashing).
    Policy:
      - Fast Multiplicative Decrease (5s cooldown) on VM pressure / low available RAM / swap spike:
        1) Shed RAM prefix cache to 0 MiB (immediate SSD spillover)
        2) Shrink active MoE cache by 50% (or directly to floor on Critical pressure)
      - Slow Additive Increase (+1024 MiB step) ONLY after sustained headroom above
        `os_reserve_gib + grow_margin_gib` for >= `grow_hysteresis_s` (30s) -> zero thrashing.
    """

    def __init__(
        self,
        *,
        shrink_cooldown_s: float = 5.0,
        grow_hysteresis_s: float = 30.0,
        grow_margin_gib: float = 2.5,
        grow_step_mib: int = 1024,
        swap_spike_mib: float = 256.0,
    ) -> None:
        self.shrink_cooldown_s = shrink_cooldown_s
        self.grow_hysteresis_s = grow_hysteresis_s
        self.grow_margin_gib = grow_margin_gib
        self.grow_step_mib = grow_step_mib
        self.swap_spike_mib = swap_spike_mib

        self._last_shrink_ts: float = 0.0
        self._headroom_since_ts: float | None = None
        self._last_swap_mib: float | None = None

    async def evaluate(
        self,
        pool: EnginePool,
        hw: HardwareInfo,
        *,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        ts = time.time() if now is None else now
        os_reserve = hw.os_reserve_gib if hw.os_reserve_gib > 0 else compute_os_reserve_gib(hw.ram_gib)
        avail = hw.available_ram_gib
        pressure = hw.vm_pressure_level
        swap_step = 0.0 if self._last_swap_mib is None else max(0.0, hw.swap_used_mib - self._last_swap_mib)
        self._last_swap_mib = hw.swap_used_mib

        actions: list[dict[str, Any]] = []
        workers = [w for w in list(pool.workers.values()) if pool.backend.is_alive(w) and not w.draining]
        if not workers:
            self._headroom_since_ts = None
            return actions

        need_shrink = (pressure >= 2) or (avail < os_reserve) or (swap_step >= self.swap_spike_mib)
        if need_shrink:
            self._headroom_since_ts = None
            if (ts - self._last_shrink_ts) < self.shrink_cooldown_s:
                return actions
            any_changed = False
            for w in workers:
                target_cram: int | None = None
                target_moe: int | None = None

                # Step 1: Shed RAM prefix cache to 0 MiB immediately (spills cleanly to SSD)
                if w.current_cache_ram_mib > 0 and w.plan.cache_ssd_mib > 0:
                    target_cram = 0

                # Step 2: Multiplicative shrink of active MoE cache respecting Model Hard Floor
                if w.plan.use_cmoe and w.plan.moe_cache_mib > 0:
                    min_moe = max(1024, w.plan.min_moe_cache_mib)
                    cur_moe = w.current_moe_cache_mib
                    if cur_moe > min_moe:
                        if pressure >= 4:
                            nxt = min_moe
                        else:
                            # Halve towards floor in 512 MiB steps
                            half = max(min_moe, (cur_moe // 2 // 512) * 512)
                            if half >= cur_moe:
                                half = max(min_moe, cur_moe - 512)
                            nxt = max(min_moe, half)
                        if nxt < cur_moe:
                            target_moe = nxt

                if target_cram is not None or target_moe is not None:
                    res = await pool.backend.adjust_memory(
                        w, cache_ram_mib=target_cram, moe_cache_mib=target_moe
                    )
                    if not res.get("ok"):
                        continue
                    any_changed = True
                    actions.append({
                        "action": "shrink",
                        "model_id": w.record.id,
                        "cache_ram_mib": target_cram,
                        "moe_cache_mib": target_moe,
                        "result": res,
                    })
            if any_changed:
                self._last_shrink_ts = ts
            return actions

        # Grow path: require sustained headroom above (os_reserve + grow_margin_gib) for grow_hysteresis_s
        has_grow_headroom = (pressure <= 1) and (avail >= (os_reserve + self.grow_margin_gib))
        if not has_grow_headroom:
            # Inside hysteresis deadband -> hold steady (zero thrashing!)
            self._headroom_since_ts = None
            return actions

        if self._headroom_since_ts is None:
            self._headroom_since_ts = ts
            return actions

        if (ts - self._headroom_since_ts) < self.grow_hysteresis_s:
            return actions

        any_grown = False
        for w in workers:
            moe_ceiling = w.max_moe_cache_mib if w.max_moe_cache_mib > 0 else w.plan.moe_cache_mib

            if w.plan.use_cmoe and w.current_moe_cache_mib < moe_ceiling:
                prev_moe = w.current_moe_cache_mib
                next_step = prev_moe + self.grow_step_mib
                # When reaching ceiling, request >= plan.moe_cache_mib so C++ restores 100% of allocated slots
                target_moe = max(moe_ceiling, w.plan.moe_cache_mib) if next_step >= moe_ceiling else next_step
                res = await pool.backend.adjust_memory(w, moe_cache_mib=target_moe)
                if not res.get("ok"):
                    continue
                if res.get("moe_max_mib"):
                    rmax = int(res["moe_max_mib"])
                    if rmax > 0:
                        w.max_moe_cache_mib = rmax
                moe_ceiling = w.max_moe_cache_mib if w.max_moe_cache_mib > 0 else w.plan.moe_cache_mib
                # Convergence guard: if backend capped below target_moe without reporting moe_max_mib, clamp ceiling
                if target_moe >= moe_ceiling and w.current_moe_cache_mib < moe_ceiling:
                    w.max_moe_cache_mib = w.current_moe_cache_mib
                    moe_ceiling = w.max_moe_cache_mib
                if w.current_moe_cache_mib > prev_moe:
                    any_grown = True
                    actions.append({
                        "action": "grow",
                        "model_id": w.record.id,
                        "cache_ram_mib": None,
                        "moe_cache_mib": w.current_moe_cache_mib,
                        "result": res,
                    })
                    continue

            # MoE cache is already at its effective hardware ceiling -> restore RAM prefix cache
            if w.current_cache_ram_mib < w.plan.cache_ram_mib:
                target_cram = w.plan.cache_ram_mib
                res = await pool.backend.adjust_memory(w, cache_ram_mib=target_cram)
                if not res.get("ok"):
                    continue
                any_grown = True
                actions.append({
                    "action": "grow",
                    "model_id": w.record.id,
                    "cache_ram_mib": target_cram,
                    "moe_cache_mib": None,
                    "result": res,
                })
        if any_grown:
            self._headroom_since_ts = ts
        return actions
