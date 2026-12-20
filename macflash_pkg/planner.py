"""Hardware-adaptive Long-Context-First execution planner for Apple Silicon."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gguf import GGUFModelInfo
from .hardware import GIB, MIB, HardwareInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
PATCH_FILE = ROOT_DIR / "patches" / "macflash-llama-cpp.patch"
DEFAULT_LLAMA_DIR = ROOT_DIR / "third_party" / "llama.cpp"
DEFAULT_SLOT_DIR = ROOT_DIR / "var" / "slots"
CACHE_DIR = Path.home() / ".cache" / "macflash"
PINS_DIR = CACHE_DIR / "pins"
PROMPT_CACHE_DIR = CACHE_DIR / "prompt-cache"

BUILTIN_QWEN4_40L_PINS = [39, 13, 9, 1, 22, 23, 2, 5, 12, 18, 14, 11]


@dataclass
class ExecutionPlan:
    hw: HardwareInfo
    model: GGUFModelInfo
    profile: str
    target_metal_mib: int
    ctx_size: int
    n_batch: int
    n_ubatch: int
    use_cmoe: bool
    use_fit_on: bool
    moe_cache_mib: int
    pinned_layers: list[int]
    pin_source: str
    use_mtp: bool
    cache_ram_mib: int
    cache_ssd_mib: int
    tier: str  # light | heavy
    est_kv_rs_mib: int
    est_compute_mib: int
    est_metal_total_mib: int
    est_phys_gib: float
    ot_spec: str
    notes: list[str] = field(default_factory=list)
    fits_budget: bool = True
    budget_error: str = ""
    min_moe_cache_mib: int = 0
    ideal_moe_cache_mib: int = 0
    ideal_cache_ram_mib: int = -1
    structural_fits_budget: bool = True
    host_tightened: bool = False
    est_decode_tps: float = 0.0

    def __post_init__(self) -> None:
        if self.ideal_moe_cache_mib <= 0:
            self.ideal_moe_cache_mib = self.moe_cache_mib
        if self.ideal_cache_ram_mib < 0:
            self.ideal_cache_ram_mib = self.cache_ram_mib
        self.structural_fits_budget = self.fits_budget
        if self.fits_budget and self.est_phys_gib > self.hw.usable_ram_gib:
            self.fits_budget = False
            self.budget_error = _host_budget_error(self.hw, self.est_phys_gib)


def _host_budget_error(hw: HardwareInfo, requested: float) -> str:
    return (f"Host memory budget exceeded. Need {requested:.2f} GiB with "
            f"{hw.available_ram_gib:.2f} GiB available and {hw.os_reserve_gib:.2f} GiB reserved for macOS. "
            "Free memory or reduce --ctx before loading.")


def _load_calibrated_pins(model: GGUFModelInfo, pins_dir: Path = PINS_DIR) -> tuple[list[int], str]:
    pin_file = pins_dir / f"{model.fingerprint}.json"
    if pin_file.exists():
        try:
            data = json.loads(pin_file.read_text(encoding="utf-8"))
            seen: set[int] = set()
            layers: list[int] = []
            for x in data.get("ranked_layers", []):
                il = int(x)
                if il in model.moe_layer_bytes and il not in seen:
                    seen.add(il)
                    layers.append(il)
            total_moe = len(model.moe_layer_bytes)
            min_required_layers = max(1, int(math.ceil(total_moe * 0.90))) if total_moe > 0 else 0
            source = str(data.get("source", ""))
            tokens_obs = int(data.get("tokens_observed", 0) or 0)
            coverage_ok = total_moe > 0 and len(layers) >= min_required_layers
            tokens_ok = (source != "online-auto-learn") or (tokens_obs >= 512)
            if layers and coverage_ok and tokens_ok:
                return layers, f"calibrated ({pin_file.name})"
        except Exception:
            pass
    if model.arch == "qwen4exp" and len(model.moe_layer_bytes) == 40:
        return [il for il in BUILTIN_QWEN4_40L_PINS if il in model.moe_layer_bytes], "builtin-qwen4-entropy"
    return [], "none"


def estimate_kv_rs_compute_mib(model: GGUFModelInfo, ctx: int, ubatch: int, use_mtp: bool) -> tuple[int, int]:
    """Estimate KV cache + recurrent state + compute buffer MiB (supports QSA, MLA, GQA)."""
    if model.role in ("embedding", "rerank"):
        return 16, 128

    if model.arch == "qwen4exp":
        # QSA KV (1440 MiB @ 256K) + Indexer KV (360 MiB @ 256K) + DeltaNet RS (63 MiB)
        kv_bytes = int(model.n_kv_layers * ctx * (2 * 256 * 2 + 256) * (18.0 / 32.0))
        rs_bytes = 64 * MIB
        compute_mib = 850 if ubatch <= 256 else (1120 if ubatch <= 512 else 1440)
    elif model.is_mla:
        # MLA stores compressed latent (kv_lora_rank) + decoupled RoPE key per token (1 head)
        elems_per_tok = max(128, model.kv_lora_rank + model.qk_rope_head_dim)
        kv_bytes = int(model.n_kv_layers * ctx * elems_per_tok * (18.0 / 32.0))
        rs_bytes = model.n_ssm_layers * 2 * MIB
        compute_mib = 448 if ubatch <= 256 else (768 if ubatch <= 512 else 1152)
        if use_mtp:
            compute_mib += 192
    else:
        kv_bytes = int(model.n_kv_layers * ctx * model.n_head_kv * (model.head_k + model.head_v) * (18.0 / 32.0))
        rs_bytes = model.n_ssm_layers * 2 * MIB
        compute_mib = 384 if ubatch <= 256 else (640 if ubatch <= 512 else 960)
        if use_mtp:
            compute_mib += 192

    return int(math.ceil((kv_bytes + rs_bytes) / MIB)), compute_mib


def _auto_cache_ram_mib(ram_gib: float, vm_pressure_level: int, role: str) -> int:
    if role in ("embedding", "rerank"):
        return 0
    # Under OS memory pressure, shed RAM hot prompt cache completely (SSD tier preserves prefixes!)
    if vm_pressure_level >= 2:
        return 0
    if ram_gib <= 16.5:
        return 256
    if ram_gib <= 32.5:
        return 512
    if ram_gib <= 64.5:
        return 1024
    return 2048


def compute_target_metal_mib(hw: HardwareInfo, profile: str = "balanced") -> int:
    """Single-source-of-truth Metal working-set budget shared by planner and auto-quant selector."""
    if profile == "eco":
        return int(min(hw.metal_rec_mib * 0.65, hw.ram_gib * 1024 * 0.44))
    if profile == "max":
        return int(min(hw.metal_rec_mib * 0.88, hw.ram_gib * 1024 * 0.74))
    return int(min(hw.metal_rec_mib * 0.85, hw.ram_gib * 1024 * 0.63))


def _estimate_gpu_bandwidth_gbps(hw: HardwareInfo) -> float:
    chip = (hw.chip or "").lower()
    if "ultra" in chip:
        return 800.0
    if "max" in chip:
        return 450.0
    if "pro" in chip:
        return 250.0
    if hw.ram_gib >= 96.0:
        return 500.0
    if hw.ram_gib >= 36.0:
        return 350.0
    if hw.ram_gib >= 24.0:
        return 240.0
    return 120.0


def estimate_decode_tps(
    hw: HardwareInfo,
    model: GGUFModelInfo,
    *,
    use_fit_on: bool,
    use_cmoe: bool,
    target_metal_mib: int,
    pinned_mib: int,
    moe_cache_mib: int,
    kv_rs_mib: int,
    use_mtp: bool,
) -> float:
    """Roofline decode tok/s estimator across Dense GPU, Dense offload, MoE GPU, and MoE SSD streaming."""
    if model.role in ("embedding", "rerank"):
        return 0.0
    bw_gpu = _estimate_gpu_bandwidth_gbps(hw) * 0.72
    non_moe_gb = model.non_moe_gpu_bytes / GIB
    kv_read_gb = (kv_rs_mib / 1024.0) * 0.15

    if not model.is_moe:
        if not use_fit_on:
            t_ms = ((non_moe_gb + kv_read_gb) / max(1.0, bw_gpu)) * 1000.0 + 3.0
        else:
            gpu_cap_gb = max(0.0, (target_metal_mib - kv_rs_mib - 512) / 1024.0)
            gpu_w = min(non_moe_gb, gpu_cap_gb)
            off_w = max(0.0, non_moe_gb - gpu_w)
            bw_off = 4.5 if non_moe_gb > hw.ram_gib * 0.85 else 25.0
            t_ms = ((gpu_w + kv_read_gb) / max(1.0, bw_gpu) + off_w / bw_off) * 1000.0 + 5.0
        tps = 1000.0 / max(1.0, t_ms)
        return round(tps * (1.25 if use_mtp else 1.0), 1)

    total_moe_gb = model.total_moe_bytes / GIB
    active_frac = (model.n_expert_used / model.n_experts) if (model.n_experts > 0 and model.n_expert_used > 0) else 0.0625
    active_moe_gb = total_moe_gb * active_frac
    gpu_base_ms = ((non_moe_gb + active_moe_gb + kv_read_gb) / max(1.0, bw_gpu)) * 1000.0 + 4.0

    if not use_cmoe:
        tps = 1000.0 / max(1.0, gpu_base_ms)
        return round(tps * (1.25 if use_mtp else 1.0), 1)

    unpinned_mib = max(1.0, (model.total_moe_bytes / MIB) - pinned_mib)
    unpinned_frac = min(1.0, unpinned_mib / max(1.0, model.total_moe_bytes / MIB))
    cov = min(1.0, max(0.0, moe_cache_mib / unpinned_mib))
    miss_rate = min(0.90, max(0.02, 0.03 + 0.55 * ((1.0 - cov) ** 3.2)))
    ssd_read_gb = active_moe_gb * unpinned_frac * miss_rate
    ssd_ms = (ssd_read_gb / 6.5) * 1000.0
    tps = 1000.0 / max(1.0, gpu_base_ms + ssd_ms)
    return round(tps * (1.25 if use_mtp else 1.0), 1)


def _compute_basic_moe_floor_mib(
    static_moe_cache_mib: int,
    unpinned_moe_mib: int,
    min_cache_mib: int,
    *,
    n_experts: int = 0,
    n_expert_used: int = 0,
) -> int:
    """Unified Basic MoE cache floor derived from active-expert Zipf physics (preserves 20+ tok/s decode)."""
    if static_moe_cache_mib <= 0:
        return 0
    active_frac = (n_expert_used / n_experts) if (n_experts > 0 and n_expert_used > 0) else 0.0
    zipf_ratio = min(0.45, max(0.27, active_frac * 4.5))
    model_physics_floor = (int(unpinned_moe_mib * zipf_ratio) // 64) * 64 if unpinned_moe_mib > 0 else 0
    cap_floor = (int(static_moe_cache_mib * 0.70) // 64) * 64
    perf_floor = min(model_physics_floor, cap_floor)
    return min(static_moe_cache_mib, max(min_cache_mib, perf_floor))


def build_plan(
    hw: HardwareInfo,
    model: GGUFModelInfo,
    profile: str = "balanced",
    ctx_arg: str = "auto",
    mtp_arg: str = "auto",
    pin_layers_arg: str | None = None,
    batch_override: int | None = None,
    ubatch_override: int | None = None,
    cache_ssd_mib: int = 16384,
) -> ExecutionPlan:
    ram_gib = hw.ram_gib
    notes: list[str] = []

    if model.arch != "qwen4exp":
        notes.append(
            f"Experimental: MacFlash currently focuses on Qwen4-35B-A3B (qwen4exp); "
            f"detected arch '{model.arch}' — running in experimental mode."
        )

    target_metal_mib = compute_target_metal_mib(hw, profile)

    ideal_cache_ram_mib = _auto_cache_ram_mib(ram_gib, 1, model.role)
    cache_ram_mib = _auto_cache_ram_mib(ram_gib, hw.vm_pressure_level, model.role)
    if hw.vm_pressure_level >= 2:
        notes.append("System memory pressure elevated — dropping RAM prompt cache to 0 MiB (SSD-only spillover).")

    use_mtp = (mtp_arg == "on") or (mtp_arg == "auto" and model.has_mtp and ram_gib >= 20.0 and hw.vm_pressure_level == 1)
    if mtp_arg == "on" and not model.has_mtp:
        use_mtp = False
    if model.role in ("embedding", "rerank"):
        use_mtp = False

    if ubatch_override is not None:
        ubatch = ubatch_override
    elif model.role in ("embedding", "rerank"):
        ubatch = 512
    else:
        ubatch = 1024 if ram_gib >= 24.0 else (512 if ram_gib >= 16.0 else 256)

    if batch_override is not None:
        batch = batch_override
    elif model.role in ("embedding", "rerank"):
        batch = 2048
    elif ram_gib >= 24.0:
        batch = 16384 if use_mtp else 32768
    elif ram_gib >= 16.0:
        batch = 8192
    else:
        batch = 2048

    if batch_override is None and hw.vm_pressure_level >= 2:
        batch = min(batch, 4096 if hw.vm_pressure_level >= 4 else 8192)

    non_moe_mib = int(math.ceil(model.non_moe_gpu_bytes / MIB))
    mmproj_mib = int(math.ceil(model.mmproj_bytes / MIB))
    total_moe_mib = int(math.ceil(model.total_moe_bytes / MIB))

    # Architecture-aware context selection:
    # - Dense: Weight-First solver keeps 100% of weights resident in GPU before maximizing context
    # - MoE: Long-Context-First solver locks KV/RS before MoE cache / pinning / MTP / RAM prompt cache
    max_ctx = min(model.ctx_train, 262144) if model.ctx_train > 0 else 262144
    if ctx_arg != "auto":
        ctx_size = min(int(ctx_arg), model.ctx_train if model.ctx_train > 0 else int(ctx_arg))
    elif model.role in ("embedding", "rerank"):
        ctx_size = min(model.ctx_train if model.ctx_train > 0 else 8192, 8192)
    elif not model.is_moe:
        ctx_size = min(max_ctx, 8192)
        ub_cands = [ubatch] if ubatch_override is not None else [u for u in (ubatch, 512, 256) if u <= ubatch]
        ub_cands = list(dict.fromkeys(ub_cands))
        found_dense_ctx = False
        for cand in (262144, 131072, 65536, 32768, 16384, 8192, 4096):
            if cand > max_ctx:
                continue
            for ub_c in ub_cands:
                kv_m, comp_m = estimate_kv_rs_compute_mib(model, cand, ub_c, use_mtp)
                est_phys_c = ((kv_m + comp_m + mmproj_mib) + non_moe_mib * 0.65) / 1024.0
                if (non_moe_mib + mmproj_mib + kv_m + comp_m) <= target_metal_mib and est_phys_c <= ram_gib * 0.68:
                    ctx_size = cand
                    ubatch = ub_c
                    found_dense_ctx = True
                    break
            if found_dense_ctx:
                break
        if not found_dense_ctx and ubatch_override is None:
            ubatch = min(ubatch, 256)
    elif model.arch == "qwen4exp":
        if ram_gib >= 24.0:
            ctx_size = min(262144, max_ctx)
        elif ram_gib >= 18.0:
            ctx_size = min(131072, max_ctx)
        elif ram_gib >= 16.0:
            ctx_size = min(65536, max_ctx)
        else:
            ctx_size = min(16384, max_ctx)
    else:
        ctx_size = 8192
        for cand in (262144, 131072, 65536, 32768, 16384, 8192):
            if cand > max_ctx:
                continue
            kv_m, _ = estimate_kv_rs_compute_mib(model, cand, ubatch, use_mtp)
            if kv_m <= target_metal_mib * (0.28 if model.is_mla else 0.25):
                ctx_size = cand
                break

    kv_rs_mib, compute_mib = estimate_kv_rs_compute_mib(model, ctx_size, ubatch, use_mtp)
    fixed_mib = non_moe_mib + mmproj_mib + kv_rs_mib + compute_mib

    tier = "light" if (model.role in ("embedding", "rerank") or (model.total_disk_bytes + kv_rs_mib * MIB) <= 3.5 * GIB) else "heavy"

    # Case 1: Dense / Embedding / Rerank models
    if not model.is_moe:
        ot_spec = "per_layer_token_embd=CPU" if model.engram_bytes > 0 else ""
        if fixed_mib > target_metal_mib:
            # Over-RAM dense protection: avoid blind -ngl 99 -fit off OOM crash!
            non_offloadable_mib = kv_rs_mib + compute_mib + mmproj_mib
            non_off_exceeded = non_offloadable_mib > target_metal_mib
            dense_exceeds_ram = (non_moe_mib + mmproj_mib) > int(ram_gib * 1024 * 0.95)
            fits_budget = (not non_off_exceeded) and (not dense_exceeds_ram)
            budget_error = ""
            if non_off_exceeded:
                budget_error = (
                    f"Single-model Metal budget exceeded: non-offloadable KV+compute+mmproj "
                    f"({non_offloadable_mib} MiB) > target {target_metal_mib} MiB (ctx={ctx_size}). "
                    "Try a smaller --ctx or higher-RAM profile."
                )
                notes.append(budget_error)
            elif dense_exceeds_ram:
                budget_error = (
                    f"Dense model weights ({(non_moe_mib + mmproj_mib) / 1024.0:.2f} GiB) exceed 95% of "
                    f"total RAM ({ram_gib:.1f} GiB) — SSD-thrashing partial offload would run at <2 tok/s. "
                    "Use a smaller quant (e.g., IQ3_XS/IQ4_XS) or an MoE model."
                )
                notes.append(budget_error)
            else:
                notes.append(
                    f"Dense model budget ({fixed_mib} MiB) exceeds Metal target ({target_metal_mib} MiB): "
                    "enabling safe `-fit on` partial offload. Note: dense models larger than Metal target are "
                    "bandwidth-bound; consider a lower quant (e.g., IQ3/IQ4) or an MoE model."
                )
            est_metal_dense = non_offloadable_mib if non_off_exceeded else target_metal_mib
            est_phys = (
                (non_offloadable_mib / 1024.0)
                if non_off_exceeded
                else min(ram_gib * 0.65, (target_metal_mib * 0.72) / 1024.0)
            )
            est_tps = estimate_decode_tps(
                hw, model, use_fit_on=True, use_cmoe=False,
                target_metal_mib=target_metal_mib, pinned_mib=0,
                moe_cache_mib=0, kv_rs_mib=kv_rs_mib, use_mtp=False,
            )
            return ExecutionPlan(
                hw=hw,
                model=model,
                profile=profile,
                target_metal_mib=target_metal_mib,
                ctx_size=ctx_size,
                n_batch=min(batch, ctx_size, 2048),
                n_ubatch=min(ubatch, ctx_size, 256),
                use_cmoe=False,
                use_fit_on=True,
                moe_cache_mib=0,
                pinned_layers=[],
                pin_source="dense-over-ram-fit",
                use_mtp=False,
                cache_ram_mib=0,
                cache_ssd_mib=0 if model.role in ("embedding", "rerank") else cache_ssd_mib,
                tier="heavy",
                est_kv_rs_mib=kv_rs_mib,
                est_compute_mib=compute_mib,
                est_metal_total_mib=est_metal_dense,
                est_phys_gib=est_phys,
                ot_spec=ot_spec,
                notes=notes,
                fits_budget=fits_budget,
                budget_error=budget_error,
                ideal_cache_ram_mib=0,
                est_decode_tps=est_tps,
            )

        notes.append("Dense model detected — running full GPU resident without MoE offload.")
        est_tps = estimate_decode_tps(
            hw, model, use_fit_on=False, use_cmoe=False,
            target_metal_mib=target_metal_mib, pinned_mib=0,
            moe_cache_mib=0, kv_rs_mib=kv_rs_mib, use_mtp=use_mtp,
        )
        return ExecutionPlan(
            hw=hw,
            model=model,
            profile=profile,
            target_metal_mib=target_metal_mib,
            ctx_size=ctx_size,
            n_batch=min(batch, ctx_size),
            n_ubatch=min(ubatch, ctx_size),
            use_cmoe=False,
            use_fit_on=False,
            moe_cache_mib=0,
            pinned_layers=[],
            pin_source="dense-model",
            use_mtp=use_mtp,
            cache_ram_mib=cache_ram_mib,
            cache_ssd_mib=0 if model.role in ("embedding", "rerank") else cache_ssd_mib,
            tier=tier,
            est_kv_rs_mib=kv_rs_mib,
            est_compute_mib=compute_mib,
            est_metal_total_mib=fixed_mib,
            est_phys_gib=((kv_rs_mib + compute_mib + mmproj_mib) + non_moe_mib * 0.65) / 1024.0,
            ot_spec=ot_spec,
            notes=notes,
            ideal_cache_ram_mib=ideal_cache_ram_mib,
            est_decode_tps=est_tps,
        )

    # Case 2: MoE model fits 100% resident in unified memory
    if fixed_mib + total_moe_mib <= target_metal_mib:
        ot_spec = "per_layer_token_embd=CPU" if model.engram_bytes > 0 else ""
        notes.append(
            f"Full model fits in Metal budget ({fixed_mib + total_moe_mib} MiB <= {target_metal_mib} MiB): "
            "disabling -cmoe for 100% resident GPU speed (0 splits, 0 SSD reads)."
        )
        est_tps = estimate_decode_tps(
            hw, model, use_fit_on=False, use_cmoe=False,
            target_metal_mib=target_metal_mib, pinned_mib=0,
            moe_cache_mib=0, kv_rs_mib=kv_rs_mib, use_mtp=use_mtp,
        )
        return ExecutionPlan(
            hw=hw,
            model=model,
            profile=profile,
            target_metal_mib=target_metal_mib,
            ctx_size=ctx_size,
            n_batch=min(batch, ctx_size),
            n_ubatch=min(ubatch, ctx_size),
            use_cmoe=False,
            use_fit_on=False,
            moe_cache_mib=0,
            pinned_layers=[],
            pin_source="full-resident",
            use_mtp=use_mtp,
            cache_ram_mib=cache_ram_mib,
            cache_ssd_mib=cache_ssd_mib,
            tier=tier,
            est_kv_rs_mib=kv_rs_mib,
            est_compute_mib=compute_mib,
            est_metal_total_mib=fixed_mib + total_moe_mib,
            est_phys_gib=((kv_rs_mib + compute_mib + mmproj_mib) + (non_moe_mib + total_moe_mib) * 0.60) / 1024.0,
            ot_spec=ot_spec,
            notes=notes,
            ideal_cache_ram_mib=ideal_cache_ram_mib,
            est_decode_tps=est_tps,
        )

    # Case 3: Offloaded MoE cache mode (-cmoe) + automatic high-entropy layer pinning
    min_cache_mib = min(1024, max(256, total_moe_mib))
    active_frac = (model.n_expert_used / model.n_experts) if (model.n_experts > 0 and model.n_expert_used > 0) else 0.0625
    min_viable_moe_ratio = min(0.30, max(0.15, active_frac * 2.5))
    needed_moe_mib = (
        max(min_cache_mib, int(math.ceil(total_moe_mib * min_viable_moe_ratio)))
        if total_moe_mib >= 20480
        else min_cache_mib
    )

    # Graceful auto-degradation when ctx_arg == "auto" and fixed overhead squeezes MoE cache
    if ctx_arg == "auto" and (target_metal_mib - fixed_mib) < needed_moe_mib:
        if use_mtp and mtp_arg == "auto":
            use_mtp = False
            kv_rs_mib, compute_mib = estimate_kv_rs_compute_mib(model, ctx_size, ubatch, use_mtp)
            fixed_mib = non_moe_mib + mmproj_mib + kv_rs_mib + compute_mib
            notes.append("Budget tight — disabled auto MTP to preserve MoE cache headroom.")
        if ubatch_override is None and (target_metal_mib - fixed_mib) < needed_moe_mib:
            for ub_cand in (512, 256):
                if ub_cand < ubatch:
                    ubatch = ub_cand
                    kv_rs_mib, compute_mib = estimate_kv_rs_compute_mib(model, ctx_size, ubatch, use_mtp)
                    fixed_mib = non_moe_mib + mmproj_mib + kv_rs_mib + compute_mib
                    if (target_metal_mib - fixed_mib) >= needed_moe_mib:
                        break
        if (target_metal_mib - fixed_mib) < needed_moe_mib:
            for ctx_cand in (131072, 65536, 32768, 16384, 8192, 4096):
                if ctx_cand < ctx_size:
                    ctx_size = ctx_cand
                    kv_rs_mib, compute_mib = estimate_kv_rs_compute_mib(model, ctx_size, ubatch, use_mtp)
                    fixed_mib = non_moe_mib + mmproj_mib + kv_rs_mib + compute_mib
                    if (target_metal_mib - fixed_mib) >= needed_moe_mib:
                        notes.append(f"Auto-reduced context to {ctx_size} to stay within {target_metal_mib} MiB Metal budget.")
                        break

    raw_moe_budget_mib = target_metal_mib - fixed_mib

    if raw_moe_budget_mib < min_cache_mib:
        # Never force a 2 GiB MoE cache floor past target_metal_mib!
        moe_cache_mib = max(0, (raw_moe_budget_mib // 64) * 64)
        est_metal_total = fixed_mib + max(min_cache_mib, moe_cache_mib)
        est_phys_gib = max(
            est_metal_total * 0.85,
            kv_rs_mib + mmproj_mib + compute_mib * 0.7 + max(min_cache_mib, moe_cache_mib) + (900 if use_mtp else 200),
        ) / 1024.0
        # Find highest feasible context hint for actionable error message
        suggested_ctx = None
        for ctx_cand in (262144, 131072, 65536, 32768, 16384, 8192, 4096):
            if ctx_cand >= ctx_size:
                continue
            kv_c, comp_c = estimate_kv_rs_compute_mib(model, ctx_cand, ubatch, use_mtp)
            if (non_moe_mib + mmproj_mib + kv_c + comp_c + min_cache_mib) <= target_metal_mib:
                suggested_ctx = ctx_cand
                break
        hint = f" Try --ctx {suggested_ctx} or a larger memory profile." if suggested_ctx else " Try a smaller quant or higher-RAM profile."
        budget_error = (
            f"Single-model Metal budget exceeded: fixed ({fixed_mib} MiB) + min MoE cache ({min_cache_mib} MiB) "
            f"= {est_metal_total} MiB > target {target_metal_mib} MiB (ctx={ctx_size}).{hint}"
        )
        notes.append(budget_error)
        ot_spec = "per_layer_token_embd=CPU" if model.engram_bytes > 0 else ""
        est_tps = estimate_decode_tps(
            hw, model, use_fit_on=False, use_cmoe=True,
            target_metal_mib=target_metal_mib, pinned_mib=0,
            moe_cache_mib=moe_cache_mib, kv_rs_mib=kv_rs_mib, use_mtp=use_mtp,
        )
        return ExecutionPlan(
            hw=hw,
            model=model,
            profile=profile,
            target_metal_mib=target_metal_mib,
            ctx_size=ctx_size,
            n_batch=min(batch, ctx_size),
            n_ubatch=min(ubatch, ctx_size),
            use_cmoe=True,
            use_fit_on=False,
            moe_cache_mib=moe_cache_mib,
            pinned_layers=[],
            pin_source="over-budget",
            use_mtp=use_mtp,
            cache_ram_mib=0,
            cache_ssd_mib=cache_ssd_mib,
            tier="heavy",
            est_kv_rs_mib=kv_rs_mib,
            est_compute_mib=compute_mib,
            est_metal_total_mib=est_metal_total,
            est_phys_gib=est_phys_gib,
            ot_spec=ot_spec,
            notes=notes,
            fits_budget=False,
            budget_error=budget_error,
            est_decode_tps=est_tps,
        )

    moe_budget_mib = raw_moe_budget_mib
    if pin_layers_arg is not None:
        if pin_layers_arg.strip().lower() in ("none", "0", ""):
            ranked_pins, pin_source = [], "user-disabled"
        else:
            ranked_pins = [int(x.strip()) for x in pin_layers_arg.split(",") if x.strip().isdigit()]
            ranked_pins = [il for il in ranked_pins if il in model.moe_layer_bytes]
            pin_source = "user-override"
    else:
        ranked_pins, pin_source = _load_calibrated_pins(model)
        if not ranked_pins:
            notes.append("No layer calibration yet — run './macflash calibrate' to profile optimal MoE layer pins.")

    pinned_layers: list[int] = []
    pinned_mib = 0
    if ranked_pins:
        if pin_source == "user-override":
            for il in ranked_pins:
                lmib = int(math.ceil(model.moe_layer_bytes[il] / MIB))
                if moe_budget_mib - (pinned_mib + lmib) >= 1024:
                    pinned_layers.append(il)
                    pinned_mib += lmib
        else:
            pin_cap_ratio = 0.55 if ram_gib >= 32.0 else 0.38
            if hw.vm_pressure_level >= 2:
                pin_cap_ratio *= 0.5
            pin_cap_mib = int(moe_budget_mib * pin_cap_ratio)
            for il in ranked_pins:
                lmib = int(math.ceil(model.moe_layer_bytes[il] / MIB))
                if pinned_mib + lmib <= pin_cap_mib and (moe_budget_mib - (pinned_mib + lmib)) >= 2048:
                    pinned_layers.append(il)
                    pinned_mib += lmib

    avail_cache_mib = max(0, moe_budget_mib - pinned_mib)
    moe_cache_mib = (avail_cache_mib // 64) * 64
    unpinned_moe_mib = max(0, total_moe_mib - pinned_mib)
    if unpinned_moe_mib > 0 and moe_cache_mib > unpinned_moe_mib:
        capped = ((unpinned_moe_mib + 63) // 64) * 64
        moe_cache_mib = min(moe_cache_mib, capped)

    # Hard clamp: never exceed target_metal_mib
    max_fit_cache = max(0, ((target_metal_mib - fixed_mib - pinned_mib) // 64) * 64)
    if moe_cache_mib > max_fit_cache:
        moe_cache_mib = max_fit_cache

    static_moe_cache_mib = moe_cache_mib
    host_tightened = False
    basic_moe_floor = _compute_basic_moe_floor_mib(
        static_moe_cache_mib,
        unpinned_moe_mib,
        min_cache_mib,
        n_experts=model.n_experts,
        n_expert_used=model.n_expert_used,
    )

    # Host-aware dynamic tightening: if desktop apps leave less usable physical RAM than static plan needs,
    # shed cache_ram / tighten MoE cache while strictly respecting the 20+ tok/s Basic Floor (basic_moe_floor).
    os_res = hw.os_reserve_gib if hw.os_reserve_gib > 0 else 4.0
    usable_phys_mib = hw.usable_ram_gib * 1024.0
    raw_est_phys_mib = moe_cache_mib + kv_rs_mib + mmproj_mib + compute_mib * 0.7 + (900 if use_mtp else 200)
    if usable_phys_mib < raw_est_phys_mib:
        if cache_ram_mib > 0:
            cache_ram_mib = 0
            notes.append(
                f"Host usable RAM tight ({hw.available_ram_gib:.1f} GiB avail - {os_res:.1f} GiB OS floor): "
                "set RAM prompt cache to 0 MiB (SSD-only)."
            )
        non_cache_phys = kv_rs_mib + mmproj_mib + compute_mib * 0.7 + (900 if use_mtp else 200)
        dyn_moe_cap = max(basic_moe_floor, int(max(0.0, usable_phys_mib - non_cache_phys) // 64) * 64)
        if dyn_moe_cap < moe_cache_mib:
            notes.append(
                f"Host-aware dynamic MoE budget: tightened {moe_cache_mib} -> {dyn_moe_cap} MiB "
                f"(20+ tok/s basic floor {basic_moe_floor} MiB, OS reserve {os_res:.1f} GiB)."
            )
            moe_cache_mib = dyn_moe_cap
            host_tightened = True

    ot_parts: list[str] = []
    if model.engram_bytes > 0:
        ot_parts.append("per_layer_token_embd=CPU")
    if pinned_layers:
        joined = "|".join(str(x) for x in pinned_layers)
        # Fix: support both split (gate|up|down) and fused (gate_up) MoE expert tensors
        ot_parts.append(rf"blk\.({joined})\.ffn_(gate|up|down|gate_up)_exps\.weight=MTL0")
    ot_spec = ",".join(ot_parts)

    est_metal_total = fixed_mib + pinned_mib + moe_cache_mib
    moe_cov_ratio = (pinned_mib + static_moe_cache_mib) / max(1.0, float(total_moe_mib))
    low_moe_cov = (total_moe_mib >= 20480) and (moe_cov_ratio < min_viable_moe_ratio)
    fits_budget = (est_metal_total <= target_metal_mib) and (moe_cache_mib >= min_cache_mib) and (not low_moe_cov)
    if low_moe_cov:
        budget_error = (
            f"MoE cache coverage too low ({moe_cov_ratio * 100:.1f}% < {min_viable_moe_ratio * 100:.1f}% "
            f"minimum for viable decode): only {pinned_mib + static_moe_cache_mib} MiB of {total_moe_mib} MiB "
            "MoE weights fit in Metal budget. Use a smaller quant (e.g., IQ2/IQ3) or more RAM."
        )
        notes.append(budget_error)
    elif not fits_budget:
        budget_error = f"Single-model Metal budget exceeded: {est_metal_total} MiB > target {target_metal_mib} MiB"
    else:
        budget_error = ""
    est_phys_gib = (moe_cache_mib + kv_rs_mib + mmproj_mib + compute_mib * 0.7 + (900 if use_mtp else 200)) / 1024.0
    min_moe_floor = basic_moe_floor
    est_tps = estimate_decode_tps(
        hw, model, use_fit_on=False, use_cmoe=True,
        target_metal_mib=target_metal_mib, pinned_mib=pinned_mib,
        moe_cache_mib=moe_cache_mib, kv_rs_mib=kv_rs_mib, use_mtp=use_mtp,
    )

    return ExecutionPlan(
        hw=hw,
        model=model,
        profile=profile,
        target_metal_mib=target_metal_mib,
        ctx_size=ctx_size,
        n_batch=min(batch, ctx_size),
        n_ubatch=min(ubatch, ctx_size),
        use_cmoe=True,
        use_fit_on=False,
        moe_cache_mib=moe_cache_mib,
        pinned_layers=pinned_layers,
        pin_source=pin_source,
        use_mtp=use_mtp,
        cache_ram_mib=cache_ram_mib,
        cache_ssd_mib=cache_ssd_mib,
        tier="heavy",
        est_kv_rs_mib=kv_rs_mib,
        est_compute_mib=compute_mib,
        est_metal_total_mib=est_metal_total,
        est_phys_gib=est_phys_gib,
        ot_spec=ot_spec,
        notes=notes,
        fits_budget=fits_budget,
        budget_error=budget_error,
        min_moe_cache_mib=min_moe_floor,
        ideal_moe_cache_mib=static_moe_cache_mib,
        ideal_cache_ram_mib=ideal_cache_ram_mib,
        host_tightened=host_tightened,
        est_decode_tps=est_tps,
    )


def check_plan_budget(
    plan: ExecutionPlan,
    *,
    budget_ratio: float = 0.68,
    model_id: str | None = None,
    hardware: HardwareInfo | None = None,
    reclaimable_gib: float = 0.0,
) -> tuple[bool, str, dict[str, Any]]:
    """Single-source-of-truth single-model memory budget guard for all CLI commands."""
    hw = hardware if hardware is not None else plan.hw
    budget = hw.ram_gib * budget_ratio
    metal_ceiling = hw.metal_rec_mib * 0.92
    over_metal_target = plan.est_metal_total_mib > plan.target_metal_mib
    over_metal_hw = plan.est_metal_total_mib > metal_ceiling
    over_phys = plan.est_phys_gib > budget
    reclaim = max(0.0, reclaimable_gib)
    max_usable = max(0.0, hw.ram_gib - hw.os_reserve_gib)
    effective_usable = min(max_usable, hw.usable_ram_gib + reclaim) if reclaim > 0.0 else hw.usable_ram_gib
    over_host = plan.est_phys_gib > effective_usable
    structural_ok = plan.structural_fits_budget and not (over_metal_target or over_metal_hw or over_phys)
    label = model_id or plan.model.primary_path.name
    details = {
        "reason": "single_model_over_budget",
        "model_id": label,
        "est_metal_total_mib": plan.est_metal_total_mib,
        "target_metal_mib": plan.target_metal_mib,
        "metal_ceiling_mib": round(metal_ceiling, 1),
        "requested_gib": round(plan.est_phys_gib, 2),
        "budget_gib": round(budget, 2),
        "available_ram_gib": round(hw.available_ram_gib, 2),
        "os_reserve_gib": round(hw.os_reserve_gib, 2),
        "usable_ram_gib": round(hw.usable_ram_gib, 2),
        "reclaimable_gib": round(reclaim, 2),
        "effective_usable_gib": round(effective_usable, 2),
        "ctx_size": plan.ctx_size,
    }
    if not structural_ok:
        msg = plan.budget_error or (
            f"Single model '{label}' exceeds memory budget: "
            f"est_metal={plan.est_metal_total_mib} MiB (target={plan.target_metal_mib} MiB, "
            f"hw_ceiling={metal_ceiling:.0f} MiB), est_phys={plan.est_phys_gib:.2f} GiB "
            f"(budget={budget:.2f} GiB)"
        )
        return False, msg, details
    if over_host:
        return False, _host_budget_error(hw, plan.est_phys_gib), details
    if reclaim == 0.0 and not plan.fits_budget:
        msg = plan.budget_error or _host_budget_error(hw, plan.est_phys_gib)
        return False, msg, details
    return True, "", details


def bin_path(llama_dir: Path, name: str) -> Path:
    return llama_dir / "build" / "bin" / name


def build_llama_args(
    plan: ExecutionPlan,
    mode: str,
    llama_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    alias: str | None = None,
    slot_dir: Path | None = None,
    prompt_cache_dir: Path | None = None,
    prompt: str | None = None,
    n_predict: int | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    bin_name = {
        "serve": "llama-server",
        "run": "llama-cli",
        "bench": "llama-completion",
        "calibrate": "llama-completion",
    }[mode]
    cmd = [
        str(bin_path(llama_dir, bin_name)),
        "-m", str(plan.model.primary_path),
    ]
    if plan.use_fit_on:
        cmd += ["-fit", "on", "-ngl", "99"]
    else:
        cmd += ["-fit", "off", "-ngl", "99"]

    cmd += ["-lm", "mmap", "-lzm", "on"]

    if plan.model.mmproj_path is not None and mode in ("serve", "run"):
        cmd += ["--mmproj", str(plan.model.mmproj_path)]
    if plan.ot_spec:
        cmd += ["-ot", plan.ot_spec]
    if plan.use_cmoe:
        if plan.ideal_moe_cache_mib > plan.moe_cache_mib and plan.moe_cache_mib > 0:
            cmd += [
                "-cmoe",
                "--moe-cache-mib", str(plan.ideal_moe_cache_mib),
                "--moe-cache-initial-mib", str(plan.moe_cache_mib),
            ]
        else:
            cmd += ["-cmoe", "--moe-cache-mib", str(plan.moe_cache_mib)]

    if plan.model.role == "embedding":
        cmd += ["--embedding"]
    elif plan.model.role == "rerank":
        cmd += ["--reranking"]

    cmd += [
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-c", str(plan.ctx_size),
        "-b", str(plan.n_batch),
        "-ub", str(plan.n_ubatch),
    ]
    if plan.use_mtp and mode in ("serve", "run"):
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]

    if mode == "serve":
        sdir = Path(slot_dir or DEFAULT_SLOT_DIR)
        sdir.mkdir(parents=True, exist_ok=True)
        model_alias = alias or ("qwen4-35b-a3b" if plan.model.arch == "qwen4exp" else plan.model.primary_path.stem.lower())
        cmd += [
            "-np", "1",
            "--jinja",
            "--reasoning-format", "deepseek",
            "--cache-reuse", "256",
            "--slot-save-path", str(sdir),
            "-cram", str(plan.cache_ram_mib),
            "--metrics",
            "--host", host,
            "--port", str(port),
            "--alias", model_alias,
        ]
        if plan.cache_ssd_mib > 0 and plan.model.role not in ("embedding", "rerank"):
            from .cache_manager import prompt_cache_dir_for_plan
            pc_dir = Path(prompt_cache_dir) if prompt_cache_dir is not None else prompt_cache_dir_for_plan(plan, PROMPT_CACHE_DIR)
            pc_dir.mkdir(parents=True, exist_ok=True)
            cmd += ["--cache-ssd-dir", str(pc_dir), "--cache-ssd-mib", str(plan.cache_ssd_mib)]
    elif mode == "run":
        if prompt:
            cmd += ["-st", "-p", prompt]
        if n_predict:
            cmd += ["-n", str(n_predict)]

    if extra:
        ex = list(extra)
        if ex and ex[0] == "--":
            ex = ex[1:]
        cmd += ex
    return cmd


def plan_to_dict(plan: ExecutionPlan, cmd: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "hardware": {
            "chip": plan.hw.chip,
            "ram_gib": round(plan.hw.ram_gib, 2),
            "available_ram_gib": round(plan.hw.available_ram_gib, 2),
            "os_reserve_gib": round(plan.hw.os_reserve_gib, 2),
            "metal_rec_mib": round(plan.hw.metal_rec_mib, 1),
            "vm_pressure_level": plan.hw.vm_pressure_level,
        },
        "model": {
            "path": str(plan.model.primary_path),
            "shards": len(plan.model.shards),
            "arch": plan.model.arch,
            "role": plan.model.role,
            "is_mla": plan.model.is_mla,
            "mmproj": str(plan.model.mmproj_path) if plan.model.mmproj_path else None,
            "n_layers": plan.model.n_layers,
            "n_experts": plan.model.n_experts,
            "n_expert_used": plan.model.n_expert_used,
            "has_mtp": plan.model.has_mtp,
            "has_fused_gate_up": plan.model.has_fused_gate_up,
            "engram_gib": round(plan.model.engram_bytes / GIB, 2),
            "non_moe_gpu_gib": round(plan.model.non_moe_gpu_bytes / GIB, 2),
            "total_moe_gib": round(plan.model.total_moe_bytes / GIB, 2),
            "fingerprint": plan.model.fingerprint,
        },
        "plan": {
            "profile": plan.profile,
            "tier": plan.tier,
            "ctx_size": plan.ctx_size,
            "n_batch": plan.n_batch,
            "n_ubatch": plan.n_ubatch,
            "use_cmoe": plan.use_cmoe,
            "use_fit_on": plan.use_fit_on,
            "moe_cache_mib": plan.moe_cache_mib,
            "ideal_moe_cache_mib": plan.ideal_moe_cache_mib,
            "min_moe_cache_mib": plan.min_moe_cache_mib,
            "pinned_layers": plan.pinned_layers,
            "pin_source": plan.pin_source,
            "use_mtp": plan.use_mtp,
            "cache_ram_mib": plan.cache_ram_mib,
            "ideal_cache_ram_mib": plan.ideal_cache_ram_mib,
            "cache_ssd_mib": plan.cache_ssd_mib,
            "est_metal_total_mib": plan.est_metal_total_mib,
            "est_phys_gib": round(plan.est_phys_gib, 2),
            "est_decode_tps": round(plan.est_decode_tps, 1),
            "fits_budget": plan.fits_budget,
            "budget_error": plan.budget_error,
            "ot_spec": plan.ot_spec,
            "notes": plan.notes,
        },
    }
    if cmd is not None:
        out["serve_cmd"] = cmd
    return out
