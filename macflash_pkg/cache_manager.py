"""Cache Manager: version/MTP-safe SSD prompt cache namespacing & bias-free online MoE pin harvesting."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .planner import ExecutionPlan
    from .registry import ModelRecord

CACHE_SCHEMA_VERSION = "mfpc-v2"


def prompt_cache_namespace(plan: ExecutionPlan, *, kv_type_k: str = "q4_0", kv_type_v: str = "q4_0") -> str:
    """Compute a strict compatibility namespace for a plan's SSD prompt cache directory.

    Changes automatically whenever model file content/version, mmproj, context length,
    MTP speculative mode, KV quantization type, or role changes.
    """
    m = plan.model
    raw = "|".join([
        CACHE_SCHEMA_VERSION,
        m.effective_content_fingerprint,
        m.mmproj_fingerprint or "no-mmproj",
        m.role,
        f"ctx={plan.ctx_size}",
        f"mtp={1 if plan.use_mtp else 0}",
        f"ctk={kv_type_k}",
        f"ctv={kv_type_v}",
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def prompt_cache_dir_for_plan(plan: ExecutionPlan, base_dir: Path) -> Path:
    """Return an isolated SSD prompt cache subdirectory keyed by full runtime compatibility."""
    return base_dir / prompt_cache_namespace(plan)


def harvest_online_pins(
    record: ModelRecord,
    scalars: dict[str, float],
    layer_hits: dict[int, int],
    layer_misses: dict[int, int],
    *,
    plan: ExecutionPlan | None = None,
    pins_dir: Path | None = None,
    min_tokens: float = 512.0,
    min_layer_lookups: int = 64,
) -> Path | None:
    """Persist online-learned MoE layer pin ordering ONLY from unbiased, full-layer observations.

    Sampling-bias guards:
      1. Never harvest from a run that already has pinned layers (pinned layers bypass moe_cache
         and report 0 misses, which would cause disjoint-layer oscillation).
      2. Require >= 90% of all MoE layers in the model to have >= `min_layer_lookups` samples.
      3. Require >= `min_tokens` predicted decode tokens before persisting.
    """
    from .planner import PINS_DIR

    if not record.info.is_moe or not layer_misses:
        return None
    if plan is not None:
        if len(plan.pinned_layers) > 0 or plan.pin_source != "none":
            return None

    target_pins_dir = pins_dir if pins_dir is not None else PINS_DIR
    pin_file = target_pins_dir / f"{record.info.fingerprint}.json"
    if pin_file.exists():
        return None

    predicted = scalars.get("llamacpp:tokens_predicted_total", 0.0)
    if predicted < min_tokens:
        return None

    total_moe_layers = len(record.info.moe_layer_bytes)
    if total_moe_layers == 0:
        return None

    rows: list[tuple[int, int, float]] = []
    observed_layers = 0
    for il in sorted(record.info.moe_layer_bytes.keys()):
        hs = int(layer_hits.get(il, 0))
        ms = int(layer_misses.get(il, 0))
        tot = hs + ms
        if tot >= min_layer_lookups:
            observed_layers += 1
            rows.append((il, ms, ms / tot))

    min_required_layers = max(1, int(math.ceil(total_moe_layers * 0.90)))
    if observed_layers < min_required_layers or not rows:
        return None

    rows.sort(key=lambda r: (-r[2], -r[1], r[0]))
    ranked = [r[0] for r in rows]

    target_pins_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": record.info.primary_path.name,
        "arch": record.info.arch,
        "fingerprint": record.info.fingerprint,
        "source": "online-auto-learn",
        "tokens_observed": int(predicted),
        "layers_observed": observed_layers,
        "total_moe_layers": total_moe_layers,
        "ranked_layers": ranked,
        "layer_misses": [{"layer": il, "misses": ms, "miss_rate": round(mr, 4)} for il, ms, mr in rows],
    }
    tmp = pin_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(pin_file)
    return pin_file
