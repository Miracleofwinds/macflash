"""Cache Manager: version/MTP-safe SSD prompt cache namespacing for Patch 13."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .planner import ExecutionPlan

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
