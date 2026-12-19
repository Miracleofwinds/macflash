"""Multi-source GGUF model discovery and persistent configuration (~/.macflash/config.json)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .gguf import GGUFModelInfo, discover_shards, inspect_gguf, is_auxiliary_gguf

CONFIG_DIR = Path.home() / ".macflash"
DEFAULT_MODELS_DIR = CONFIG_DIR / "models"
CONFIG_PATH = CONFIG_DIR / "config.json"

EXTERNAL_MODEL_DIRS = [
    Path.home() / ".lmstudio" / "models",
    Path.home() / ".cache" / "lm-studio" / "models",
    Path.home() / ".cache" / "huggingface" / "hub",
]

# Curated short aliases for `macflash pull <alias>`
MODEL_ALIASES: dict[str, str] = {
    "qwen4-35b": "unsloth/Qwen4-35B-A3B-GGUF",
    "qwen3-30b": "unsloth/Qwen3-30B-A3B-GGUF",
    "qwen3-235b": "unsloth/Qwen3-235B-A22B-GGUF",
    "qwen3.5-35b": "unsloth/Qwen3.5-35B-A3B-GGUF",
    "gpt-oss-20b": "unsloth/gpt-oss-20b-GGUF",
    "gpt-oss-120b": "unsloth/gpt-oss-120b-GGUF",
    "glm-4.5-air": "unsloth/GLM-4.5-Air-GGUF",
    "bge-m3": "gpustack/bge-m3-GGUF",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8000,
    "profile": "balanced",
    "model_dirs": [str(DEFAULT_MODELS_DIR)],
    "auto_discover_external": True,
    "heavy_idle_ttl_s": 900,
    "light_idle_ttl_s": 1800,
    "cache_ssd_mib": 16384,
    "models": {},  # id -> {"alias": ..., "pin": bool, "ttl_s": int, "ctx": "auto"|int, "mtp": "auto"|"on"|"off"}
}


@dataclass
class ModelRecord:
    id: str
    info: GGUFModelInfo
    source: str
    aliases: list[str] = field(default_factory=list)
    pinned: bool = False
    ttl_s: int | None = None
    ctx_override: str = "auto"
    mtp_override: str = "auto"
    managed: bool = False


class AmbiguousModelError(ValueError):
    """Raised when a model query matches multiple discovered models."""

    def __init__(self, query: str, matches: list[ModelRecord]) -> None:
        self.query = query
        self.matches = list(matches)
        lines = [f"Ambiguous model '{query}' matches {len(self.matches)} models:"]
        for m in self.matches:
            lines.append(f"  - {m.id} (name={m.info.name}, file={m.info.primary_path})")
        lines.append("Specify an exact model ID from `macflash ls`.")
        super().__init__("\n".join(lines))


def is_path_managed(path: Path, managed_root: Path = DEFAULT_MODELS_DIR) -> bool:
    """Return True iff `path` resolves strictly inside MacFlash's managed models directory."""
    try:
        rp = path.resolve()
        rr = managed_root.resolve()
        return rp != rr and rp.is_relative_to(rr)
    except OSError:
        return False


def count_mmproj_references(
    records: dict[str, ModelRecord],
    mmproj_path: Path,
    exclude_id: str | None = None,
) -> int:
    """Count how many other discovered models reference the exact same resolved mmproj file."""
    try:
        target = mmproj_path.resolve()
    except OSError:
        return 0
    cnt = 0
    for mid, rec in records.items():
        if exclude_id is not None and mid == exclude_id:
            continue
        if rec.info.mmproj_path is None:
            continue
        try:
            if rec.info.mmproj_path.resolve() == target:
                cnt += 1
        except OSError:
            continue
    return cnt


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if config_path.exists():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if k == "models" and isinstance(v, dict):
                        cfg["models"] = v
                    else:
                        cfg[k] = v
        except Exception:
            pass
    return cfg


def save_config(cfg: dict[str, Any], config_path: Path = CONFIG_PATH) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(config_path)


def _slugify(name: str) -> str:
    s = re.sub(r"-(\d{5})-of-(\d{5})$", "", name)
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-").lower()
    return s or "model"


def _is_primary_gguf(path: Path) -> bool:
    low = path.name.lower()
    if not low.endswith(".gguf"):
        return False
    if ".part" in low or is_auxiliary_gguf(path):
        return False
    m = re.match(r"^.*-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if m and int(m.group(1)) != 1:
        return False
    return True


def _iter_gguf_files(root: Path, max_depth: int = 6) -> list[Path]:
    if not root.exists():
        return []
    found: list[Path] = []
    root_depth = len(root.parts)
    try:
        for dirpath, dirnames, filenames in os_walk_safe(root, max_depth, root_depth):
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if _is_primary_gguf(p.relative_to(root)):
                    found.append(p)
    except OSError:
        pass
    return found


def os_walk_safe(root: Path, max_depth: int, root_depth: int):
    import os
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_depth = len(Path(dirpath).parts) - root_depth
        if cur_depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in sorted(dirnames) if not d.startswith(".") or d in ("snapshots",)]
        yield dirpath, dirnames, filenames


def discover_models(
    cfg: dict[str, Any] | None = None,
    extra_dirs: list[Path] | None = None,
    include_external: bool | None = None,
    managed_root: Path = DEFAULT_MODELS_DIR,
) -> dict[str, ModelRecord]:
    """Scan configured + optional external directories for GGUF models, deduplicated by resolved path."""
    cfg = cfg if cfg is not None else load_config()
    use_ext = cfg.get("auto_discover_external", True) if include_external is None else include_external

    roots: list[tuple[str, Path]] = []
    for d in cfg.get("model_dirs", [str(DEFAULT_MODELS_DIR)]):
        dp = Path(d).expanduser()
        try:
            is_def = dp.resolve() == managed_root.resolve()
        except OSError:
            is_def = False
        roots.append(("managed" if is_def else "local-custom", dp))
    if extra_dirs:
        for d in extra_dirs:
            roots.append(("custom", Path(d).expanduser()))
    if use_ext:
        for d in EXTERNAL_MODEL_DIRS:
            tag = "lmstudio" if "lmstudio" in str(d) or "lm-studio" in str(d) else "hf-cache"
            roots.append((tag, d))

    seen_real: set[Path] = set()
    discovered: list[tuple[str, GGUFModelInfo, str]] = []
    base_counts: dict[str, int] = {}

    for source, root in roots:
        for path in _iter_gguf_files(root):
            try:
                shards = discover_shards(path)
                real = shards[0].resolve()
            except OSError:
                continue
            if real in seen_real:
                continue
            try:
                info = inspect_gguf(shards[0])
            except Exception:
                continue
            seen_real.add(real)
            base_id = _slugify(info.primary_path.stem)
            discovered.append((source, info, base_id))
            base_counts[base_id] = base_counts.get(base_id, 0) + 1

    records: dict[str, ModelRecord] = {}
    overrides: dict[str, Any] = cfg.get("models", {}) or {}

    for source, info, base_id in discovered:
        if base_counts[base_id] == 1:
            mid = base_id
        else:
            # All colliding stems receive unique disambiguated IDs so no model silently claims bare base_id.
            mid = f"{base_id}-{info.fingerprint[:6]}"
            if mid in records:
                for nlen in (8, 10, 12, len(info.fingerprint)):
                    cand = f"{base_id}-{info.fingerprint[:nlen]}"
                    if cand not in records:
                        mid = cand
                        break
                else:
                    idx = 2
                    while f"{mid}-{idx}" in records:
                        idx += 1
                    mid = f"{mid}-{idx}"

        ov = overrides.get(mid) or (overrides.get(base_id) if base_counts[base_id] == 1 else None) or {}
        aliases = []
        if isinstance(ov.get("alias"), str) and ov["alias"]:
            aliases.append(ov["alias"])
        if base_id != mid and base_id not in aliases:
            aliases.append(base_id)

        default_pin = info.role in ("embedding", "rerank")
        pinned = bool(ov["pin"]) if "pin" in ov else default_pin
        ttl_s = int(ov["ttl_s"]) if "ttl_s" in ov and ov["ttl_s"] is not None else None
        ctx_ov = str(ov.get("ctx", "auto"))
        mtp_ov = str(ov.get("mtp", "auto"))
        managed = bool(info.shards) and all(is_path_managed(sp, managed_root) for sp in info.shards)

        records[mid] = ModelRecord(
            id=mid,
            info=info,
            source="managed" if managed else source,
            aliases=aliases,
            pinned=pinned,
            ttl_s=ttl_s,
            ctx_override=ctx_ov,
            mtp_override=mtp_ov,
            managed=managed,
        )

    return records


def resolve_model_record(
    records: dict[str, ModelRecord],
    query: str,
    *,
    allow_substring: bool = True,
    raise_on_ambiguous: bool = False,
) -> ModelRecord | None:
    if not query or not query.strip():
        return None
    q = query.strip()
    # Tier 1: Exact primary key (unique ModelRecord.id shown in `macflash ls`)
    if q in records:
        return records[q]
    ql = q.lower()

    # Tier 2: Collect ALL exact non-key matches (case-insensitive id, aliases, filename, GGUF general.name, full path)
    exact_matches: list[ModelRecord] = []
    for rec in records.values():
        if (
            rec.id.lower() == ql
            or any(a.lower() == ql for a in rec.aliases)
            or rec.info.primary_path.name.lower() == ql
            or rec.info.name.lower() == ql
            or str(rec.info.primary_path).lower() == ql
        ):
            exact_matches.append(rec)
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        if raise_on_ambiguous:
            raise AmbiguousModelError(q, exact_matches)
        return None

    # Tier 3: Substring fallback if unique (disabled for destructive commands like `macflash rm`)
    if allow_substring:
        sub_matches = [
            r
            for r in records.values()
            if ql in r.id.lower()
            or ql in r.info.primary_path.name.lower()
            or ql in r.info.name.lower()
        ]
        if len(sub_matches) == 1:
            return sub_matches[0]
        if len(sub_matches) > 1 and raise_on_ambiguous:
            raise AmbiguousModelError(q, sub_matches)
    return None


def update_model_override(model_id: str, updates: dict[str, Any], config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = load_config(config_path)
    models = cfg.setdefault("models", {})
    cur = models.setdefault(model_id, {})
    cur.update(updates)
    save_config(cfg, config_path)
    return cur
