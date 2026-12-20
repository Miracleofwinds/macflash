"""Hugging Face GGUF auto-quant selector & resumable downloader (pure Python stdlib)."""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gguf import is_auxiliary_gguf
from .hardware import GIB, HardwareInfo
from .planner import compute_target_metal_mib

CONFIG_DIR = Path.home() / ".macflash"
DEFAULT_MODELS_DIR = CONFIG_DIR / "models"
DEFAULT_QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"

# Default curated aliases focused on Qwen4-35B-A3B
MODEL_ALIASES: dict[str, str] = {
    "qwen4-35b": DEFAULT_QWEN4_REPO,
    "qwen4": DEFAULT_QWEN4_REPO,
}

# Experience-First / Efficiency-First quantization tiers for Apple Silicon:
# (pattern, tier, within_tier_rank) — lower tier wins across tiers, higher rank wins inside a tier.
# Once a quant reaches the ~4-bit lossless quality knee (Tier 1/2), MacFlash ALWAYS prefers the most
# compact, highest-bandwidth, lowest-RAM variant (e.g. UD-IQ4_XS > Q4_K_M > UD-Q4_K_XL) instead of
# bloating into Q5/Q6/Q8/BF16. Users can always override explicitly with `repo:QUANT`.
QUANT_EFFICIENCY_TIERS: list[tuple[str, int, int]] = [
    # Tier 1: Sweet-spot compact 4-bit (~4.1–4.5 bpw, best speed + ~99% FP16 quality)
    ("UD-IQ4_XS", 1, 100),
    ("MXFP4", 1, 95),
    ("NVFP4", 1, 94),
    ("IQ4_XS", 1, 90),
    ("UD-IQ4_NL", 1, 86),
    ("IQ4_NL", 1, 84),
    ("UD-Q4_K_S", 1, 80),
    ("Q4_K_S", 1, 78),
    ("Q4_0", 1, 75),
    ("Q4_1", 1, 72),
    # Tier 2: Standard 4-bit (prefer leaner Q4_K_M over heavier Q4_K_XL)
    ("UD-Q4_K_M", 2, 100),
    ("Q4_K_M", 2, 95),
    ("UD-Q4_K_XL", 2, 85),
    ("Q4_K_XL", 2, 80),
    # Tier 3: Compact 3-bit (used when 4-bit exceeds comfortable budget; prefer highest quality-per-byte)
    ("UD-IQ3_XS", 3, 100),
    ("UD-Q3_K_XL", 3, 95),
    ("IQ3_M", 3, 90),
    ("Q3_K_M", 3, 86),
    ("Q3_K_L", 3, 84),
    ("IQ3_S", 3, 82),
    ("IQ3_XS", 3, 80),
    ("UD-IQ3_XXS", 3, 76),
    ("Q3_K_S", 3, 72),
    ("IQ3_XXS", 3, 70),
    # Tier 4: High-precision 5/6/8/16-bit fallback (only when repo lacks 4/3-bit or for tiny embed/rerank)
    ("Q5_0", 4, 100),
    ("Q5_K_S", 4, 96),
    ("UD-Q5_K_M", 4, 92),
    ("Q5_K_M", 4, 90),
    ("UD-Q5_K_XL", 4, 86),
    ("Q5_K_XL", 4, 84),
    ("Q6_K", 4, 78),
    ("UD-Q6_K_XL", 4, 74),
    ("Q6_K_XL", 4, 72),
    ("Q8_0", 4, 65),
    ("F16", 4, 50),
    ("BF16", 4, 48),
    # Tier 5: Ultra-compact 2/1-bit last resort (prefer highest quality within 2/1-bit)
    ("UD-IQ2_M", 5, 100),
    ("IQ2_M", 5, 95),
    ("UD-IQ2_S", 5, 90),
    ("IQ2_S", 5, 88),
    ("UD-IQ2_XS", 5, 84),
    ("IQ2_XS", 5, 82),
    ("UD-IQ2_XXS", 5, 80),
    ("Q2_K_L", 5, 76),
    ("UD-Q2_K_XL", 5, 74),
    ("Q2_K", 5, 70),
    ("IQ2_XXS", 5, 66),
    ("UD-IQ1_M", 5, 55),
    ("IQ1_M", 5, 50),
    ("UD-IQ1_S", 5, 45),
    ("IQ1_S", 5, 40),
]

_QUANT_EXACT_MAP: dict[str, tuple[int, int]] = {
    pat: (tier, rank) for pat, tier, rank in QUANT_EFFICIENCY_TIERS
}
_QUANT_SUBSTR_SORTED: list[tuple[str, int, int]] = sorted(
    QUANT_EFFICIENCY_TIERS, key=lambda x: -len(x[0])
)


@dataclass
class QuantVariant:
    quant: str
    files: list[tuple[str, int]]  # (repo_rel_path, size_bytes)
    total_bytes: int
    score: int


def _quant_tier_and_rank(name: str) -> tuple[int, int]:
    up = name.strip().upper()
    exact = _QUANT_EXACT_MAP.get(up)
    if exact is not None:
        return exact
    for pat, tier, rank in _QUANT_SUBSTR_SORTED:
        if pat in up:
            return tier, rank
    return 6, 10


def _quant_score(name: str) -> int:
    tier, rank = _quant_tier_and_rank(name)
    return (7 - tier) * 100 + rank


_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _is_mmproj_path(rel_path: str) -> bool:
    return "mmproj" in rel_path.lower()


def _extract_quant_label(rel_path: str) -> str:
    fname = Path(rel_path).name
    stem = re.sub(r"\.gguf$", "", fname, flags=re.IGNORECASE)
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
    # Match trailing quant token like UD-IQ4_XS, Q4_K_M, Q8_0, BF16, etc.
    m = re.search(
        r"(UD-(?:IQ|Q)[0-9]_[A-Za-z0-9_]+|(?:IQ|Q)[0-9]_[A-Za-z0-9_]+|BF16|F16|MXFP4|NVFP4)",
        stem,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()
    return stem.split("-")[-1].upper()


def _is_moe_repo_hint(repo: str) -> bool:
    low = repo.lower()
    return any(k in low for k in ("-a3b", "-a2b", "-a1b", "-a4b", "-a6b", "-a10b", "-a12b", "-a14b", "-a17b", "-a22b", "-a23b", "-a32b", "-a37b", "moe", "gpt-oss", "deepseek", "mixtral", "glm-4.5", "glm-5", "minimax-m"))


def _is_embed_or_rerank_repo(repo: str) -> bool:
    low = repo.lower()
    return any(k in low for k in ("embed", "rerank", "bge-", "e5-", "gte-"))


def _pick_from_tiers(pool: list[QuantVariant], tier_order: tuple[int, ...]) -> QuantVariant | None:
    for tier in tier_order:
        matches = [v for v in pool if _quant_tier_and_rank(v.quant)[0] == tier]
        if matches:
            return max(matches, key=lambda v: (_quant_tier_and_rank(v.quant)[1], -v.total_bytes))
    return None


def _bucket_key(rel_path: str, qlabel: str) -> tuple[str, str, str, str]:
    p = Path(rel_path)
    m = _SHARD_RE.match(p.name)
    base, total = (m.group(1), m.group(3)) if m else (p.stem, "")
    return str(p.parent), base, total, qlabel


def _shards_complete(flist: list[tuple[str, int]]) -> bool:
    totals: set[int] = set()
    indices: set[int] = set()
    for rpath, _ in flist:
        m = _SHARD_RE.match(Path(rpath).name)
        if m:
            indices.add(int(m.group(2)))
            totals.add(int(m.group(3)))
    if not totals:
        return True
    if len(totals) != 1:
        return False
    expected = next(iter(totals))
    return expected > 0 and len(flist) == len(indices) == expected and indices == set(range(1, expected + 1))


def group_repo_ggufs(tree_entries: list[dict[str, Any]]) -> tuple[list[QuantVariant], list[tuple[str, int]]]:
    """Group HF tree API entries into merged main-model QuantVariant objects and optional mmproj files.

    Auxiliary GGUF files (MTP/dflash/draft/eagle/immatrix/lora) are excluded from main model variants.
    """
    buckets: dict[tuple[str, str, str, str], list[tuple[str, int]]] = {}
    mmprojs: list[tuple[str, int]] = []
    for ent in tree_entries:
        if ent.get("type") != "file":
            continue
        rpath = str(ent.get("path", ""))
        if not rpath.lower().endswith(".gguf"):
            continue
        size = int(ent.get("size", 0) or 0)
        if _is_mmproj_path(rpath):
            mmprojs.append((rpath, size))
            continue
        if is_auxiliary_gguf(rpath):
            continue
        qlabel = _extract_quant_label(rpath)
        buckets.setdefault(_bucket_key(rpath, qlabel), []).append((rpath, size))

    variants: list[QuantVariant] = []
    for (_, _, _, ql), flist in buckets.items():
        flist.sort(key=lambda x: x[0])
        if not _shards_complete(flist):
            continue
        total = sum(s for _, s in flist)
        if total <= 0:
            continue
        variants.append(QuantVariant(quant=ql, files=flist, total_bytes=total, score=_quant_score(ql)))
    variants.sort(key=lambda v: (-v.score, -v.total_bytes))
    mmprojs.sort(key=lambda x: (0 if "f16" in x[0].lower() or "bf16" in x[0].lower() else 1, x[1]))
    return variants, mmprojs


def select_best_quant(
    variants: list[QuantVariant],
    hw: HardwareInfo,
    repo: str,
    requested_quant: str | None = None,
) -> QuantVariant | None:
    if not variants:
        return None
    if requested_quant:
        rq = requested_quant.strip().upper()
        for v in variants:
            if v.quant.upper() == rq:
                return v
        for v in variants:
            if rq in v.quant.upper():
                return v
        return None

    # Outlier guard: exclude tiny unrecognized auxiliary GGUFs (< 8% of largest main quant in multi-variant repos)
    candidates = variants
    if len(variants) >= 2:
        max_bytes = max(v.total_bytes for v in variants)
        if max_bytes >= 8 * GIB:
            filtered = [v for v in variants if v.total_bytes >= max_bytes * 0.08]
            if filtered:
                candidates = filtered

    ram_gib = hw.ram_gib
    balanced_target_gib = compute_target_metal_mib(hw, "balanced") / 1024.0
    is_moe = _is_moe_repo_hint(repo)
    is_embed = _is_embed_or_rerank_repo(repo)

    # Embedding / rerank tiny models: preserve retrieval fidelity (Q8_0 > F16 > BF16) when <= 2 GiB
    if is_embed and not is_moe:
        embed_cap_gib = min(2.0, balanced_target_gib * 0.50)
        embed_hi = [
            v for v in candidates
            if (v.total_bytes / GIB) <= embed_cap_gib
            and v.quant.upper() in ("Q8_0", "F16", "BF16")
        ]
        if embed_hi:
            embed_pref = {"Q8_0": 3, "F16": 2, "BF16": 1}
            return max(embed_hi, key=lambda v: (embed_pref.get(v.quant.upper(), 0), -v.total_bytes))

    if not is_moe:
        # Dense: weights must fit inside ~82% of balanced Metal working-set budget for 100% GPU residency
        # + long KV headroom. Prefer compact 4-bit sweet spot (Tier 1 -> Tier 2 -> Tier 3) over Q5/Q6/Q8 bloat.
        dense_weight_cap_gib = balanced_target_gib * 0.82
        fitting = [v for v in candidates if (v.total_bytes / GIB) <= dense_weight_cap_gib]
        if fitting:
            pick = _pick_from_tiers(fitting, (1, 2, 3, 4, 5, 6))
            if pick is not None:
                return pick
        return min(candidates, key=lambda v: v.total_bytes)

    # MoE: strictly monotonic Experience-First selection across Full-GPU and Streaming regimes.
    # Always prefers Tier 1/2 compact 4-bit (e.g. UD-IQ4_XS) whenever it fits streaming budget
    # (<= 2.10x RAM), dropping to Tier 3/5 only when no 4-bit variant fits.
    full_gpu_cap_gib = balanced_target_gib * 0.90
    max_stream_gib = ram_gib * 2.10

    full_gpu_pool = [v for v in candidates if (v.total_bytes / GIB) <= full_gpu_cap_gib]
    # Regime 1: Full-GPU Sweet-Spot 4-bit (Tier 1 compact 4-bit -> Tier 2 standard 4-bit)
    pick = _pick_from_tiers(full_gpu_pool, (1, 2))
    if pick is not None:
        return pick

    # Regime 2: Streaming (<= 2.10x RAM): Tier 1 -> Tier 2 -> Tier 3 -> Tier 5
    stream_pool = [v for v in candidates if (v.total_bytes / GIB) <= max_stream_gib]
    pick = _pick_from_tiers(stream_pool, (1, 2, 3, 5))
    if pick is not None:
        return pick

    # Regime 3: Repo only provides Tier 4 (Q5/Q6/Q8/BF16) or unknown quants
    pick = _pick_from_tiers(full_gpu_pool, (4, 6)) or _pick_from_tiers(stream_pool, (4, 6))
    if pick is not None:
        return pick

    # Fallback: smallest available quant
    return min(candidates, key=lambda v: v.total_bytes)


def resolve_repo_and_quant(spec: str) -> tuple[str, str | None]:
    raw = spec.strip()
    quant: str | None = None
    if ":" in raw and not raw.startswith("http"):
        base, quant = raw.rsplit(":", 1)
    else:
        base = raw
    repo = MODEL_ALIASES.get(base.lower(), base)
    return repo, quant


def fetch_repo_tree(repo: str, timeout_s: float = 30.0) -> list[dict[str, Any]]:
    quoted = urllib.parse.quote(repo, safe="/")
    url = f"https://huggingface.co/api/models/{quoted}/tree/main?recursive=1"
    req = urllib.request.Request(url, headers={"User-Agent": "MacFlash/0.2"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file_resumable(url: str, dest: Path, expected_size: int = 0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size == 0 or dest.stat().st_size == expected_size):
        print(f"  [skip] {dest.name} (already complete)")
        return

    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "MacFlash/0.2"}
    mode = "wb"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and expected_size > 0 and existing == expected_size:
            part.replace(dest)
            return
        raise

    with resp:
        status = getattr(resp, "status", None)
        if status is None:
            status = resp.getcode()

        if existing > 0:
            if status == 200:
                # Server ignored Range header and sent full file — overwrite from byte 0 to avoid corruption!
                mode = "wb"
                existing = 0
            elif status == 206:
                cr = resp.headers.get("Content-Range", "")
                m_cr = re.match(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", cr.strip(), flags=re.IGNORECASE)
                if not m_cr or int(m_cr.group(1)) != existing:
                    raise RuntimeError(
                        f"Server returned invalid Content-Range '{cr}' when resuming {dest.name} at offset {existing}"
                    )
            else:
                raise RuntimeError(f"Unexpected HTTP status {status} when resuming {dest.name}")

        total = expected_size
        if total == 0:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = existing + int(cl)
        done = existing
        last_pct = -1
        with open(part, mode) as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = int(done * 100 / total)
                    if pct != last_pct and (pct % 2 == 0 or pct == 100):
                        sys.stdout.write(f"\r  {dest.name}: {pct:3d}% ({done / GIB:.2f}/{total / GIB:.2f} GiB)")
                        sys.stdout.flush()
                        last_pct = pct
        sys.stdout.write("\n")

    if expected_size > 0:
        actual_size = part.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"Download size mismatch for {dest.name}: got {actual_size} bytes, expected {expected_size} bytes"
            )
    part.replace(dest)


def pull_model(
    spec: str = "qwen4-35b",
    hw: HardwareInfo | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    dry_run: bool = False,
) -> Path | None:
    if hw is None:
        from .hardware import probe_hardware
        hw = probe_hardware()
    repo, req_quant = resolve_repo_and_quant(spec)
    if "qwen4" not in repo.lower():
        print(f"[macflash pull] Note: MacFlash is optimized for Qwen4-35B-A3B; pulling '{repo}' in experimental mode.")
    print(f"[macflash pull] Inspecting {repo} for {hw.chip} ({hw.ram_gib:.1f} GiB RAM) ...")
    tree = fetch_repo_tree(repo)
    variants, mmprojs = group_repo_ggufs(tree)
    if not variants:
        print(f"ERROR: no GGUF files found in {repo}", file=sys.stderr)
        return None

    chosen = select_best_quant(variants, hw, repo, req_quant)
    if chosen is None:
        avail = ", ".join(v.quant for v in variants[:12])
        print(f"ERROR: quant '{req_quant}' not found. Available: {avail}", file=sys.stderr)
        return None

    if req_quant:
        print(f"[macflash pull] Selected quant     : {chosen.quant} ({len(chosen.files)} shard(s), {chosen.total_bytes / GIB:.2f} GiB)")
    else:
        print(
            f"[macflash pull] Auto-selected quant: {chosen.quant} ({len(chosen.files)} shard(s), "
            f"{chosen.total_bytes / GIB:.2f} GiB) [experience-first; override with repo:QUANT]"
        )
    mmproj_pick = mmprojs[0] if mmprojs else None
    if mmproj_pick:
        print(f"[macflash pull] Companion mmproj   : {mmproj_pick[0]} ({mmproj_pick[1] / GIB:.2f} GiB)")

    if dry_run:
        return None

    safe_repo = repo.replace("/", "__")
    dest_dir = models_dir / f"{safe_repo}-{chosen.quant}"
    quoted_repo = urllib.parse.quote(repo, safe="/")

    primary_dest: Path | None = None
    for idx, (rpath, sz) in enumerate(chosen.files):
        qpath = urllib.parse.quote(rpath, safe="/")
        url = f"https://huggingface.co/{quoted_repo}/resolve/main/{qpath}?download=true"
        dest = dest_dir / Path(rpath).name
        download_file_resumable(url, dest, sz)
        if idx == 0:
            primary_dest = dest

    if mmproj_pick:
        rpath, sz = mmproj_pick
        qpath = urllib.parse.quote(rpath, safe="/")
        url = f"https://huggingface.co/{quoted_repo}/resolve/main/{qpath}?download=true"
        download_file_resumable(url, dest_dir / Path(rpath).name, sz)

    print(f"[macflash pull] Ready: {primary_dest} (next: ./macflash serve)")
    return primary_dest
