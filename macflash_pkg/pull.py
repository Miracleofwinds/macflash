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
from .registry import DEFAULT_MODELS_DIR, MODEL_ALIASES

# Higher score = higher fidelity (picked when hardware budget allows 0-Swap sweet spot)
QUANT_RANK: list[tuple[str, int]] = [
    ("BF16", 100),
    ("F16", 99),
    ("Q8_0", 95),
    ("Q6_K_XL", 90),
    ("Q6_K", 88),
    ("Q5_K_M", 82),
    ("Q5_K_S", 80),
    ("Q5_0", 78),
    ("Q4_K_XL", 75),
    ("Q4_K_M", 72),
    ("UD-Q4_K_XL", 74),
    ("UD-Q4_K_M", 71),
    ("UD-IQ4_XS", 68),
    ("IQ4_XS", 66),
    ("IQ4_NL", 64),
    ("Q4_K_S", 62),
    ("Q4_0", 60),
    ("UD-Q3_K_XL", 55),
    ("Q3_K_L", 52),
    ("Q3_K_M", 50),
    ("UD-IQ3_XXS", 47),
    ("IQ3_S", 46),
    ("IQ3_M", 45),
    ("IQ3_XXS", 42),
    ("Q3_K_S", 40),
    ("UD-IQ2_XXS", 35),
    ("IQ2_S", 33),
    ("IQ2_M", 32),
    ("IQ2_XS", 30),
    ("IQ2_XXS", 28),
    ("Q2_K_L", 26),
    ("Q2_K", 24),
    ("IQ1_M", 18),
    ("IQ1_S", 15),
]


@dataclass
class QuantVariant:
    quant: str
    files: list[tuple[str, int]]  # (repo_rel_path, size_bytes)
    total_bytes: int
    score: int


def _quant_score(name: str) -> int:
    up = name.upper()
    for pat, sc in QUANT_RANK:
        if pat == up:
            return sc
    for pat, sc in QUANT_RANK:
        if pat in up:
            return sc
    return 10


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
    metal_gib = hw.metal_rec_mib / 1024.0
    is_moe = _is_moe_repo_hint(repo)

    # Zero-swap sweet spot:
    # - Dense: must fit inside ~82% of Metal working set (leaving room for long KV + OS)
    # - MoE: MacFlash streams cold experts over F_NOCACHE SSD, so up to ~2.2x RAM runs smoothly!
    budget_gib = (ram_gib * 2.2) if is_moe else (metal_gib * 0.82)

    # Prefer highest quality fitting within budget
    fitting = [v for v in candidates if (v.total_bytes / GIB) <= budget_gib]
    if fitting:
        # On 16–32 GB MoE Macs, cap auto-pick at Q4_K_M / UD-IQ4_XS tier unless full model fits comfortably in RAM
        if is_moe and ram_gib <= 32.5:
            q4_fit = [v for v in fitting if (v.total_bytes / GIB) <= metal_gib * 0.80 or v.score <= 75]
            if q4_fit:
                return max(q4_fit, key=lambda v: (v.score, v.total_bytes))
        return max(fitting, key=lambda v: (v.score, v.total_bytes))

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
    spec: str,
    hw: HardwareInfo,
    models_dir: Path = DEFAULT_MODELS_DIR,
    dry_run: bool = False,
) -> Path | None:
    repo, req_quant = resolve_repo_and_quant(spec)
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

    print(f"[macflash pull] Auto-selected quant: {chosen.quant} ({len(chosen.files)} shard(s), {chosen.total_bytes / GIB:.2f} GiB)")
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

    print(f"[macflash pull] Ready: {primary_dest}")
    return primary_dest
