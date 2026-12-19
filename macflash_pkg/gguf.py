"""Pure-Python multi-shard GGUF v2/v3 header scanner with role, MLA, and VLM mmproj detection."""

from __future__ import annotations

import hashlib
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# GGML tensor type -> (block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    34: (256, 54),   # TQ1_0
    35: (256, 66),   # TQ2_0
    39: (32, 17),    # MXFP4
    40: (64, 36),    # NVFP4
    41: (128, 18),   # Q1_0
    42: (32, 10),    # Q2_0
    43: (1, 1),      # F8_E4M3
}

GGUF_SCALAR_FMT: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

EMBEDDING_ARCHES = {
    "bert",
    "nomic-bert",
    "nomic-bert-moe",
    "jina-bert-v2",
    "modern-bert",
    "xlm-roberta",
    "roberta",
}


@dataclass
class GGUFModelInfo:
    primary_path: Path
    shards: list[Path]
    arch: str
    name: str
    n_layers: int
    n_experts: int
    n_expert_used: int
    ctx_train: int
    n_embd: int
    n_head_kv: int
    head_k: int
    head_v: int
    n_kv_layers: int
    n_ssm_layers: int
    has_mtp: bool
    engram_bytes: int
    non_moe_gpu_bytes: int
    moe_layer_bytes: dict[int, int] = field(default_factory=dict)
    total_disk_bytes: int = 0
    role: str = "chat"  # chat | vision | embedding | rerank
    mmproj_path: Path | None = None
    mmproj_bytes: int = 0
    is_mla: bool = False
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    has_fused_gate_up: bool = False
    content_fingerprint: str = ""
    mmproj_fingerprint: str = ""

    @property
    def total_moe_bytes(self) -> int:
        return sum(self.moe_layer_bytes.values())

    @property
    def is_moe(self) -> bool:
        return len(self.moe_layer_bytes) > 0

    @property
    def fingerprint(self) -> str:
        raw = f"{self.arch}|{self.n_layers}|{self.n_experts}|{self.total_moe_bytes}|{self.primary_path.name}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    @property
    def effective_content_fingerprint(self) -> str:
        if self.content_fingerprint:
            return self.content_fingerprint
        raw = f"{self.fingerprint}|{self.total_disk_bytes}|{self.mmproj_bytes}|{int(self.has_mtp)}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes from GGUF")
    return buf


def _read_gguf_str(f) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_or_read_val(f, vtype: int, keep: bool) -> Any:
    if vtype == 8:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        if keep:
            return _read_exact(f, n).decode("utf-8", errors="replace")
        f.seek(n, os.SEEK_CUR)
        return None
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in GGUF_SCALAR_FMT:
            fmt = GGUF_SCALAR_FMT[elem_type]
            sz = struct.calcsize(fmt)
            if keep and count <= 512:
                raw = _read_exact(f, sz * count)
                return [struct.unpack_from(fmt, raw, i * sz)[0] for i in range(count)]
            f.seek(sz * count, os.SEEK_CUR)
            return None
        if elem_type == 8:
            vals = []
            for _ in range(count):
                (n,) = struct.unpack("<Q", _read_exact(f, 8))
                if keep and count <= 128:
                    vals.append(_read_exact(f, n).decode("utf-8", errors="replace"))
                else:
                    f.seek(n, os.SEEK_CUR)
            return vals if keep else None
        for _ in range(count):
            _skip_or_read_val(f, elem_type, False)
        return None
    if vtype in GGUF_SCALAR_FMT:
        fmt = GGUF_SCALAR_FMT[vtype]
        raw = _read_exact(f, struct.calcsize(fmt))
        return struct.unpack(fmt, raw)[0] if keep else None
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _ggml_tensor_nbytes(dims: list[int], gtype: int) -> int:
    if not dims:
        return 0
    ne0 = dims[0]
    n_rows = 1
    for d in dims[1:]:
        n_rows *= d
    blck, tsz = GGML_TYPES.get(gtype, (32, 18))
    return ((ne0 + blck - 1) // blck) * tsz * n_rows


AUX_GGUF_TOKENS: set[str] = {
    "mtp",
    "dflash",
    "draft",
    "eagle",
    "eagle3",
    "medusa",
    "speculator",
    "projector",
    "vocoder",
    "immatrix",
    "lora",
    "adapter",
}

def is_auxiliary_gguf(relative_path: str | Path) -> bool:
    """Classify sidecars using paths relative to a repository or model root."""
    parts = Path(relative_path).parts
    if not parts:
        return False
    if any(part.lower() in AUX_GGUF_TOKENS for part in parts[:-1]):
        return True
    name = Path(parts[-1]).stem.lower()
    tokens = re.split(r"[^a-z0-9]+", name)
    # A full model may include "Vision" in its name.
    return ("mmproj" in name or tokens[0] in {"vision", "audio"}
            or any(t in AUX_GGUF_TOKENS for t in tokens))


def discover_shards(path: Path) -> list[Path]:
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name)
    if not m:
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return [path]
    prefix, _, total_s = m.groups()
    total = int(total_s)
    if total <= 0:
        raise ValueError(f"Invalid shard count in filename: {path.name}")
    shards: list[Path] = []
    missing: list[str] = []
    for idx in range(1, total + 1):
        cand = path.parent / f"{prefix}-{idx:05d}-of-{total_s}.gguf"
        if cand.exists():
            shards.append(cand)
        else:
            missing.append(cand.name)
    if missing:
        raise FileNotFoundError(
            f"Incomplete sharded GGUF '{path.name}': missing {len(missing)}/{total} shard(s): "
            f"{', '.join(missing[:3])}"
        )
    return shards


def find_sibling_mmproj(model_path: Path) -> Path | None:
    """Locate a companion mmproj*.gguf in the same directory if present."""
    parent = model_path.parent
    try:
        cands = sorted(
            p for p in parent.iterdir()
            if p.is_file() and p.suffix.lower() == ".gguf" and "mmproj" in p.name.lower()
        )
    except OSError:
        return None
    if not cands:
        return None
    # Prefer bf16/f16/q8 mmproj when multiple exist
    for pref in ("f16", "bf16", "q8_0"):
        for c in cands:
            if pref in c.name.lower():
                return c
    return cands[0]


def _scan_gguf_shard(path: Path, read_kv: bool) -> tuple[dict[str, Any], list[tuple[str, list[int], int, int]]]:
    kv: dict[str, Any] = {}
    tensors: list[tuple[str, list[int], int, int]] = []
    wanted_suffixes = (
        "general.architecture",
        "general.name",
        ".block_count",
        ".expert_count",
        ".expert_used_count",
        ".context_length",
        ".embedding_length",
        ".pooling_type",
        ".attention.head_count",
        ".attention.head_count_kv",
        ".attention.key_length",
        ".attention.value_length",
        ".attention.kv_lora_rank",
        ".attention.key_length_mla",
        ".rope.dimension_count",
        ".ssm.state_size",
        ".nextn_predict_layers",
        ".attention.compress_ratios",
        ".attention.indexer.top_k",
        ".attention.indexer.key_length",
    )

    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")

        for _ in range(n_kv):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            keep = read_kv and (key in wanted_suffixes or any(key.endswith(s) for s in wanted_suffixes))
            val = _skip_or_read_val(f, vtype, keep)
            if keep:
                kv[key] = val

        for _ in range(n_tensors):
            tname = _read_gguf_str(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            gtype, _offs = struct.unpack("<IQ", _read_exact(f, 12))
            nbytes = _ggml_tensor_nbytes(dims, gtype)
            tensors.append((tname, dims, gtype, nbytes))

    return kv, tensors


def inspect_gguf(model_path: Path) -> GGUFModelInfo:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    shards = discover_shards(model_path)
    primary = shards[0]

    meta: dict[str, Any] = {}
    all_tensors: list[tuple[str, list[int], int, int]] = []
    for i, sp in enumerate(shards):
        kv, ts = _scan_gguf_shard(sp, read_kv=(i == 0))
        if i == 0:
            meta = kv
        all_tensors.extend(ts)

    arch = str(meta.get("general.architecture", "unknown"))
    name = str(meta.get("general.name", primary.stem))

    def mget(suffix: str, default: Any = 0) -> Any:
        for k in (f"{arch}.{suffix}", suffix):
            if k in meta:
                return meta[k]
        return default

    n_layers = int(mget("block_count", 0))
    n_experts = int(mget("expert_count", 0))
    n_expert_used = int(mget("expert_used_count", 0))
    ctx_train = int(mget("context_length", 32768))
    n_embd = int(mget("embedding_length", 2048))
    n_head_kv_raw = mget("attention.head_count_kv", 2)
    if isinstance(n_head_kv_raw, list):
        nz = [int(x) for x in n_head_kv_raw if int(x) > 0]
        n_head_kv = max(nz) if nz else 2
        n_kv_layers = len(nz)
    else:
        n_head_kv = int(n_head_kv_raw) if n_head_kv_raw else 2
        n_kv_layers = n_layers

    head_k = int(mget("attention.key_length", 128))
    head_v = int(mget("attention.value_length", head_k))
    kv_lora_rank = int(mget("attention.kv_lora_rank", 0))
    qk_rope_head_dim = int(mget("rope.dimension_count", 64)) if kv_lora_rank > 0 else 0
    is_mla = kv_lora_rank > 0 or arch in ("deepseek2", "deepseek32", "deepseek4", "deepseek41", "glm-dsa")
    if is_mla and kv_lora_rank == 0:
        kv_lora_rank = 512

    nextn = int(mget("nextn_predict_layers", 0))
    n_main_layers = (n_layers - nextn) if (nextn > 0 and n_layers > nextn) else n_layers

    engram_bytes = 0
    non_moe_gpu_bytes = 0
    moe_layer_bytes: dict[int, int] = {}
    ssm_layers: set[int] = set()
    kv_attn_layers: set[int] = set()
    has_mtp = nextn > 0
    has_fused_gate_up = False
    has_lm_head = False
    has_cls_head = False

    re_blk = re.compile(r"^blk\.(\d+)\.(.+)$")
    for tname, _dims, _gtype, nbytes in all_tensors:
        if tname == "output.weight":
            has_lm_head = True
        if tname.startswith("cls.") or "classifier" in tname:
            has_cls_head = True
        if "per_layer_token_embd" in tname:
            engram_bytes += nbytes
            continue
        m = re_blk.match(tname)
        if m:
            il = int(m.group(1))
            rest = m.group(2)
            if il >= n_main_layers and n_main_layers > 0:
                has_mtp = True
            if "_exps." in rest:
                if "gate_up_exps" in rest:
                    has_fused_gate_up = True
                if il < n_main_layers or n_main_layers == 0:
                    moe_layer_bytes[il] = moe_layer_bytes.get(il, 0) + nbytes
                else:
                    non_moe_gpu_bytes += nbytes
                continue
            if "ssm_" in rest:
                ssm_layers.add(il)
            if "attn_k." in rest or "attn_k_proj." in rest or "attn_k_a." in rest or "attn_kv_a_mqa." in rest:
                kv_attn_layers.add(il)
        non_moe_gpu_bytes += nbytes

    if kv_attn_layers and ssm_layers:
        n_kv_layers = len([il for il in kv_attn_layers if il < n_main_layers])
    n_ssm_layers = len([il for il in ssm_layers if il < n_main_layers])
    total_disk = sum(sp.stat().st_size for sp in shards)

    # Compute content/version fingerprint from shard metadata + 64 KiB header digest
    cf_hash = hashlib.sha1()
    cf_hash.update(f"{arch}|{n_layers}|{n_experts}|{sum(moe_layer_bytes.values())}|".encode("utf-8"))
    for sp in shards:
        st = sp.stat()
        cf_hash.update(f"{sp.name}|{st.st_size}|{st.st_mtime_ns}|".encode("utf-8"))
        with open(sp, "rb") as f:
            cf_hash.update(f.read(65536))
    content_fingerprint = cf_hash.hexdigest()[:16]

    # Role & sibling mmproj detection
    lower_name = f"{name} {primary.name}".lower()
    mmproj = find_sibling_mmproj(primary)
    mmproj_bytes = mmproj.stat().st_size if mmproj else 0
    mmproj_fingerprint = ""
    if mmproj is not None:
        mst = mmproj.stat()
        mh = hashlib.sha1()
        mh.update(f"{mmproj.name}|{mst.st_size}|{mst.st_mtime_ns}|".encode("utf-8"))
        with open(mmproj, "rb") as f:
            mh.update(f.read(65536))
        mmproj_fingerprint = mh.hexdigest()[:12]
    pooling_type = mget("pooling_type", None)

    if "rerank" in lower_name or (has_cls_head and not has_lm_head):
        role = "rerank"
    elif arch in EMBEDDING_ARCHES or pooling_type not in (None, 0) or "embed" in lower_name or "bge-" in lower_name:
        role = "embedding"
    elif mmproj is not None:
        role = "vision"
    else:
        role = "chat"

    return GGUFModelInfo(
        primary_path=primary,
        shards=shards,
        arch=arch,
        name=name,
        n_layers=n_layers,
        n_experts=n_experts,
        n_expert_used=n_expert_used,
        ctx_train=ctx_train,
        n_embd=n_embd,
        n_head_kv=n_head_kv,
        head_k=head_k,
        head_v=head_v,
        n_kv_layers=max(1, n_kv_layers),
        n_ssm_layers=n_ssm_layers,
        has_mtp=has_mtp,
        engram_bytes=engram_bytes,
        non_moe_gpu_bytes=non_moe_gpu_bytes,
        moe_layer_bytes=moe_layer_bytes,
        total_disk_bytes=total_disk,
        role=role,
        mmproj_path=mmproj,
        mmproj_bytes=mmproj_bytes,
        is_mla=is_mla,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        has_fused_gate_up=has_fused_gate_up,
        content_fingerprint=content_fingerprint,
        mmproj_fingerprint=mmproj_fingerprint,
    )
