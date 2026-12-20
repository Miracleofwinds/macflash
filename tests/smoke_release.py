"""Exercise an unpacked MacFlash release with an isolated home and no real model weights."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def _write_mock_qwen4_gguf(path: Path) -> None:
    """Write a tiny valid GGUF v3 header with Qwen4-35B-A3B metadata (0 tensors)."""
    entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, b"qwen4exp"),
        ("general.name", 8, b"Qwen4-35B-A3B-Mock"),
        ("qwen4exp.block_count", 4, struct.pack("<I", 40)),
        ("qwen4exp.expert_count", 4, struct.pack("<I", 256)),
        ("qwen4exp.expert_used_count", 4, struct.pack("<I", 8)),
        ("qwen4exp.context_length", 4, struct.pack("<I", 262144)),
    ]
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
    for k, vtype, raw in entries:
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype)
        if vtype == 8:
            buf += struct.pack("<Q", len(raw)) + raw
        else:
            buf += raw
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def smoke(executable: Path, home: Path) -> None:
    env = dict(os.environ, HOME=str(home), PYTHONDONTWRITEBYTECODE="1", NO_PROXY="127.0.0.1")
    env.pop("PYTHONPATH", None)

    def run(*args: str, success: bool = True) -> str:
        result = subprocess.run(
            [str(executable), *args],
            cwd=home,
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        if (result.returncode == 0) != success:
            raise RuntimeError(f"Unexpected result for {args}: rc={result.returncode}\n{result.stdout}\n{result.stderr}")
        return result.stdout

    help_out = run("--help")
    for cmd_name in ("pull", "plan", "serve", "run", "bench", "doctor"):
        assert cmd_name in help_out, f"Missing command {cmd_name} in --help"

    doc_out = run("doctor", "--strict")
    assert "READY (relocatable)" in doc_out, doc_out
    print("doctor --strict: OK")

    mock_model = home / "Qwen4-35B-A3B-Mock.gguf"
    _write_mock_qwen4_gguf(mock_model)

    plan_raw = run("plan", "--json", "--ram-gib", "24", str(mock_model))
    plan_data = json.loads(plan_raw)
    assert plan_data["model"]["arch"] == "qwen4exp"
    assert plan_data["plan"]["ctx_size"] == 262144
    assert plan_data["plan"]["fits_budget"] is True
    assert "serve_cmd" in plan_data
    print("plan --json: OK")

    serve_out = run("serve", "--dry-run", "--ram-gib", "24", str(mock_model))
    assert "MacFlash Auto-Plan" in serve_out
    assert "--alias qwen4-35b-a3b" in serve_out
    print("serve --dry-run: OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="macflash-smoke-") as folder:
        smoke(Path(sys.argv[1]).resolve(), Path(folder))
