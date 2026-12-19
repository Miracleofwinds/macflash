"""Unified CLI entry point for MacFlash (preserves all legacy commands + full-auto daemon commands)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .daemon import (
    DAEMON_LOG_FILE,
    DAEMON_PID_FILE,
    DAEMON_STATE_FILE,
    MacFlashDaemon,
    daemon_api_url,
    daemon_get,
    request_daemon_stop,
    daemon_is_running,
    daemon_post,
)
from .gguf import inspect_gguf
from .hardware import GIB, MIB, probe_hardware
from .planner import (
    DEFAULT_LLAMA_DIR,
    DEFAULT_SLOT_DIR,
    PATCH_FILE,
    PINS_DIR,
    ROOT_DIR,
    ExecutionPlan,
    bin_path,
    build_llama_args,
    build_plan,
    check_plan_budget,
    plan_to_dict,
)
from .pull import pull_model
from .registry import (
    CONFIG_DIR,
    DEFAULT_MODELS_DIR,
    AmbiguousModelError,
    count_mmproj_references,
    discover_models,
    is_path_managed,
    load_config,
    resolve_model_record,
    update_model_override,
)

LLAMA_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_BASE_COMMIT = "fdbe493884ea993bd5caf510827fc8acf5d29b3c"
# Full binary diff against the pinned base for MacFlash 1245a26 (before Patch 13/14).
LEGACY_PATCH_DIGESTS = {"f05669908fa436545a245a94b54afaff402209ef757c5697fc2ae90247f69c10"}


def _migrate_known_patch(llama_dir: Path) -> bool:
    git = ["git", "-C", str(llama_dir)]
    if subprocess.run(git + ["diff", "--cached", "--quiet"]).returncode:
        return False
    old = subprocess.check_output(git + [
        "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames",
        "--src-prefix=a/", "--dst-prefix=b/", "--diff-algorithm=myers", "HEAD", "--",
    ])
    if hashlib.sha256(old).hexdigest() not in LEGACY_PATCH_DIGESTS:
        return False
    # Validate against the pristine index before touching the working files.
    if subprocess.run(git + ["apply", "--cached", "--check", str(PATCH_FILE)]).returncode:
        return False
    print("[macflash install] Upgrading the previous MacFlash patch ...")
    subprocess.run(git + ["apply", "--reverse", "-"], input=old, check=True)
    try:
        subprocess.check_call(git + ["apply", str(PATCH_FILE)])
    except BaseException:
        subprocess.run(git + ["apply", "-"], input=old, check=True)
        raise
    return True


def _engine_outdated(llama_dir: Path) -> bool:
    # Prebuilt archives do not contain an upstream Git checkout.
    if not (llama_dir / ".git").exists():
        return False
    stamp = llama_dir / "build" / "macflash-patch.sha256"
    return not stamp.is_file() or stamp.read_text().strip() != hashlib.sha256(PATCH_FILE.read_bytes()).hexdigest()


def print_plan(plan: ExecutionPlan, cmd: list[str] | None = None) -> None:
    m = plan.model
    h = plan.hw
    print("MacFlash Auto-Plan")
    print("=" * 72)
    print(f"Hardware : {h.chip} | macOS {h.macos_version} | RAM {h.ram_gib:.1f} GiB | Metal Rec {h.metal_rec_mib/1024:.2f} GiB")
    print(f"Model    : {m.primary_path.name} ({len(m.shards)} shard(s), {m.total_disk_bytes/GIB:.2f} GiB on disk)")
    print(
        f"Arch     : {m.arch} | role={m.role} | {m.n_layers}L ({m.n_kv_layers} attn, {m.n_ssm_layers} SSM) | "
        f"MoE={m.n_experts}xTop-{m.n_expert_used} | MLA={'yes' if m.is_mla else 'no'} | "
        f"MTP={'yes' if m.has_mtp else 'no'} | Engram={m.engram_bytes/GIB:.2f} GiB"
    )
    if m.mmproj_path:
        print(f"Vision   : {m.mmproj_path.name} ({m.mmproj_bytes/MIB:.0f} MiB)")
    print("-" * 72)
    print(f"Profile  : {plan.profile} | tier={plan.tier} (target Metal <= {plan.target_metal_mib} MiB / {plan.target_metal_mib/1024:.2f} GiB)")
    print(f"Context  : -c {plan.ctx_size} | -b {plan.n_batch} -ub {plan.n_ubatch} | MTP-3: {'ON' if plan.use_mtp else 'OFF'}")
    print(f"Prefix   : RAM={plan.cache_ram_mib} MiB | SSD={plan.cache_ssd_mib} MiB (F_NOCACHE two-tier)")
    if plan.use_cmoe:
        pinned_s = f"K={len(plan.pinned_layers)} {plan.pinned_layers} ({plan.pin_source})" if plan.pinned_layers else f"none ({plan.pin_source})"
        pct = 100.0 * (plan.moe_cache_mib + sum(m.moe_layer_bytes[i] for i in plan.pinned_layers) / MIB) / max(1.0, m.total_moe_bytes / MIB)
        print(f"MoE Pool : -cmoe --moe-cache-mib {plan.moe_cache_mib} | Pinned: {pinned_s} | ~{min(100.0, pct):.1f}% resident")
    elif plan.use_fit_on:
        print("MoE Pool : Over-RAM dense fallback (-fit on partial offload)")
    else:
        print("MoE Pool : 100% GPU resident (no -cmoe offload needed)")
    print(
        f"Budget   : Non-MoE {m.non_moe_gpu_bytes/MIB:.0f} MiB + KV/RS {plan.est_kv_rs_mib} MiB + "
        f"Compute {plan.est_compute_mib} MiB -> Total Metal ~{plan.est_metal_total_mib} MiB "
        f"(~{plan.est_phys_gib:.2f} GiB phys, 0 swap target)"
    )
    if not plan.fits_budget:
        print(f"Status   : OVER BUDGET — {plan.budget_error}")
    for note in plan.notes:
        print(f"Note     : {note}")
    if cmd:
        print("-" * 72)
        print("Command  :")
        print("  " + " ".join(shlex.quote(c) for c in cmd))
    print("=" * 72)


def _inspect_macho_binary(bp: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    """Inspect a macOS Mach-O binary/dylib via otool.

    Returns (rpaths, rpath_deps, bad_rpaths, external_deps).
    """
    if platform.system() != "Darwin" or not shutil.which("otool"):
        return [], [], [], []
    rpaths: list[str] = []
    rpath_deps: list[str] = []
    external_deps: list[str] = []

    p_l = subprocess.run(["otool", "-L", str(bp)], capture_output=True, text=True)
    if p_l.returncode == 0:
        for line in p_l.stdout.splitlines()[1:]:
            s = line.strip()
            if not s:
                continue
            dep = s.split(" (", 1)[0].strip()
            if not dep:
                continue
            if dep.startswith("@rpath/"):
                rpath_deps.append(dep[len("@rpath/"):])
            elif not (
                dep.startswith("@loader_path/")
                or dep.startswith("@executable_path/")
                or dep.startswith("/usr/lib/")
                or dep.startswith("/System/Library/")
            ):
                external_deps.append(dep)

    p_lc = subprocess.run(["otool", "-l", str(bp)], capture_output=True, text=True)
    if p_lc.returncode == 0:
        lines = p_lc.stdout.splitlines()
        in_rpath = False
        for line in lines:
            st = line.strip()
            if st.startswith("cmd "):
                in_rpath = st == "cmd LC_RPATH"
            elif in_rpath and st.startswith("path "):
                rp = st[len("path "):].split(" (offset", 1)[0].strip()
                if rp:
                    rpaths.append(rp)
                in_rpath = False

    bad_rpaths = [rp for rp in rpaths if rp.startswith("/")]
    return rpaths, rpath_deps, bad_rpaths, external_deps


def _fixup_macos_rpaths(bin_dir: Path) -> None:
    """Ensure every built Mach-O binary and dylib uses @loader_path with zero hardcoded build paths."""
    if platform.system() != "Darwin":
        return
    if not (shutil.which("otool") and shutil.which("install_name_tool") and shutil.which("codesign")):
        return
    if not bin_dir.exists():
        return
    targets = sorted(
        p for p in bin_dir.iterdir()
        if p.is_file() and not p.is_symlink() and (p.name.startswith("llama-") or p.suffix == ".dylib")
    )
    for target in targets:
        rpaths, rpath_deps, bad_rpaths, _ = _inspect_macho_binary(target)
        modified = False
        for brp in bad_rpaths:
            r = subprocess.run(["install_name_tool", "-delete_rpath", brp, str(target)], capture_output=True, text=True)
            if r.returncode == 0:
                modified = True
        need_loader_rpath = bool(rpath_deps or bad_rpaths)
        if need_loader_rpath and "@loader_path" not in rpaths:
            r = subprocess.run(["install_name_tool", "-add_rpath", "@loader_path", str(target)], capture_output=True, text=True)
            if r.returncode == 0:
                modified = True
        if modified:
            subprocess.run(["codesign", "--force", "--sign", "-", str(target)], capture_output=True, text=True)


def _check_binary_runtime(bp: Path) -> tuple[str, bool, bool]:
    """Verify binary exists, executes `--version` without dyld errors, and is relocatable on macOS.

    Returns (status_text, is_broken, is_relocatable).
    """
    if not bp.exists():
        return "NOT BUILT (run ./macflash install)", False, False

    try:
        proc = subprocess.run([str(bp), "--version"], capture_output=True, text=True, timeout=5)
    except Exception as exc:
        return f"BROKEN ({exc})", True, False

    if proc.returncode != 0:
        combined = [ln.strip() for ln in (proc.stderr + "\n" + proc.stdout).splitlines() if ln.strip()]
        err_line = next(
            (ln for ln in combined if "Library not loaded" in ln or "dyld" in ln or "Symbol not found" in ln),
            combined[0] if combined else f"exit code {proc.returncode}",
        )
        return f"BROKEN ({err_line})", True, False

    if platform.system() == "Darwin" and shutil.which("otool"):
        issues: list[str] = []
        visited: set[Path] = set()
        queue: list[Path] = [bp]
        bin_dir = bp.parent
        while queue:
            cur = queue.pop(0)
            try:
                real_cur = cur.resolve()
            except OSError:
                continue
            if real_cur in visited:
                continue
            visited.add(real_cur)
            rpaths, rpath_deps, bad_rpaths, ext_deps = _inspect_macho_binary(cur)
            if bad_rpaths:
                issues.append(f"{cur.name}: hardcoded LC_RPATH {bad_rpaths[0]}")
            if rpath_deps and not any(rp in ("@loader_path", "@executable_path") or rp.startswith("@loader_path/") or rp.startswith("@executable_path/") for rp in rpaths):
                issues.append(f"{cur.name}: missing @loader_path in LC_RPATH")
            if ext_deps:
                issues.append(f"{cur.name}: non-system dylib {ext_deps[0]}")
            for lib in rpath_deps:
                cand = bin_dir / lib
                if not cand.exists():
                    issues.append(f"{cur.name}: missing sibling {lib}")
                else:
                    queue.append(cand)
        if issues:
            summary = "; ".join(dict.fromkeys(issues))[:180]
            return f"READY (WARNING: non-relocatable: {summary})", False, False

    return "READY (relocatable)", False, True


def cmd_doctor(args: argparse.Namespace) -> int:
    hw = probe_hardware(args.ram_gib)
    llama_dir = Path(args.llama_dir)
    strict = bool(getattr(args, "strict", False))
    print("MacFlash System Doctor")
    print("=" * 60)
    print(f"OS / Chip      : macOS {hw.macos_version} ({platform.machine()}) | {hw.chip}")
    print(f"System RAM     : {hw.ram_gib:.1f} GiB")
    probe_tag = "probed via Metal" if hw.metal_probed else "estimated (headless/sandbox)"
    print(f"Metal Ceiling  : {hw.metal_rec_mib:.0f} MiB ({hw.metal_rec_mib/1024:.2f} GiB) [{probe_tag}]")
    print(f"Current Swap   : {hw.swap_used_mib:.1f} MiB | VM Pressure: {hw.vm_pressure_level}")
    print("-" * 60)
    for tool in ("git", "cmake", "clang++", "python3"):
        loc = shutil.which(tool)
        print(f"Tool {tool:9s} : {'OK (' + loc + ')' if loc else 'MISSING'}")
    print(f"Patch File     : {'OK (' + str(PATCH_FILE) + ')' if PATCH_FILE.exists() else 'MISSING'}")
    any_broken = False
    any_strict_fail = False
    for b in ("llama-server", "llama-cli", "llama-completion", "llama-tokenize"):
        bp = bin_path(llama_dir, b)
        status, is_broken, is_relocatable = _check_binary_runtime(bp)
        print(f"Binary {b:16s}: {status}")
        any_broken = any_broken or is_broken
        if is_broken or not is_relocatable:
            any_strict_fail = True
    print("=" * 60)
    if any_broken or (strict and any_strict_fail):
        return 1
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    llama_dir = Path(args.llama_dir).resolve()
    if not PATCH_FILE.exists():
        print(f"ERROR: patch file missing: {PATCH_FILE}", file=sys.stderr)
        return 1
    if not llama_dir.exists():
        llama_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[macflash install] Cloning llama.cpp into {llama_dir} ...")
        subprocess.check_call(["git", "clone", LLAMA_REPO_URL, str(llama_dir)])
    if not (llama_dir / ".git").exists():
        print(f"ERROR: {llama_dir} is not a llama.cpp checkout. For a prebuilt release run ./macflash up. "
              "To build separately, specify a new --llama-dir.", file=sys.stderr)
        return 1
    head = subprocess.check_output(["git", "-C", str(llama_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != LLAMA_BASE_COMMIT:
        if subprocess.run(["git", "-C", str(llama_dir), "diff", "--quiet", "HEAD", "--"]).returncode:
            print("ERROR: Local llama.cpp edits found. Use a new --llama-dir to preserve them.", file=sys.stderr)
            return 1
        print(f"[macflash install] Checking out pinned base commit {LLAMA_BASE_COMMIT} ...")
        subprocess.check_call(["git", "-C", str(llama_dir), "checkout", LLAMA_BASE_COMMIT])
    check_apply = subprocess.run(["git", "-C", str(llama_dir), "apply", "--check", str(PATCH_FILE)], capture_output=True, text=True)
    if check_apply.returncode == 0:
        print(f"[macflash install] Applying {PATCH_FILE.name} ...")
        subprocess.check_call(["git", "-C", str(llama_dir), "apply", str(PATCH_FILE)])
    else:
        check_rev = subprocess.run(["git", "-C", str(llama_dir), "apply", "--reverse", "--check", str(PATCH_FILE)], capture_output=True, text=True)
        if check_rev.returncode == 0:
            print("[macflash install] Patch already applied — proceeding to build.")
        elif not _migrate_known_patch(llama_dir):
            print("ERROR: Unrecognized llama.cpp changes. Existing files preserved. "
                  "To build separately, specify a new --llama-dir.", file=sys.stderr)
            print(check_apply.stderr, file=sys.stderr)
            return 1
    build_dir = llama_dir / "build"
    cmake_cmd = [
        "cmake", "-S", str(llama_dir), "-B", str(build_dir),
        "-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON", "-DGGML_METAL_USE_BF16=ON",
        "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=@loader_path",
        "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF", "-DCMAKE_MACOSX_RPATH=ON",
        "-DLLAMA_OPENSSL=OFF",
    ]
    if platform.system() == "Darwin":
        cmake_cmd.append("-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0")
    if getattr(args, "portable", False):
        cmake_cmd.append("-DGGML_NATIVE=OFF")
    subprocess.check_call(cmake_cmd)
    jobs = str(getattr(args, "jobs", None) or os.cpu_count() or 8)
    subprocess.check_call([
        "cmake", "--build", str(build_dir),
        "--target", "llama-cli", "llama-completion", "llama-server", "llama-tokenize",
        "-j", jobs,
    ])
    _fixup_macos_rpaths(build_dir / "bin")
    (build_dir / "macflash-patch.sha256").write_text(hashlib.sha256(PATCH_FILE.read_bytes()).hexdigest() + "\n")
    print("[macflash install] Build complete! Run: ./macflash up")
    return 0


def _make_plan(args: argparse.Namespace) -> ExecutionPlan:
    hw = probe_hardware(args.ram_gib)
    # HF snapshot filenames identify shards. Their resolved blob names do not.
    model = inspect_gguf(Path(args.model).expanduser().absolute())
    return build_plan(
        hw=hw,
        model=model,
        profile=args.profile,
        ctx_arg=args.ctx,
        mtp_arg=args.mtp,
        pin_layers_arg=args.pin_layers,
        batch_override=args.batch,
        ubatch_override=args.ubatch,
    )


def cmd_plan(args: argparse.Namespace) -> int:
    plan = _make_plan(args)
    cmd = build_llama_args(
        plan, "serve", Path(args.llama_dir),
        host=args.host, port=args.port, alias=args.alias, slot_dir=Path(args.slot_dir),
    )
    if args.json:
        print(json.dumps(plan_to_dict(plan, cmd), indent=2))
        return 0
    print_plan(plan, cmd)
    return 0


def cmd_serve_or_run(args: argparse.Namespace, mode: str) -> int:
    plan = _make_plan(args)
    cmd = build_llama_args(
        plan, mode, Path(args.llama_dir),
        host=getattr(args, "host", "127.0.0.1"),
        port=getattr(args, "port", 8000),
        alias=getattr(args, "alias", None),
        slot_dir=Path(getattr(args, "slot_dir", DEFAULT_SLOT_DIR)),
        prompt=getattr(args, "prompt", None),
        n_predict=getattr(args, "n_predict", None),
        extra=getattr(args, "extra", None),
    )
    print_plan(plan, cmd)
    ok, err_msg, _ = check_plan_budget(plan)
    if not ok:
        print(f"ERROR: {err_msg}", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0
    if not Path(cmd[0]).exists():
        print(f"ERROR: binary not found: {cmd[0]}\nRun `./macflash install` first.", file=sys.stderr)
        return 1
    os.execv(cmd[0], cmd)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    args.pin_layers = "none"
    plan = _make_plan(args)
    ok, err_msg, _ = check_plan_budget(plan)
    if not ok:
        print_plan(plan)
        print(f"ERROR: {err_msg}", file=sys.stderr)
        return 1
    if not plan.model.is_moe:
        print("Model is not an MoE model — no layer pinning calibration needed.")
        return 0
    comp = bin_path(Path(args.llama_dir), "llama-completion")
    if not comp.exists():
        print(f"ERROR: {comp} not found. Run `./macflash install` first.", file=sys.stderr)
        return 1
    prompt = (
        "Explain the architecture of a lock-free concurrent ring buffer in C++17, "
        "write a complete implementation with memory_order_acquire/release semantics, "
        "and analyze cache-line false sharing."
    )
    cmd = [str(comp), "-m", str(plan.model.primary_path), "-fit", "off", "-ngl", "99", "-lm", "mmap", "-lzm", "on"]
    if plan.model.engram_bytes > 0:
        cmd += ["-ot", "per_layer_token_embd=CPU"]
    cmd += [
        "-cmoe", "--moe-cache-mib", str(plan.moe_cache_mib),
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-c", str(min(plan.ctx_size, 8192)), "-b", "2048", "-ub", "256",
        "--seed", "42", "--temp", "0", "-n", str(args.tokens), "-no-cnv", "-p", prompt,
    ]
    env = os.environ.copy()
    env["MACFLASH_MOE_LAYER_STATS"] = "1"
    print(f"[macflash calibrate] Profiling per-layer MoE miss entropy ({args.tokens} tokens) ...")
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
        return proc.returncode
    layer_misses = []
    for line in (proc.stderr + "\n" + proc.stdout).splitlines():
        m = re.search(r"layer\s+(\d+)\b.*?\bmisses\s*=\s*(\d+)", line)
        if m:
            layer_misses.append((int(m.group(1)), int(m.group(2))))
    if not layer_misses:
        print("WARNING: could not parse MACFLASH_MOE_LAYER_STATS output.", file=sys.stderr)
        return 1
    layer_misses.sort(key=lambda x: (-x[1], x[0]))
    ranked = [il for il, _ in layer_misses]
    PINS_DIR.mkdir(parents=True, exist_ok=True)
    pin_file = PINS_DIR / f"{plan.model.fingerprint}.json"
    pin_file.write_text(json.dumps({
        "model": plan.model.primary_path.name,
        "arch": plan.model.arch,
        "fingerprint": plan.model.fingerprint,
        "source": "calibrate",
        "tokens": args.tokens,
        "ranked_layers": ranked,
        "layer_misses": [{"layer": il, "misses": ms} for il, ms in layer_misses],
    }, indent=2), encoding="utf-8")
    print(f"[macflash calibrate] Done in {dt:.1f}s -> saved {pin_file}")
    print("Top-12 highest-miss layers:", ranked[:12])
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    plan = _make_plan(args)
    ok, err_msg, _ = check_plan_budget(plan)
    if not ok:
        print_plan(plan)
        print(f"ERROR: {err_msg}", file=sys.stderr)
        return 1
    llama_dir = Path(args.llama_dir)
    harness = ROOT_DIR / "scripts" / "bench_real_qwen4.py"
    if not harness.exists():
        print(f"ERROR: benchmark harness missing: {harness}", file=sys.stderr)
        return 1
    use_cli_mtp = plan.use_mtp
    bin_p = bin_path(llama_dir, "llama-cli" if use_cli_mtp else "llama-completion")
    if not bin_p.exists():
        print(f"ERROR: {bin_p} not found. Run `./macflash install` first.", file=sys.stderr)
        return 1
    prompt = args.prompt or (
        "Write a concise Python function to merge two sorted linked lists "
        "and briefly explain its time and space complexity."
    )
    inner = [str(bin_p), "-m", str(plan.model.primary_path), "-fit", "off", "-ngl", "99", "-lm", "mmap", "-lzm", "on"]
    if plan.ot_spec:
        inner += ["-ot", plan.ot_spec]
    if plan.use_cmoe:
        inner += ["-cmoe", "--moe-cache-mib", str(plan.moe_cache_mib)]
    inner += [
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-c", str(plan.ctx_size), "-b", str(min(plan.n_batch, 2048)), "-ub", str(min(plan.n_ubatch, 256)),
        "--seed", "42", "--temp", "0", "-n", str(args.n_predict),
    ]
    if use_cli_mtp:
        inner += ["-st", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "-p", prompt]
    else:
        inner += ["-no-cnv", "-p", prompt]
    print_plan(plan, inner)
    label = f"MacFlash_{plan.profile}_{'MTP3' if use_cli_mtp else 'T1'}"
    bcmd = [sys.executable, str(harness), "--label", label]
    if args.save_log:
        bcmd += ["--save-log", args.save_log]
    bcmd += ["--"] + inner
    return subprocess.call(bcmd)


def cmd_up(args: argparse.Namespace) -> int:
    existing = daemon_is_running()
    if existing:
        print(f"MacFlash daemon already running (pid={existing}). Use `./macflash status` or `./macflash down`.")
        return 0

    llama_dir = Path(args.llama_dir)
    if not bin_path(llama_dir, "llama-server").exists() or _engine_outdated(llama_dir):
        print("[macflash up] Installing or updating llama-server ...")
        rc = cmd_install(args)
        if rc != 0:
            return rc

    if getattr(args, "_daemon_child", False) or args.foreground:
        daemon = MacFlashDaemon(
            host=args.host,
            port=args.port,
            profile=args.profile,
            llama_dir=llama_dir,
            extra_model_dirs=[Path(d) for d in (args.model_dir or [])],
            include_external=False if args.no_external else None,
        )
        asyncio.run(daemon.serve_forever())
        return 0

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    child_cmd = [
        sys.executable, str(ROOT_DIR / "macflash"),
        "up", "--foreground",
        "--host", args.host, "--port", str(args.port),
        "--profile", args.profile, "--llama-dir", str(llama_dir),
    ]
    for d in (args.model_dir or []):
        child_cmd += ["--model-dir", d]
    if args.no_external:
        child_cmd += ["--no-external"]

    lf = open(DAEMON_LOG_FILE, "ab")
    proc = subprocess.Popen(child_cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    lf.close()

    for _ in range(40):
        if proc.poll() is not None:
            print(f"ERROR: daemon failed to start (see {DAEMON_LOG_FILE})", file=sys.stderr)
            return 1
        try:
            url = daemon_api_url("/health")
            if url and daemon_is_running() == proc.pid:
                with urllib.request.urlopen(url, timeout=1) as response:
                    info = json.load(response)
                if info.get("pid") == proc.pid and info.get("status") == "ok":
                    base = url.removesuffix("/health")
                    print(f"MacFlash daemon UP (pid={proc.pid})")
                    print(f"  Dashboard : {base}/ui")
                    print(f"  OpenAI    : {base}/v1")
                    print(f"  Anthropic : {base} (POST /v1/messages)")
                    print(f"  Log       : {DAEMON_LOG_FILE}")
                    return 0
        except (OSError, ValueError):
            pass
        time.sleep(0.25)
    print(f"ERROR: daemon readiness unconfirmed. Check {DAEMON_LOG_FILE} and ./macflash status.", file=sys.stderr)
    return 1


def cmd_down(args: argparse.Namespace) -> int:
    pid = daemon_is_running()
    if not pid:
        if DAEMON_PID_FILE.exists() or DAEMON_STATE_FILE.exists():
            print("Cannot confirm the MacFlash instance. No process was signalled.", file=sys.stderr)
            return 1
        print("MacFlash daemon is not running.")
        return 0
    if not request_daemon_stop(pid):
        print("Could not confirm the stop request. Check ./macflash status.", file=sys.stderr)
        return 1
    for _ in range(120):
        try:
            if DAEMON_PID_FILE.read_text().strip() != str(pid):
                break
        except FileNotFoundError:
            break
        time.sleep(0.25)
    else:
        print(f"Still waiting for MacFlash to shut down. Check {DAEMON_LOG_FILE}.", file=sys.stderr)
        return 1
    print(f"MacFlash daemon stopped (pid={pid}).")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    pid = daemon_is_running()
    if not pid:
        print("MacFlash daemon: STOPPED")
        return 1
    st = daemon_get("/api/status")
    hw = st["hardware"]
    print(f"MacFlash daemon: RUNNING (pid={pid}) | {hw['chip']} | swap_delta={st['swap_delta_mib']:+.1f} MiB | pressure={hw['vm_pressure_level']}")
    print(f"Models: {len(st['models'])} discovered | Active workers: {len(st['workers'])}")
    for w in st["workers"]:
        print(f"  - {w['model_id']} (pid={w['pid']}, port={w['port']}, {w['phys_footprint_gib']:.2f} GiB phys, idle={w['idle_s']:.0f}s)")
    return 0


def cmd_ls(args: argparse.Namespace) -> int:
    cfg = load_config()
    extra = [Path(d) for d in (args.model_dir or [])]
    recs = discover_models(cfg, extra_dirs=extra, include_external=False if args.no_external else None)
    hw = probe_hardware()
    if not recs:
        print(f"No GGUF models found. Drop models in {DEFAULT_MODELS_DIR} or run `./macflash pull qwen4-35b`.")
        return 0
    print(f"{'ID':38s} {'ROLE':9s} {'ARCH':12s} {'DISK':8s} {'MODE':14s} {'PIN'}")
    print("-" * 92)
    for mid, rec in sorted(recs.items()):
        pl = build_plan(hw, rec.info, profile=cfg.get("profile", "balanced"))
        mode = f"cmoe:{pl.moe_cache_mib}M" if pl.use_cmoe else ("fit-on" if pl.use_fit_on else "full-gpu")
        print(f"{mid:38s} {rec.info.role:9s} {rec.info.arch:12s} {rec.info.total_disk_bytes/GIB:6.2f}G {mode:14s} {'yes' if rec.pinned else 'no'}")
    return 0


def cmd_ps(args: argparse.Namespace) -> int:
    return cmd_status(args)


def cmd_pull(args: argparse.Namespace) -> int:
    hw = probe_hardware(args.ram_gib)
    dest = Path(args.dest).expanduser() if args.dest else DEFAULT_MODELS_DIR
    res = pull_model(args.repo, hw, models_dir=dest, dry_run=args.dry_run)
    if args.dry_run:
        return 0
    return 0 if res is not None else 1


def cmd_load(args: argparse.Namespace) -> int:
    res = daemon_post("/api/models/load", {"model": args.model})
    print(json.dumps(res))
    return 0


def cmd_unload(args: argparse.Namespace) -> int:
    res = daemon_post("/api/models/unload", {"model": args.model})
    print(json.dumps(res))
    return 0


def cmd_pin(args: argparse.Namespace, pin_val: bool) -> int:
    if daemon_is_running():
        res = daemon_post("/api/models/pin", {"model": args.model, "pin": pin_val})
        print(json.dumps(res))
        return 0
    recs = discover_models()
    try:
        rec = resolve_model_record(recs, args.model, raise_on_ambiguous=True)
    except AmbiguousModelError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    mid = rec.id if rec else args.model
    update_model_override(mid, {"pin": pin_val})
    print(f"{mid}: pinned={pin_val}")
    return 0


def remove_managed_model(
    model_query: str,
    *,
    cfg: dict[str, Any] | None = None,
    managed_root: Path = DEFAULT_MODELS_DIR,
    extra_dirs: list[Path] | None = None,
    include_external: bool = True,
) -> tuple[bool, str]:
    """Safely delete a MacFlash-managed model without touching custom/external directories or shared mmproj files."""
    all_recs = discover_models(
        cfg=cfg,
        extra_dirs=extra_dirs,
        include_external=include_external,
        managed_root=managed_root,
    )
    try:
        rec = resolve_model_record(all_recs, model_query, allow_substring=False, raise_on_ambiguous=True)
    except AmbiguousModelError as e:
        return False, f"ERROR: {e}"
    if rec is None:
        return (
            False,
            f"ERROR: exact model match not found: '{model_query}' "
            "(substring matching is disabled for `rm` to prevent accidental deletion; run `macflash ls` to see exact IDs)",
        )
    if not rec.managed or not all(is_path_managed(sp, managed_root) for sp in rec.info.shards):
        return (
            False,
            f"ERROR: refusing to delete unmanaged model '{rec.id}' (source={rec.source}, path={rec.info.primary_path}). "
            f"Only models inside {managed_root} can be removed by `macflash rm`.",
        )

    for sp in rec.info.shards:
        sp.unlink(missing_ok=True)

    mmproj_note = ""
    mmproj = rec.info.mmproj_path
    if mmproj is not None and mmproj.exists():
        if not is_path_managed(mmproj, managed_root):
            mmproj_note = " (kept external mmproj)"
        else:
            ref_cnt = count_mmproj_references(all_recs, mmproj, exclude_id=rec.id)
            if ref_cnt > 0:
                mmproj_note = f" (kept shared mmproj {mmproj.name}, referenced by {ref_cnt} other model(s))"
            else:
                mmproj.unlink(missing_ok=True)
                mmproj_note = f" + removed unreferenced mmproj {mmproj.name}"

    parent = rec.info.primary_path.parent
    try:
        if is_path_managed(parent, managed_root) and not any(parent.iterdir()):
            parent.rmdir()
    except OSError:
        pass
    return True, f"Removed {rec.id} ({len(rec.info.shards)} shard(s)){mmproj_note}"


def cmd_rm(args: argparse.Namespace) -> int:
    ok, msg = remove_managed_model(args.model)
    if not ok:
        print(msg, file=sys.stderr)
        return 1
    print(msg)
    return 0


def _add_plan_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="Path to GGUF model (or shard 00001-of-NNNNN.gguf)")
    p.add_argument("--profile", choices=("eco", "balanced", "max"), default="balanced")
    p.add_argument("--ctx", default="auto")
    p.add_argument("--mtp", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--pin-layers", default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--ubatch", type=int, default=None)
    p.add_argument("--ram-gib", type=float, default=None)
    p.add_argument("--llama-dir", default=str(DEFAULT_LLAMA_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="macflash",
        description="MacFlash: Zero-Config Memory-First Apple Silicon MoE Inference Engine",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up", help="Start full-auto multi-model daemon (OpenAI + Anthropic + /ui)")
    p_up.add_argument("--host", default="127.0.0.1")
    p_up.add_argument("--port", type=int, default=8000)
    p_up.add_argument("--profile", choices=("eco", "balanced", "max"), default="balanced")
    p_up.add_argument("--model-dir", action="append", default=None)
    p_up.add_argument("--no-external", action="store_true")
    p_up.add_argument("--foreground", action="store_true")
    p_up.add_argument("--llama-dir", default=str(DEFAULT_LLAMA_DIR))

    sub.add_parser("down", help="Stop MacFlash daemon and all workers")
    sub.add_parser("status", help="Show daemon status and live memory/swap telemetry")
    sub.add_parser("ps", help="Alias for status")

    p_ls = sub.add_parser("ls", help="List discovered GGUF models across local, LM Studio & HF Cache")
    p_ls.add_argument("--model-dir", action="append", default=None)
    p_ls.add_argument("--no-external", action="store_true")

    p_pull = sub.add_parser("pull", help="Auto-select best quant for this Mac and download GGUF from HF")
    p_pull.add_argument("repo", help="HF repo or alias (e.g. qwen4-35b, unsloth/Qwen3-30B-A3B-GGUF[:Q4_K_M])")
    p_pull.add_argument("--dest", default=None)
    p_pull.add_argument("--ram-gib", type=float, default=None)
    p_pull.add_argument("--dry-run", action="store_true")

    p_ld = sub.add_parser("load", help="Pre-load a model into the running daemon")
    p_ld.add_argument("model")
    p_ul = sub.add_parser("unload", help="Unload a running model worker")
    p_ul.add_argument("model")
    p_pin = sub.add_parser("pin", help="Pin a model so LRU eviction keeps it resident")
    p_pin.add_argument("model")
    p_unpin = sub.add_parser("unpin", help="Unpin a model")
    p_unpin.add_argument("model")
    p_rm = sub.add_parser("rm", help="Delete a managed model from ~/.macflash/models")
    p_rm.add_argument("model")

    p_doc = sub.add_parser("doctor", help="Inspect Apple Silicon hardware, Metal ceiling, and binaries")
    p_doc.add_argument("--ram-gib", type=float, default=None)
    p_doc.add_argument("--llama-dir", default=str(DEFAULT_LLAMA_DIR))
    p_doc.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any binary is missing, broken, or has non-relocatable rpath/dylib dependencies",
    )

    p_ins = sub.add_parser("install", help="Clone pinned llama.cpp, apply MacFlash Patch 1-14, and build")
    p_ins.add_argument("--jobs", "-j", type=int, default=None)
    p_ins.add_argument("--llama-dir", default=str(DEFAULT_LLAMA_DIR))
    p_ins.add_argument("--portable", action="store_true", help="Disable -mcpu=native (GGML_NATIVE=OFF) for M1-M4 portable release builds")

    p_plan = sub.add_parser("plan", help="Inspect GGUF & compute optimal Long-Context-First plan")
    _add_plan_flags(p_plan)
    p_plan.add_argument("--json", action="store_true")
    p_plan.add_argument("--host", default="127.0.0.1")
    p_plan.add_argument("--port", type=int, default=8000)
    p_plan.add_argument("--alias", default=None)
    p_plan.add_argument("--slot-dir", default=str(DEFAULT_SLOT_DIR))

    p_srv = sub.add_parser("serve", help="Start single-model llama-server with auto-tuned plan")
    _add_plan_flags(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--alias", default=None)
    p_srv.add_argument("--slot-dir", default=str(DEFAULT_SLOT_DIR))
    p_srv.add_argument("--dry-run", action="store_true")
    p_srv.add_argument("extra", nargs=argparse.REMAINDER)

    p_run = sub.add_parser("run", help="Launch interactive or single-prompt llama-cli")
    _add_plan_flags(p_run)
    p_run.add_argument("-p", "--prompt", default=None)
    p_run.add_argument("-n", "--n-predict", type=int, default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("extra", nargs=argparse.REMAINDER)

    p_cal = sub.add_parser("calibrate", help="Profile per-layer MoE miss entropy and cache optimal pins")
    _add_plan_flags(p_cal)
    p_cal.add_argument("--tokens", type=int, default=256)

    p_tune = sub.add_parser("tune", help="Alias for calibrate (one-shot optimal pin profiling)")
    _add_plan_flags(p_tune)
    p_tune.add_argument("--tokens", type=int, default=256)

    p_ben = sub.add_parser("bench", help="Run XNU physical RAM / Swap / TPS telemetry benchmark")
    _add_plan_flags(p_ben)
    p_ben.add_argument("-n", "--n-predict", type=int, default=256)
    p_ben.add_argument("-p", "--prompt", default=None)
    p_ben.add_argument("--save-log", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "up":
        return cmd_up(args)
    if args.cmd == "down":
        return cmd_down(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "ps":
        return cmd_ps(args)
    if args.cmd == "ls":
        return cmd_ls(args)
    if args.cmd == "pull":
        return cmd_pull(args)
    if args.cmd == "load":
        return cmd_load(args)
    if args.cmd == "unload":
        return cmd_unload(args)
    if args.cmd == "pin":
        return cmd_pin(args, True)
    if args.cmd == "unpin":
        return cmd_pin(args, False)
    if args.cmd == "rm":
        return cmd_rm(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "install":
        return cmd_install(args)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "serve":
        return cmd_serve_or_run(args, "serve")
    if args.cmd == "run":
        return cmd_serve_or_run(args, "run")
    if args.cmd in ("calibrate", "tune"):
        return cmd_calibrate(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    return 2
