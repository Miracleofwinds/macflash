#!/usr/bin/env python3
"""
MacFlash Real Qwen4-35B-A3B Telemetry & Benchmark Harness for macOS (Apple Silicon).

Tracks exact XNU kernel process telemetry via proc_pid_rusage (RUSAGE_INFO_V4):
  - ri_lifetime_max_phys_footprint (exact peak physical footprint)
  - ri_resident_size (peak RSS including mmap clean pages)
  - ri_wired_size (peak wired memory)
  - ri_diskio_bytesread / ri_pageins (exact NVMe SSD bytes read & pageins)
  - sysctl vm.swapusage delta (exact macOS swap delta)
And parses llama.cpp prompt eval (pp) / generation (tg) tok/s + MTP acceptance stats.
"""

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RUSAGE_INFO_V4 = 4


class RUsageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


libSystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libSystem.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
libSystem.proc_pid_rusage.restype = ctypes.c_int


def get_pid_rusage(pid: int):
    info = RUsageInfoV4()
    rc = libSystem.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info))
    if rc != 0:
        return None
    return info


def get_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


def parse_llama_timings(stderr_text: str, stdout_text: str = ""):
    res = {
        "load_ms": None,
        "pp_tokens": None,
        "pp_tps": None,
        "tg_tokens": None,
        "tg_tps": None,
        "draft_accept_pct": None,
    }
    combined = stderr_text + "\n" + stdout_text
    m = re.search(r"load time\s*=\s*([0-9.]+)\s*ms", combined)
    if m:
        res["load_ms"] = float(m.group(1))
    m = re.search(
        r"prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*([0-9]+)\s*tokens.*?([0-9.]+)\s*tokens per second",
        combined,
    )
    if m:
        res["pp_tokens"] = int(m.group(1))
        res["pp_tps"] = float(m.group(2))
    m = re.search(
        r"(?<!prompt )eval time\s*=\s*[0-9.]+\s*ms\s*/\s*([0-9]+)\s*(?:runs|tokens).*?([0-9.]+)\s*tokens per second",
        combined,
    )
    if m:
        res["tg_tokens"] = int(m.group(1))
        res["tg_tps"] = float(m.group(2))
    if res["pp_tps"] is None or res["tg_tps"] is None:
        m = re.search(r"Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s", combined)
        if m:
            if res["pp_tps"] is None:
                res["pp_tps"] = float(m.group(1))
            if res["tg_tps"] is None:
                res["tg_tps"] = float(m.group(2))
    m = re.search(r"accept\s*=\s*([0-9.]+)%", combined)
    if m:
        res["draft_accept_pct"] = float(m.group(1))
    return res


def run_benchmark(label: str, cmd: list[str], save_output: str | None = None):
    swap_before = get_swap_used_mb()
    swap_peak = swap_before
    peak_phys = 0
    peak_rss = 0
    peak_wired = 0
    last_disk_read = 0
    last_pageins = 0

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Drain stdout/stderr asynchronously via threads while polling XNU rusage
    import threading

    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def reader(stream, dst):
        for line in stream:
            dst.append(line)

    t_out = threading.Thread(target=reader, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=reader, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    while proc.poll() is None:
        ru = get_pid_rusage(proc.pid)
        if ru is not None:
            peak_phys = max(peak_phys, ru.ri_phys_footprint, ru.ri_lifetime_max_phys_footprint)
            peak_rss = max(peak_rss, ru.ri_resident_size)
            peak_wired = max(peak_wired, ru.ri_wired_size)
            last_disk_read = max(last_disk_read, ru.ri_diskio_bytesread)
            last_pageins = max(last_pageins, ru.ri_pageins)
        sw = get_swap_used_mb()
        if sw > swap_peak:
            swap_peak = sw
        time.sleep(0.15)

    t_out.join()
    t_err.join()
    elapsed = time.monotonic() - t0
    swap_after = get_swap_used_mb()

    stdout_text = "".join(out_chunks)
    stderr_text = "".join(err_chunks)
    timings = parse_llama_timings(stderr_text, stdout_text)

    gib = 1024.0 ** 3
    result = {
        "label": label,
        "returncode": proc.returncode,
        "wall_s": round(elapsed, 2),
        "peak_phys_gib": round(peak_phys / gib, 2),
        "peak_rss_gib": round(peak_rss / gib, 2),
        "peak_wired_gib": round(peak_wired / gib, 2),
        "disk_read_gib": round(last_disk_read / gib, 2),
        "pageins": int(last_pageins),
        "swap_before_mb": round(swap_before, 1),
        "swap_peak_delta_mb": round(swap_peak - swap_before, 1),
        "swap_end_delta_mb": round(swap_after - swap_before, 1),
        **timings,
        "output_preview": stdout_text[:400].replace("\n", " "),
    }

    if save_output:
        Path(save_output).write_text(
            f"=== STDOUT ===\n{stdout_text}\n\n=== STDERR ===\n{stderr_text}\n",
            encoding="utf-8",
        )

    print(
        f"[{label}] rc={proc.returncode} | wall={elapsed:.1f}s | "
        f"peak_phys={result['peak_phys_gib']:.2f} GiB | peak_rss={result['peak_rss_gib']:.2f} GiB | "
        f"disk_rd={result['disk_read_gib']:.2f} GiB | dSwap_peak={result['swap_peak_delta_mb']:+.1f} MiB | "
        f"pp={result['pp_tps']} tok/s | tg={result['tg_tps']} tok/s | mtp_acc={result['draft_accept_pct']}"
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--save-log", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("ERROR: provide command after --", file=sys.stderr)
        sys.exit(2)

    res = run_benchmark(args.label, cmd, args.save_log)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.exit(res["returncode"])


if __name__ == "__main__":
    main()
