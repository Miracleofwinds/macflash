#!/usr/bin/env python3
"""E2E verification of Patch 8 (Layer-First + MTP-3 + Prefix Cache) via macflash_serve.sh 256k."""
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORT = int(os.environ.get("MACFLASH_TEST_PORT", "8081"))
URL = f"http://127.0.0.1:{PORT}"
ROOT_DIR = Path(__file__).resolve().parents[2]
SERVE_SH = str(ROOT_DIR / "scripts" / "macflash_serve.sh")
LOG_DIR = Path(os.environ.get("MACFLASH_LOG_DIR", str(ROOT_DIR / "var" / "repro_logs")))
LOG_DIR.mkdir(parents=True, exist_ok=True)
PROMPT_FILE = LOG_DIR / "prompt_18k_mixed.txt"
SERVER_LOG = LOG_DIR / "p8_server_e2e.log"

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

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

def get_rusage(pid):
    ri = RUsageInfoV4()
    if libc.proc_pid_rusage(pid, 4, ctypes.byref(ri)) == 0:
        return (
            ri.ri_phys_footprint / (1024**3),
            ri.ri_lifetime_max_phys_footprint / (1024**3),
            ri.ri_resident_size / (1024**3),
            ri.ri_diskio_bytesread / (1024**3),
        )
    return (0.0, 0.0, 0.0, 0.0)

def get_swap_mib():
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([\d.]+)([MG])", out)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val

def chat_req(messages, max_tokens=160):
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    return data, dt

def main():
    swap0 = get_swap_mib()
    env = os.environ.copy()
    env["MACFLASH_PORT"] = str(PORT)
    env["MACFLASH_MTP"] = "1"

    log_f = open(SERVER_LOG, "w")
    t_start = time.monotonic()
    proc = subprocess.Popen(["bash", SERVE_SH, "256k"], env=env, stdout=log_f, stderr=subprocess.STDOUT)

    try:
        ready = False
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        if not ready:
            raise RuntimeError("llama-server failed to become healthy in 30s")
        t_boot = time.monotonic() - t_start
        phys, peak_phys, rss, rd = get_rusage(proc.pid)
        print(f"[BOOT] ready in {t_boot:.2f}s | phys={phys:.2f} GiB | peak_phys={peak_phys:.2f} GiB | dSwap=+{max(0.0, get_swap_mib()-swap0):.1f} MiB", flush=True)

        doc = PROMPT_FILE.read_text(encoding="utf-8")
        # Turn 1: Cold 26K prompt -> exercises Patch 8 Layer-First + MTP-3 h_nextn_dev
        msgs1 = [{"role": "user", "content": doc}]
        d1, wall1 = chat_req(msgs1, max_tokens=160)
        tim1 = d1.get("timings", {})
        msg1 = d1["choices"][0]["message"]
        txt1 = (msg1.get("content") or "") + " " + (msg1.get("reasoning_content") or "")
        n1 = ("P7-ALPHA-5104" in txt1) and ("P7-OMEGA-8372" in txt1)
        phys, peak_phys, rss, rd1 = get_rusage(proc.pid)
        dswap1 = max(0.0, get_swap_mib() - swap0)
        print(
            f"[TURN1_COLD] wall={wall1:.2f}s | prompt_n={tim1.get('prompt_n')} | cached_n={tim1.get('cache_n')} | "
            f"pp={tim1.get('prompt_per_second', 0):.2f} tok/s | tg={tim1.get('predicted_per_second', 0):.2f} tok/s | "
            f"peak_phys={peak_phys:.2f} GiB | disk_rd={rd1:.2f} GiB | dSwap=+{dswap1:.1f} MiB | needles={n1}",
            flush=True,
        )
        print(f"  reply1: {(msg1.get('content') or '')[:220]!r}", flush=True)

        # Turn 2: Multi-turn follow-up (Prefix Cache hit + pos_start % 4 != 0 + MTP-3!)
        msgs2 = [
            {"role": "user", "content": doc},
            {"role": "assistant", "content": msg1.get("content") or "START_TOKEN = P7-ALPHA-5104, END_TOKEN = P7-OMEGA-8372."},
            {"role": "user", "content": "Confirm the two codes again in JSON format with keys start_token and end_token only."},
        ]
        d2, wall2 = chat_req(msgs2, max_tokens=120)
        tim2 = d2.get("timings", {})
        msg2 = d2["choices"][0]["message"]
        txt2 = (msg2.get("content") or "") + " " + (msg2.get("reasoning_content") or "")
        n2 = ("P7-ALPHA-5104" in txt2) and ("P7-OMEGA-8372" in txt2)
        phys, peak_phys, rss, rd2 = get_rusage(proc.pid)
        dswap2 = max(0.0, get_swap_mib() - swap0)
        print(
            f"[TURN2_PREFIX_HIT] wall={wall2:.2f}s | prompt_n={tim2.get('prompt_n')} | cached_n={tim2.get('cache_n')} | "
            f"pp={tim2.get('prompt_per_second', 0):.2f} tok/s | tg={tim2.get('predicted_per_second', 0):.2f} tok/s | "
            f"peak_phys={peak_phys:.2f} GiB | disk_rd_delta={rd2-rd1:.2f} GiB | dSwap=+{dswap2:.1f} MiB | needles={n2}",
            flush=True,
        )
        print(f"  reply2: {(msg2.get('content') or '')[:220]!r}", flush=True)

        assert n1, "Turn 1 missed needles!"
        assert n2, "Turn 2 missed needles!"
        assert (tim2.get("cache_n") or 0) > 25000, f"Prefix cache did not hit! cache_n={tim2.get('cache_n')}"
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()

    print("\n=== SERVER LOG HIGHLIGHTS ===")
    for line in SERVER_LOG.read_text(errors="replace").splitlines():
        if any(k in line for k in [
            "macflash_serve", "macflash layer-first", "h_nextn buffer", "MTL0 (Apple",
            "llama_moe_cache:", "speculative", "draft-mtp", "OOM", "error", "ERROR", "ASSERT"
        ]):
            print("  " + line)

if __name__ == "__main__":
    main()
