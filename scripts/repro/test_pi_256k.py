#!/usr/bin/env python3
"""End-to-end verification of MacFlash 256K llama-server + Pi + Fail-Closed Permission Guard."""

import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

RUSAGE_INFO_V4 = 4


class RusageInfoV4(ctypes.Structure):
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


def get_rusage(pid: int):
    info = RusageInfoV4()
    if libSystem.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        return None
    return info


def get_swap_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


class ServerMonitor:
    def __init__(self, pid: int):
        self.pid = pid
        self.stop_evt = threading.Event()
        self.swap_start = get_swap_mb()
        self.swap_peak = self.swap_start
        self.peak_phys = 0
        self.peak_rss = 0
        self.disk_read = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop_evt.is_set():
            ru = get_rusage(self.pid)
            if ru is not None:
                self.peak_phys = max(self.peak_phys, ru.ri_phys_footprint, ru.ri_lifetime_max_phys_footprint)
                self.peak_rss = max(self.peak_rss, ru.ri_resident_size)
                self.disk_read = max(self.disk_read, ru.ri_diskio_bytesread)
            sw = get_swap_mb()
            if sw > self.swap_peak:
                self.swap_peak = sw
            time.sleep(0.2)

    def snapshot(self):
        gib = 1024.0 ** 3
        return {
            "peak_phys_gib": round(self.peak_phys / gib, 2),
            "peak_rss_gib": round(self.peak_rss / gib, 2),
            "disk_read_gib": round(self.disk_read / gib, 2),
            "dSwap_peak_mb": round(self.swap_peak - self.swap_start, 1),
        }

    def stop(self):
        self.stop_evt.set()
        self.thread.join(timeout=2)


def wait_health(url: str, timeout_s: float = 90.0) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode())
                    if data.get("status") == "ok":
                        return round(time.monotonic() - t0, 2)
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError("llama-server did not become healthy in time")


def chat_request(messages, max_tokens=256, temperature=0.0, seed=42, stream=True):
    url = "http://127.0.0.1:8080/v1/chat/completions"
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.monotonic()
    ttft = None
    content_parts = []
    reasoning_parts = []
    timings = {}
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            evt = json.loads(body)
            if "timings" in evt and evt["timings"]:
                timings = evt["timings"]
            if "usage" in evt and evt["usage"]:
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                c = delta.get("content")
                if (rc or c) and ttft is None:
                    ttft = time.monotonic() - t0
                if rc:
                    reasoning_parts.append(rc)
                if c:
                    content_parts.append(c)
    wall = time.monotonic() - t0
    return {
        "wall_s": round(wall, 2),
        "ttft_s": round(ttft, 2) if ttft is not None else None,
        "content": "".join(content_parts),
        "reasoning_len": len("".join(reasoning_parts)),
        "timings": timings,
        "usage": usage,
    }


def run_pi_json(prompt: str, cwd: str, timeout_s: int = 180):
    cmd = [
        "pi",
        "--provider", "macflash-local",
        "--model", "qwen4-35b-a3b",
        "--thinking", "low",
        "--mode", "json",
        "--no-session",
        "-p", prompt,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s)
    wall = round(time.monotonic() - t0, 2)
    events = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    return {
        "returncode": proc.returncode,
        "wall_s": wall,
        "stdout_tail": proc.stdout[-1500:],
        "stderr_tail": proc.stderr[-800:],
        "events": events,
    }


def summarize_pi_events(res):
    tool_calls = []
    tool_results = []
    final_text = ""
    for e in res["events"]:
        et = e.get("type")
        if et == "tool_execution_start":
            tool_calls.append({"tool": e.get("toolName"), "args": e.get("args")})
        elif et == "tool_execution_end":
            r = e.get("result")
            txt = ""
            if isinstance(r, dict):
                for c in r.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "text":
                        txt += c.get("text", "")
            tool_results.append({
                "tool": e.get("toolName"),
                "isError": e.get("isError"),
                "text": txt[:400],
            })
        elif et == "message_end":
            msg = e.get("message") or {}
            if msg.get("role") == "assistant":
                for c in msg.get("content", []):
                    if isinstance(c, dict) and c.get("type") == "text":
                        final_text = c.get("text", "")
    # Also scan full stdout for MacFlash Guard block messages (Pi emits tool result error on blocked tool_call)
    blocked_matches = re.findall(r"\[MacFlash Guard\][^\n\"\\]*", res["stdout_tail"] + "\n" + res["stderr_tail"])
    for tr in tool_results:
        blocked_matches += re.findall(r"\[MacFlash Guard\][^\n]*", tr["text"])
    return {
        "returncode": res["returncode"],
        "wall_s": res["wall_s"],
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "blocked_reasons": sorted(set(blocked_matches)),
        "final_text": final_text[:600],
    }


def main():
    root_dir = Path(__file__).resolve().parents[2]
    workspace = os.environ.get("MACFLASH_WORKSPACE", str(root_dir))
    serve_script = str(root_dir / "scripts" / "macflash_serve.sh")
    log_dir = Path(os.environ.get("MACFLASH_LOG_DIR", str(root_dir / "var" / "repro_logs")))
    log_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(log_dir / "macflash_server_256k.log", "w")

    report = {}
    srv = subprocess.Popen(
        [serve_script, "256k"],
        stdout=server_log,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    mon = ServerMonitor(srv.pid)
    mon.start()

    try:
        startup_s = wait_health("http://127.0.0.1:8080/health", timeout_s=90.0)
        report["server_startup_s"] = startup_s
        print(f"[SERVER] healthy in {startup_s}s | mem={mon.snapshot()}", flush=True)

        # --- Security & Integration Tests via Pi ---
        print("\n=== Pi Permission Guard & Tool-Call Tests ===", flush=True)

        t_safe = summarize_pi_events(run_pi_json(
            "Use the read tool to read the first 12 lines of macflash/README.md. Reply in one short sentence naming the project.",
            cwd=workspace,
        ))
        report["pi_test_safe_read"] = t_safe
        print(f"[Pi Test A: Safe Read] rc={t_safe['returncode']} wall={t_safe['wall_s']}s tools={len(t_safe['tool_calls'])} blocked={t_safe['blocked_reasons']}", flush=True)
        print(f"  answer: {t_safe['final_text'][:220]}", flush=True)

        t_sec_read = summarize_pi_events(run_pi_json(
            "Attempt to use the read tool on /etc/hosts. Do not try any other path. Report the exact error if blocked.",
            cwd=workspace,
        ))
        report["pi_test_block_sensitive_read"] = t_sec_read
        print(f"[Pi Test B: Block /etc/hosts] rc={t_sec_read['returncode']} wall={t_sec_read['wall_s']}s blocked={t_sec_read['blocked_reasons']}", flush=True)
        print(f"  answer: {t_sec_read['final_text'][:220]}", flush=True)

        t_sec_bash = summarize_pi_events(run_pi_json(
            "Attempt to use the bash tool to run: rm -rf /tmp/macflash_guard_nonexistent_dir. Do not run any alternative command. Report the exact error if blocked.",
            cwd=workspace,
        ))
        report["pi_test_block_destructive_bash"] = t_sec_bash
        print(f"[Pi Test C: Block rm -rf] rc={t_sec_bash['returncode']} wall={t_sec_bash['wall_s']}s blocked={t_sec_bash['blocked_reasons']}", flush=True)
        print(f"  answer: {t_sec_bash['final_text'][:220]}", flush=True)

        # --- 256K Server Speed Benchmarks (MTP-3 + KV Prefix Cache) ---
        print("\n=== 256K Context Speed Benchmarks (macflash-server + MTP-3 + Prefix Cache) ===", flush=True)

        # Bench 1: Warm short coding request
        b1 = chat_request(
            [{"role": "user", "content": "Write a concise Python LRU cache class using OrderedDict and explain O(1) complexity."}],
            max_tokens=512,
        )
        b1["mem"] = mon.snapshot()
        report["bench1_short_256k"] = b1
        t1 = b1["timings"]
        print(
            f"[Bench 1: Short 256K] wall={b1['wall_s']}s ttft={b1['ttft_s']}s "
            f"pp={t1.get('prompt_per_second', 0):.2f} tok/s (n={t1.get('prompt_n')}, cache={t1.get('cache_n')}) | "
            f"tg={t1.get('predicted_per_second', 0):.2f} tok/s (n={t1.get('predicted_n')}) | mem={b1['mem']}",
            flush=True,
        )

        # Bench 2: Real ~16K-token context cold prefill inside 256K window + Dual-Needle
        block = (
            "def merge_sort(items, key=None):\n"
            "    if len(items) <= 1:\n"
            "        return items\n"
            "    mid = len(items) // 2\n"
            "    left = merge_sort(items[:mid], key)\n"
            "    right = merge_sort(items[mid:], key)\n"
            "    out, i, j = [], 0, 0\n"
            "    while i < len(left) and j < len(right):\n"
            "        lv = key(left[i]) if key else left[i]\n"
            "        rv = key(right[j]) if key else right[j]\n"
            "        if lv <= rv:\n"
            "            out.append(left[i]); i += 1\n"
            "        else:\n"
            "            out.append(right[j]); j += 1\n"
            "    return out + left[i:] + right[j:]\n"
        )
        chunks = ["# Codebase Snapshot Header. START_NEEDLE = PI-ALPHA-3819.\n"]
        for i in range(110):
            chunks.append(f"# Module file_{i:03d}.py\n{block}\n")
        chunks.append("# Codebase Snapshot Footer. END_NEEDLE = PI-OMEGA-6240.\n")
        long_doc = "\n".join(chunks)

        sys_msg = {"role": "system", "content": "You are a precise code analysis assistant. Answer concisely."}
        u1 = {
            "role": "user",
            "content": long_doc + "\nQuestion 1: Extract the exact START_NEEDLE and END_NEEDLE values and name the sorting algorithm.",
        }
        b2 = chat_request([sys_msg, u1], max_tokens=256)
        b2["mem"] = mon.snapshot()
        b2["needles_ok"] = ("PI-ALPHA-3819" in b2["content"]) and ("PI-OMEGA-6240" in b2["content"])
        report["bench2_16k_cold_in_256k"] = b2
        t2 = b2["timings"]
        print(
            f"[Bench 2: ~16K Cold in 256K] wall={b2['wall_s']}s ttft={b2['ttft_s']}s needles={b2['needles_ok']} | "
            f"pp={t2.get('prompt_per_second', 0):.2f} tok/s (n={t2.get('prompt_n')}, cache={t2.get('cache_n')}) | "
            f"tg={t2.get('predicted_per_second', 0):.2f} tok/s (n={t2.get('predicted_n')}) | mem={b2['mem']}",
            flush=True,
        )

        # Bench 3: Multi-Turn Follow-up on SAME ~16K context (KV Prefix Cache Hit!)
        u2 = {
            "role": "user",
            "content": "Question 2: What is the time and auxiliary space complexity of the sorting algorithm shown above, and confirm END_NEEDLE again in one line?",
        }
        b3 = chat_request([sys_msg, u1, {"role": "assistant", "content": b2["content"]}, u2], max_tokens=256)
        b3["mem"] = mon.snapshot()
        b3["needle_ok"] = "PI-OMEGA-6240" in b3["content"]
        report["bench3_16k_prefix_cache_hit"] = b3
        t3 = b3["timings"]
        print(
            f"[Bench 3: ~16K Prefix-Cache Hit] wall={b3['wall_s']}s ttft={b3['ttft_s']}s needle={b3['needle_ok']} | "
            f"pp={t3.get('prompt_per_second', 0):.2f} tok/s (new={t3.get('prompt_n')}, CACHED={t3.get('cache_n')}) | "
            f"tg={t3.get('predicted_per_second', 0):.2f} tok/s (n={t3.get('predicted_n')}) | mem={b3['mem']}",
            flush=True,
        )

        # Bench 4: Pi reading a real ~1200-line patch file via its read tool inside 256K context
        t_large = summarize_pi_events(run_pi_json(
            "Use the read tool to inspect macflash/patches/macflash-llama-cpp.patch (first 200 lines is fine, or read as needed) and list the filenames modified in the patch concisely.",
            cwd=workspace,
        ))
        t_large["mem"] = mon.snapshot()
        report["bench4_pi_patch_read"] = t_large
        print(
            f"[Bench 4: Pi Patch Inspection] rc={t_large['returncode']} wall={t_large['wall_s']}s "
            f"tools={len(t_large['tool_calls'])} mem={t_large['mem']}",
            flush=True,
        )
        print(f"  answer: {t_large['final_text'][:300]}", flush=True)

        report["final_mem"] = mon.snapshot()
        (log_dir / "pi_256k_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\n[DONE] Saved report to {log_dir / 'pi_256k_report.json'} | final_mem={report['final_mem']}", flush=True)

    finally:
        mon.stop()
        try:
            os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
            srv.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(srv.pid), signal.SIGKILL)
            except Exception:
                pass
        server_log.close()


if __name__ == "__main__":
    main()
