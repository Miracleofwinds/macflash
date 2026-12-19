"""Apple Silicon hardware probing & live XNU memory/swap telemetry (zero dependencies)."""

from __future__ import annotations

import ctypes
import platform
import re
import subprocess
import sys
from dataclasses import dataclass

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
RUSAGE_INFO_V4 = 4


class _RUsageInfoV4(ctypes.Structure):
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


_LIBSYSTEM = None
if sys.platform == "darwin":
    try:
        _LIBSYSTEM = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _LIBSYSTEM.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _LIBSYSTEM.proc_pid_rusage.restype = ctypes.c_int
    except Exception:
        _LIBSYSTEM = None


@dataclass
class HardwareInfo:
    chip: str
    macos_version: str
    ram_bytes: int
    metal_rec_bytes: int
    metal_probed: bool
    swap_used_mib: float
    vm_pressure_level: int = 1  # 1=normal, 2=warn, 4=critical
    available_ram_gib: float = -1.0  # Unknown. A measured zero must stay zero.
    os_reserve_gib: float = 0.0

    def __post_init__(self) -> None:
        if self.os_reserve_gib <= 0.0:
            self.os_reserve_gib = compute_os_reserve_gib(self.ram_gib)
        if self.available_ram_gib < 0.0:
            self.available_ram_gib = round(self.ram_gib * 0.82, 2)

    @property
    def usable_ram_gib(self) -> float:
        return max(0.0, self.available_ram_gib - self.os_reserve_gib)

    @property
    def ram_gib(self) -> float:
        return self.ram_bytes / GIB

    @property
    def metal_rec_mib(self) -> float:
        return self.metal_rec_bytes / MIB


def compute_os_reserve_gib(ram_gib: float) -> float:
    """Hard OS mandatory reserve floor (protects macOS kernel & WindowServer from swap death)."""
    if ram_gib <= 16.5:
        return 3.25
    if ram_gib <= 24.5:
        return 4.0
    if ram_gib <= 36.5:
        return 4.5
    return 5.5


def parse_vm_stat_available_bytes(vm_stat_text: str) -> int:
    """Parse macOS `vm_stat` output into immediately available + reclaimable physical bytes."""
    m_pg = re.search(r"page size of\s+(\d+)\s+bytes", vm_stat_text)
    page_sz = int(m_pg.group(1)) if m_pg else 16384
    reclaimable_keys = (
        "Pages free",
        "Pages inactive",
        "Pages speculative",
        "Pages purgeable",
    )
    pages = 0
    for key in reclaimable_keys:
        m = re.search(rf"^{re.escape(key)}:\s+(\d+)\.", vm_stat_text, flags=re.MULTILINE)
        if m:
            pages += int(m.group(1))
    return pages * page_sz


def get_available_ram_gib(fallback_ram_gib: float = 16.0) -> float:
    """Query live macOS free + inactive + speculative + purgeable RAM in GiB."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL)
            avail_b = parse_vm_stat_available_bytes(out)
            if avail_b > 0 or re.search(r"^Pages free:\s+0\.", out, re.MULTILINE):
                return round(avail_b / GIB, 2)
        except Exception:
            pass
    return round(fallback_ram_gib * 0.72, 2)


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def get_swap_used_mib() -> float:
    sw_str = _sysctl("vm.swapusage")
    if sw_str:
        m = re.search(r"used\s*=\s*([0-9.]+)M", sw_str)
        if m:
            return float(m.group(1))
    return 0.0


def get_vm_pressure_level() -> int:
    val = _sysctl("kern.memorystatus_vm_pressure_level")
    if val and val.isdigit():
        return int(val)
    return 1


def get_pid_phys_footprint_bytes(pid: int) -> int:
    """Return exact XNU phys_footprint bytes for `pid`, falling back to ps RSS."""
    if _LIBSYSTEM is not None and pid > 0:
        info = _RUsageInfoV4()
        rc = _LIBSYSTEM.proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info))
        if rc == 0 and info.ri_phys_footprint > 0:
            return int(info.ri_phys_footprint)
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if out.isdigit():
            return int(out) * 1024
    except Exception:
        pass
    return 0


def probe_hardware(ram_gib_override: float | None = None) -> HardwareInfo:
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "Unknown CPU"
    macos_ver = platform.mac_ver()[0] or platform.platform()

    if ram_gib_override is not None:
        ram_bytes = int(round(ram_gib_override * GIB))
        ratio = 0.74 if ram_gib_override <= 24.5 else (0.75 if ram_gib_override <= 96.5 else 0.80)
        return HardwareInfo(
            chip=f"{chip} (simulated {ram_gib_override:.0f} GiB)",
            macos_version=macos_ver,
            ram_bytes=ram_bytes,
            metal_rec_bytes=int(ram_bytes * ratio),
            metal_probed=False,
            swap_used_mib=0.0,
            vm_pressure_level=1,
            available_ram_gib=round(ram_gib_override * 0.82, 2),
            os_reserve_gib=compute_os_reserve_gib(ram_gib_override),
        )

    mem_str = _sysctl("hw.memsize")
    ram_bytes = int(mem_str) if mem_str and mem_str.isdigit() else 16 * GIB
    swap_used = get_swap_used_mib()
    vm_pressure = get_vm_pressure_level()

    metal_rec = 0
    metal_probed = False
    if sys.platform == "darwin":
        try:
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
            metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
            dev = metal.MTLCreateSystemDefaultDevice()
            if dev:
                objc.sel_registerName.restype = ctypes.c_void_p
                objc.sel_registerName.argtypes = [ctypes.c_char_p]
                sel = objc.sel_registerName(b"recommendedMaxWorkingSetSize")
                msg_send = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
                    ("objc_msgSend", objc)
                )
                val = int(msg_send(dev, sel))
                if val > 512 * MIB:
                    metal_rec = val
                    metal_probed = True
        except Exception:
            pass

    if metal_rec == 0:
        wired_mb = _sysctl("iogpu.wired_limit_mb")
        if wired_mb and wired_mb.isdigit() and int(wired_mb) > 512:
            metal_rec = int(wired_mb) * MIB
        else:
            ratio = 0.74 if ram_bytes <= 25 * GIB else (0.75 if ram_bytes <= 97 * GIB else 0.80)
            metal_rec = int(ram_bytes * ratio)

    ram_gib_val = ram_bytes / GIB
    avail_gib = get_available_ram_gib(ram_gib_val)

    return HardwareInfo(
        chip=chip,
        macos_version=macos_ver,
        ram_bytes=ram_bytes,
        metal_rec_bytes=metal_rec,
        metal_probed=metal_probed,
        swap_used_mib=swap_used,
        vm_pressure_level=vm_pressure,
        available_ram_gib=avail_gib,
        os_reserve_gib=compute_os_reserve_gib(ram_gib_val),
    )
