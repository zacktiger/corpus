"""Memory checks so long runs stop cleanly, with their progress saved, before the machine runs out.

No dependencies: Windows uses GlobalMemoryStatusEx / GetProcessMemoryInfo through ctypes, Linux
reads /proc. Other platforms report None and the guard does nothing.
"""

from __future__ import annotations

import ctypes
import os
import sys

GB = 1024**3


class MemoryLow(RuntimeError):
    """Raised by guard() when free memory falls below the floor. Progress is saved before raising."""


def available() -> dict | None:
    """Available physical memory and remaining commit (RAM + page file), in bytes."""
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        s = MEMORYSTATUSEX()
        s.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return None
        return {"phys": s.ullAvailPhys, "commit": s.ullAvailPageFile, "total": s.ullTotalPhys}
    if os.path.exists("/proc/meminfo"):
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
        avail = info.get("MemAvailable", info.get("MemFree", 0))
        commit = info.get("CommitLimit", 0) - info.get("Committed_AS", 0)
        return {"phys": avail, "commit": commit if commit > 0 else avail, "total": info.get("MemTotal", 0)}
    return None


def peak_rss() -> int | None:
    """Peak working set of this process, in bytes."""
    if sys.platform == "win32":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return int(max(c.PeakWorkingSetSize, c.PeakPagefileUsage))
        return None
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except Exception:
        return None


# Stop when either free physical memory or remaining commit drops below this. Overridable with
# CORPUS_MIN_FREE_GB. 1.5 GB leaves room for the OS and other apps (a judgement call, not measured).
def floor_bytes() -> int:
    return int(float(os.environ.get("CORPUS_MIN_FREE_GB", "1.5")) * GB)


def guard(where: str = "") -> None:
    a = available()
    if a is None:
        return
    low = min(a["phys"], a["commit"])
    if low < floor_bytes():
        raise MemoryLow(
            f"stopping{(' during ' + where) if where else ''}: only {a['phys'] / GB:.1f} GB RAM and "
            f"{a['commit'] / GB:.1f} GB commit available (floor {floor_bytes() / GB:.1f} GB). Progress is "
            f"saved; close other programs and run the same command again to resume."
        )


def describe() -> str:
    a = available()
    if a is None:
        return "memory: unknown on this platform"
    return f"memory: {a['phys'] / GB:.1f} GB RAM free of {a['total'] / GB:.1f} GB, {a['commit'] / GB:.1f} GB commit left"
