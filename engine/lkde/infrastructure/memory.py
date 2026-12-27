"""Lightweight process RSS memory helper (zero external dependencies)."""

from __future__ import annotations

import os
import sys


def get_process_rss_mb() -> float:
    """Return current process resident set size in MiB."""
    if sys.platform == "win32":
        return _win32_rss_mb()
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB.
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(usage / divisor, 2)
    except Exception:
        return 0.0


def _win32_rss_mb() -> float:
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel32.GetCurrentProcess()

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)

        # Prefer K32GetProcessMemoryInfo (kernel32), fall back to psapi.GetProcessMemoryInfo.
        get_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if get_info is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            get_info = psapi.GetProcessMemoryInfo
        get_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        get_info.restype = wintypes.BOOL

        if not get_info(handle, ctypes.byref(counters), counters.cb):
            return 0.0
        return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return 0.0


def get_pid() -> int:
    return os.getpid()
