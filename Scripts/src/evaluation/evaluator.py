"""Timing and memory measurement, kept away from the inference code.

The pipeline is used only through schemas.common.AnomalyPipeline, so measuring
never depends on which model is behind it.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time

import numpy as np
import torch


class _ProcTaskInfo(ctypes.Structure):
    """Leading fields of macOS `struct proc_taskinfo`; the rest is padding."""

    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("rest", ctypes.c_uint8 * 80),
    ]


_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib") if sys.platform == "darwin" else None


def _rss_mb() -> float:
    if _LIBPROC is not None:
        info = _ProcTaskInfo()
        size = ctypes.sizeof(info)
        # 4 is PROC_PIDTASKINFO. A library call, not `ps`, so that sampling
        # every 20 ms does not disturb the timing it runs next to.
        got = _LIBPROC.proc_pidinfo(
            os.getpid(), 4, ctypes.c_uint64(0), ctypes.byref(info), size
        )
        return info.resident_size / 1024.0 / 1024.0 if got == size else float("nan")
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return float("nan")


class PeakRSS:
    """Samples resident set size while a block of work runs."""

    def __init__(self, interval_s: float = 0.02):
        self.interval_s = interval_s
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, _rss_mb())
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakRSS":
        self.peak_mb = _rss_mb()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.peak_mb = max(self.peak_mb, _rss_mb())


def set_threads(n: int) -> int:
    torch.set_num_threads(n)
    return torch.get_num_threads()


def time_inference(
    pipeline, image, repeats: int = 5, warmup: int = 1
) -> dict[str, float]:
    """Per-image latency over `repeats` runs after `warmup` discarded runs."""
    for _ in range(max(0, warmup)):
        pipeline.score(image)
    samples = []
    with PeakRSS() as peak:
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            pipeline.score(image)
            samples.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "repeats": float(len(arr)),
        "peak_rss_mb": float(peak.peak_mb),
        "torch_threads": float(torch.get_num_threads()),
    }
