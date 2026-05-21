"""Process and (optional) CUDA memory probes.

The CPU side is psutil-only; the CUDA side is gated on torch being importable
*and* CUDA being available. The CUDA path is wrapped in a helper that the
runner calls once per iteration so its absence collapses to ``None`` without
the runner caring.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import psutil


@dataclass
class MemorySample:
    """Snapshot of memory usage at the moment an iteration ends.

    All bytes. ``cuda_peak_bytes`` is ``None`` when the CUDA path is inactive.
    """

    rss_bytes: int
    cuda_peak_bytes: Optional[int]


def current_rss_bytes() -> int:
    """Resident-set-size of the current process in bytes."""
    return int(psutil.Process(os.getpid()).memory_info().rss)


def cuda_available() -> bool:
    """Return True if the torch CUDA path is reachable.

    The import itself is the expensive part, so we cache the answer for the
    lifetime of the process. Tests can clear ``_cuda_cache`` to force re-eval.
    """
    if "result" in _cuda_cache:
        return _cuda_cache["result"]
    try:
        import torch  # type: ignore[import-not-found]

        result = bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - exercised on non-CUDA hosts
        result = False
    _cuda_cache["result"] = result
    return result


_cuda_cache: dict[str, bool] = {}


def reset_cuda_peak() -> None:
    """Reset the torch CUDA peak-memory counter; no-op when CUDA is absent."""
    if not cuda_available():
        return
    import torch  # type: ignore[import-not-found]  # pragma: no cover

    torch.cuda.reset_peak_memory_stats()  # pragma: no cover


def read_cuda_peak() -> Optional[int]:
    """Read the torch CUDA peak-memory counter; ``None`` when CUDA is absent.

    The harness calls ``reset_cuda_peak`` before each iteration and reads here
    after ``torch.cuda.synchronize()`` to capture the iteration's true peak,
    not a cumulative value across the run.
    """
    if not cuda_available():
        return None
    import torch  # type: ignore[import-not-found]  # pragma: no cover

    return int(torch.cuda.max_memory_allocated())  # pragma: no cover


def sample_memory() -> MemorySample:
    """Take a memory snapshot for the current iteration."""
    return MemorySample(rss_bytes=current_rss_bytes(), cuda_peak_bytes=read_cuda_peak())
