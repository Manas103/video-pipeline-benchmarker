"""Statistics for a vector of latency samples.

Percentile implementation is intentionally hand-rolled (nearest-rank) rather
than ``numpy.percentile``; it makes the regression-table semantics easier to
explain in PRs ("p95 is the smallest sample that has >=95% of samples below
or equal to it") and removes a subtle source of cross-platform jitter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from typing import Iterable, Sequence


@dataclass
class LatencyStats:
    """Summary statistics for a vector of latency samples (units: ms)."""

    count: int
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float

    def to_dict(self) -> dict:
        return asdict(self)


def percentile(samples: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile.

    Args:
        samples: non-empty sequence of numeric samples.
        pct: percentile in (0, 100].

    Raises:
        ValueError: on empty input or out-of-range percentile.
    """
    if not samples:
        raise ValueError("percentile requires at least one sample")
    if not (0 < pct <= 100):
        raise ValueError(f"percentile must be in (0, 100], got {pct}")
    ordered = sorted(samples)
    # nearest-rank: rank = ceil(pct/100 * N); index = rank - 1
    rank = ceil((pct / 100.0) * len(ordered))
    rank = max(1, min(rank, len(ordered)))
    return float(ordered[rank - 1])


def _mean(samples: Sequence[float]) -> float:
    return sum(samples) / len(samples)


def _stddev(samples: Sequence[float]) -> float:
    """Sample standard deviation (Bessel-corrected). Returns 0.0 for N<2."""
    n = len(samples)
    if n < 2:
        return 0.0
    m = _mean(samples)
    sq = sum((x - m) ** 2 for x in samples)
    return (sq / (n - 1)) ** 0.5


def summarize_latencies(samples: Iterable[float]) -> LatencyStats:
    """Compute mean / std / p50 / p95 / p99 / min / max for a sample vector.

    Args:
        samples: iterable of latencies in milliseconds.

    Returns:
        ``LatencyStats`` populated from the samples.

    Raises:
        ValueError: if ``samples`` is empty.
    """
    s = list(samples)
    if not s:
        raise ValueError("cannot summarize an empty sample vector")
    return LatencyStats(
        count=len(s),
        mean_ms=_mean(s),
        std_ms=_stddev(s),
        p50_ms=percentile(s, 50),
        p95_ms=percentile(s, 95),
        p99_ms=percentile(s, 99),
        min_ms=min(s),
        max_ms=max(s),
    )


def discard_warmup(samples: Sequence[float], warmup: int) -> list[float]:
    """Drop the first ``warmup`` samples; raise if nothing remains.

    The harness defaults to ``warmup=2``; that's enough to let the Python
    allocator and any first-iteration JIT settle on the pipelines we ship.
    For pipelines with heavier startup (e.g. ONNX session compile on first
    inference) callers can bump this from the CLI.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if warmup >= len(samples):
        raise ValueError(
            f"warmup={warmup} would discard all {len(samples)} samples; "
            f"pick fewer warmup iterations or run more iterations"
        )
    return list(samples[warmup:])
