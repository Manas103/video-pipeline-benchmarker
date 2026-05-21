"""The benchmark loop.

Two timing primitives are supported:

* CPU path: ``time.perf_counter_ns()`` -- monotonic, ns resolution on Linux,
  100ns resolution on Windows; perfectly fine for sub-second pipelines.
* CUDA path: ``torch.cuda.Event(enable_timing=True)`` with explicit
  ``synchronize()`` calls bracketing the measurement.

Variance bands come from the warmup-discarded sample vector; see ``stats``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

from .memory import MemorySample, cuda_available, reset_cuda_peak, sample_memory
from .pipelines import Pipeline, make_synthetic_batch
from .stats import LatencyStats, discard_warmup, summarize_latencies


@dataclass
class BenchmarkResult:
    """One ``(pipeline, batch_size)`` benchmark cell."""

    pipeline: str
    batch_size: int
    device: str
    iterations: int
    warmup: int
    latency: LatencyStats
    peak_rss_bytes: int
    peak_cuda_bytes: Optional[int]
    throughput_fps: float
    skipped: bool = False
    skip_reason: Optional[str] = None
    raw_latencies_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["latency"] = self.latency.to_dict()
        return d


def _time_one_iteration_cpu(pipeline: Pipeline, batch: list) -> float:
    """Time a single batch on CPU and return latency in milliseconds."""
    t0 = time.perf_counter_ns()
    pipeline.run_batch(batch)
    t1 = time.perf_counter_ns()
    return (t1 - t0) / 1_000_000.0


def _time_one_iteration_cuda(pipeline: Pipeline, batch: list) -> float:  # pragma: no cover
    """Time a single batch on CUDA and return latency in milliseconds.

    The synchronize bookends are not optional: without them the timer
    measures only the *enqueue* cost, not the actual kernel time, and
    p95/p99 readings become meaningless.
    """
    import torch  # type: ignore[import-not-found]

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start_evt.record()
    pipeline.run_batch(batch)
    end_evt.record()
    torch.cuda.synchronize()
    return float(start_evt.elapsed_time(end_evt))  # ms


def run_benchmark(
    pipeline: Pipeline,
    batch_size: int,
    iterations: int = 12,
    warmup: int = 2,
    device: str = "cpu",
    seed_base: int = 0,
    frames_factory=None,
) -> BenchmarkResult:
    """Run ``iterations`` iterations of ``pipeline`` at ``batch_size`` on ``device``.

    Args:
        pipeline: a ``Pipeline`` instance.
        batch_size: frames per iteration.
        iterations: total iterations, including warmup. Must satisfy
            ``iterations > warmup``.
        warmup: leading iterations to discard from the latency stats.
        device: ``"cpu"`` or ``"cuda"``. ``"cuda"`` raises ``RuntimeError``
            if torch / CUDA aren't available.
        seed_base: passed through to the synthetic-batch builder so callers
            can decorrelate frames across batch sizes.
        frames_factory: optional callable ``(batch_size, seed_base) -> list``
            to override the default synthetic-batch builder. Used by tests
            to inject identical inputs without going through the
            ``make_synthetic_batch`` codepath.

    Returns:
        A ``BenchmarkResult`` with warmup-discarded latency stats, peak
        memory, and throughput.

    Raises:
        ValueError: on bad ``iterations``/``warmup`` config.
        RuntimeError: when ``device="cuda"`` but CUDA isn't reachable.
    """
    if iterations <= 0:
        raise ValueError(f"iterations must be >= 1, got {iterations}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if warmup >= iterations:
        raise ValueError(
            f"warmup={warmup} would discard all {iterations} iterations; "
            f"reduce warmup or raise iterations"
        )
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    if device == "cuda" and not cuda_available():
        raise RuntimeError("device='cuda' requested but torch.cuda is not available")

    factory = frames_factory or make_synthetic_batch
    batch = factory(batch_size, seed_base)

    if device == "cuda":  # pragma: no cover - exercised on CUDA hosts
        reset_cuda_peak()
        timer = _time_one_iteration_cuda
    else:
        timer = _time_one_iteration_cpu

    latencies_ms: list[float] = []
    mem_samples: list[MemorySample] = []
    for _ in range(iterations):
        latencies_ms.append(timer(pipeline, batch))
        mem_samples.append(sample_memory())

    kept = discard_warmup(latencies_ms, warmup)
    kept_mem = mem_samples[warmup:]
    latency_stats = summarize_latencies(kept)
    peak_rss = max(m.rss_bytes for m in kept_mem)
    peak_cuda = None
    cuda_samples = [m.cuda_peak_bytes for m in kept_mem if m.cuda_peak_bytes is not None]
    if cuda_samples:
        peak_cuda = max(cuda_samples)

    # Throughput from the mean kept latency: FPS = batch_size / (mean_ms / 1000).
    throughput_fps = (batch_size * 1000.0) / latency_stats.mean_ms if latency_stats.mean_ms else 0.0

    return BenchmarkResult(
        pipeline=pipeline.name,
        batch_size=batch_size,
        device=device,
        iterations=iterations,
        warmup=warmup,
        latency=latency_stats,
        peak_rss_bytes=peak_rss,
        peak_cuda_bytes=peak_cuda,
        throughput_fps=throughput_fps,
        raw_latencies_ms=kept,
    )


def sweep_batches(
    pipeline_factory,
    batch_sizes: Sequence[int],
    iterations: int = 12,
    warmup: int = 2,
    device: str = "cpu",
) -> list[BenchmarkResult]:
    """Run ``run_benchmark`` across a list of batch sizes.

    A *fresh pipeline* is constructed per batch size via ``pipeline_factory``.
    That isolates allocator-state effects so a later batch size can't get
    a free ride off an earlier one's warm caches. See README "where the
    harness over-reports perf" for the rationale.

    A batch size that raises ``MemoryError`` or ``RuntimeError`` (CUDA OOM is
    a ``RuntimeError`` in torch) is recorded as a skipped cell with the
    exception message preserved in ``skip_reason``, so the sweep can keep
    going. Any other exception type propagates.
    """
    results: list[BenchmarkResult] = []
    for bs in batch_sizes:
        pipeline = pipeline_factory()
        try:
            results.append(
                run_benchmark(
                    pipeline=pipeline,
                    batch_size=bs,
                    iterations=iterations,
                    warmup=warmup,
                    device=device,
                )
            )
        except (MemoryError, RuntimeError) as e:
            results.append(
                BenchmarkResult(
                    pipeline=pipeline.name,
                    batch_size=bs,
                    device=device,
                    iterations=iterations,
                    warmup=warmup,
                    latency=LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    peak_rss_bytes=0,
                    peak_cuda_bytes=None,
                    throughput_fps=0.0,
                    skipped=True,
                    skip_reason=str(e),
                )
            )
    return results
