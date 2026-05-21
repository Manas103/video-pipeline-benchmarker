"""Latency / memory / throughput benchmarks for video-adjacent CV pipelines."""

from .stats import LatencyStats, summarize_latencies
from .runner import BenchmarkResult, run_benchmark
from .pipelines import get_pipeline, list_pipelines

__all__ = [
    "LatencyStats",
    "BenchmarkResult",
    "summarize_latencies",
    "run_benchmark",
    "get_pipeline",
    "list_pipelines",
]

__version__ = "0.1.0"
