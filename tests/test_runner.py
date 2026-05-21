"""Tests for the benchmark runner: warmup discarding, batch sweep, error paths."""

import pytest

from video_pipeline_benchmarker.pipelines import FilterChainPipeline, Pipeline
from video_pipeline_benchmarker.runner import run_benchmark, sweep_batches


class _RecordingPipeline(Pipeline):
    """Pipeline that records how many times ``run_batch`` was called."""

    name = "recording"

    def __init__(self):
        self.calls = 0

    def run_batch(self, frames):
        self.calls += 1
        return list(frames)


class _OomPipeline(Pipeline):
    """Raises MemoryError on every call -- exercises the skip path."""

    name = "oom"

    def run_batch(self, frames):
        raise MemoryError("synthetic OOM")


def _trivial_batch(batch_size, seed_base):
    return [object() for _ in range(batch_size)]


def test_run_benchmark_records_full_iteration_count():
    pipeline = _RecordingPipeline()
    result = run_benchmark(
        pipeline=pipeline,
        batch_size=2,
        iterations=5,
        warmup=1,
        frames_factory=_trivial_batch,
    )
    # iterations=5 calls regardless of warmup -- warmup is a stats-side concept.
    assert pipeline.calls == 5
    # warmup-discarded stats reflect 4 samples.
    assert result.latency.count == 4
    assert len(result.raw_latencies_ms) == 4


def test_run_benchmark_throughput_matches_batch_size_over_mean_latency():
    pipeline = FilterChainPipeline()
    r = run_benchmark(pipeline=pipeline, batch_size=2, iterations=5, warmup=1)
    expected = (2 * 1000.0) / r.latency.mean_ms
    assert r.throughput_fps == pytest.approx(expected, rel=1e-9)


def test_run_benchmark_rejects_warmup_ge_iterations():
    with pytest.raises(ValueError):
        run_benchmark(
            pipeline=_RecordingPipeline(),
            batch_size=1,
            iterations=3,
            warmup=3,
            frames_factory=_trivial_batch,
        )


def test_run_benchmark_rejects_zero_iterations():
    with pytest.raises(ValueError):
        run_benchmark(
            pipeline=_RecordingPipeline(),
            batch_size=1,
            iterations=0,
            frames_factory=_trivial_batch,
        )


def test_run_benchmark_rejects_negative_warmup():
    with pytest.raises(ValueError):
        run_benchmark(
            pipeline=_RecordingPipeline(),
            batch_size=1,
            iterations=3,
            warmup=-1,
            frames_factory=_trivial_batch,
        )


def test_run_benchmark_rejects_unknown_device():
    with pytest.raises(ValueError):
        run_benchmark(
            pipeline=_RecordingPipeline(),
            batch_size=1,
            iterations=3,
            device="tpu",
            frames_factory=_trivial_batch,
        )


def test_run_benchmark_cuda_unavailable_raises_runtimeerror():
    # CUDA is not present on the harness CI host; the runner must refuse cleanly.
    with pytest.raises(RuntimeError):
        run_benchmark(
            pipeline=_RecordingPipeline(),
            batch_size=1,
            iterations=3,
            device="cuda",
            frames_factory=_trivial_batch,
        )


def test_run_benchmark_result_to_dict_is_json_serialisable():
    import json

    r = run_benchmark(
        pipeline=FilterChainPipeline(),
        batch_size=1,
        iterations=4,
        warmup=1,
    )
    encoded = json.dumps(r.to_dict())
    assert "latency" in encoded
    assert "throughput_fps" in encoded


def test_sweep_batches_runs_one_cell_per_size():
    results = sweep_batches(
        pipeline_factory=FilterChainPipeline,
        batch_sizes=[1, 2],
        iterations=4,
        warmup=1,
    )
    assert len(results) == 2
    assert {r.batch_size for r in results} == {1, 2}
    assert all(not r.skipped for r in results)


def test_sweep_batches_records_skip_on_memoryerror():
    results = sweep_batches(
        pipeline_factory=_OomPipeline,
        batch_sizes=[1, 4],
        iterations=4,
        warmup=1,
    )
    assert all(r.skipped for r in results)
    assert all("OOM" in (r.skip_reason or "") for r in results)


def test_sweep_batches_uses_fresh_pipeline_per_size():
    # Each call to ``pipeline_factory`` must yield a distinct instance, so
    # allocator state can't leak between batch sizes.
    created: list[_RecordingPipeline] = []

    def factory():
        p = _RecordingPipeline()
        created.append(p)
        return p

    sweep_batches(
        pipeline_factory=factory,
        batch_sizes=[1, 2],
        iterations=3,
        warmup=1,
    )
    assert len(created) == 2
    assert created[0] is not created[1]
