"""Tests for the JSON / markdown serialiser."""

import json

import pytest

from video_pipeline_benchmarker.report import (
    RunMetadata,
    to_json,
    to_markdown,
    write_json,
    write_markdown,
)
from video_pipeline_benchmarker.runner import run_benchmark
from video_pipeline_benchmarker.pipelines import FilterChainPipeline
from video_pipeline_benchmarker.stats import LatencyStats
from video_pipeline_benchmarker.runner import BenchmarkResult


def _result(bs=1, skipped=False):
    if skipped:
        return BenchmarkResult(
            pipeline="filter-chain",
            batch_size=bs,
            device="cpu",
            iterations=10,
            warmup=2,
            latency=LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            peak_rss_bytes=0,
            peak_cuda_bytes=None,
            throughput_fps=0.0,
            skipped=True,
            skip_reason="synthetic skip",
        )
    return run_benchmark(
        pipeline=FilterChainPipeline(),
        batch_size=bs,
        iterations=5,
        warmup=1,
    )


def test_to_json_is_parseable_and_has_expected_top_level_keys():
    metadata = RunMetadata()
    encoded = to_json([_result()], metadata)
    parsed = json.loads(encoded)
    assert set(parsed) == {"metadata", "results"}
    assert "harness_version" in parsed["metadata"]


def test_to_json_serialises_skipped_cells():
    metadata = RunMetadata()
    encoded = to_json([_result(skipped=True)], metadata)
    parsed = json.loads(encoded)
    assert parsed["results"][0]["skipped"] is True
    assert parsed["results"][0]["skip_reason"] == "synthetic skip"


def test_to_markdown_contains_header_and_one_row_per_result():
    metadata = RunMetadata()
    md = to_markdown([_result(bs=1), _result(bs=2)], metadata)
    assert "# Benchmark report" in md
    # The data rows mention each batch size once.
    assert "| 1 |" in md
    assert "| 2 |" in md


def test_to_markdown_marks_skipped_cells_with_dashes():
    metadata = RunMetadata()
    md = to_markdown([_result(skipped=True)], metadata)
    assert "Skipped cells" in md
    assert "synthetic skip" in md


def test_to_markdown_includes_cold_start_when_set():
    metadata = RunMetadata(cold_start_ms=42.5)
    md = to_markdown([_result()], metadata)
    assert "Cold start" in md
    assert "42.5" in md


def test_write_json_creates_parent_dirs(tmp_path):
    metadata = RunMetadata()
    target = tmp_path / "nested" / "dirs" / "run.json"
    write_json([_result()], metadata, target)
    assert target.exists()
    json.loads(target.read_text(encoding="utf-8"))  # valid


def test_write_markdown_creates_parent_dirs(tmp_path):
    metadata = RunMetadata()
    target = tmp_path / "nested" / "run.md"
    write_markdown([_result()], metadata, target)
    content = target.read_text(encoding="utf-8")
    assert "# Benchmark report" in content
