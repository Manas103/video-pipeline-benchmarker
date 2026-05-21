"""End-to-end tests for the CLI."""

import json
import sys

import pytest

from video_pipeline_benchmarker.cli import main


def test_cli_run_writes_json_and_markdown(tmp_path, monkeypatch):
    out_json = tmp_path / "run.json"
    out_md = tmp_path / "run.md"
    rc = main(
        [
            "run",
            "--pipeline",
            "filter-chain",
            "--batch-sizes",
            "1,2",
            "--iterations",
            "4",
            "--warmup",
            "1",
            "--device",
            "cpu",
            "--no-cold-start",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["results"]) == 2
    assert {r["batch_size"] for r in payload["results"]} == {1, 2}


def test_cli_list_pipelines_prints_registered_names(capsys):
    rc = main(["list-pipelines"])
    assert rc == 0
    captured = capsys.readouterr().out.splitlines()
    assert "filter-chain" in captured
    assert "rembg" in captured


def test_cli_compare_exits_nonzero_on_regression(tmp_path):
    base = {
        "metadata": {},
        "results": [
            {
                "pipeline": "filter-chain",
                "batch_size": 1,
                "device": "cpu",
                "iterations": 10,
                "warmup": 2,
                "latency": {
                    "count": 8,
                    "mean_ms": 10.0,
                    "std_ms": 0.5,
                    "p50_ms": 10.0,
                    "p95_ms": 10.0,
                    "p99_ms": 10.0,
                    "min_ms": 9.0,
                    "max_ms": 11.0,
                },
                "peak_rss_bytes": 100,
                "peak_cuda_bytes": None,
                "throughput_fps": 100.0,
                "skipped": False,
                "skip_reason": None,
                "raw_latencies_ms": [10.0] * 8,
            }
        ],
    }
    cur = json.loads(json.dumps(base))
    cur["results"][0]["latency"]["p95_ms"] = 20.0  # +100% drift
    base_path = tmp_path / "base.json"
    cur_path = tmp_path / "cur.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cur_path.write_text(json.dumps(cur), encoding="utf-8")
    rc = main(
        [
            "compare",
            "--baseline",
            str(base_path),
            "--current",
            str(cur_path),
        ]
    )
    assert rc == 1


def test_cli_compare_exits_zero_when_no_regression(tmp_path):
    payload = {
        "metadata": {},
        "results": [
            {
                "pipeline": "filter-chain",
                "batch_size": 1,
                "device": "cpu",
                "iterations": 10,
                "warmup": 2,
                "latency": {
                    "count": 8,
                    "mean_ms": 10.0,
                    "std_ms": 0.5,
                    "p50_ms": 10.0,
                    "p95_ms": 10.0,
                    "p99_ms": 10.0,
                    "min_ms": 9.0,
                    "max_ms": 11.0,
                },
                "peak_rss_bytes": 100,
                "peak_cuda_bytes": None,
                "throughput_fps": 100.0,
                "skipped": False,
                "skip_reason": None,
                "raw_latencies_ms": [10.0] * 8,
            }
        ],
    }
    base_path = tmp_path / "base.json"
    cur_path = tmp_path / "cur.json"
    base_path.write_text(json.dumps(payload), encoding="utf-8")
    cur_path.write_text(json.dumps(payload), encoding="utf-8")
    rc = main(["compare", "--baseline", str(base_path), "--current", str(cur_path)])
    assert rc == 0


def test_cli_compare_writes_markdown_when_requested(tmp_path):
    payload = {
        "metadata": {},
        "results": [
            {
                "pipeline": "filter-chain",
                "batch_size": 1,
                "device": "cpu",
                "iterations": 10,
                "warmup": 2,
                "latency": {
                    "count": 8,
                    "mean_ms": 10.0,
                    "std_ms": 0.5,
                    "p50_ms": 10.0,
                    "p95_ms": 10.0,
                    "p99_ms": 10.0,
                    "min_ms": 9.0,
                    "max_ms": 11.0,
                },
                "peak_rss_bytes": 100,
                "peak_cuda_bytes": None,
                "throughput_fps": 100.0,
                "skipped": False,
                "skip_reason": None,
                "raw_latencies_ms": [10.0] * 8,
            }
        ],
    }
    base_path = tmp_path / "base.json"
    cur_path = tmp_path / "cur.json"
    md_path = tmp_path / "out" / "regression.md"
    base_path.write_text(json.dumps(payload), encoding="utf-8")
    cur_path.write_text(json.dumps(payload), encoding="utf-8")
    rc = main(
        [
            "compare",
            "--baseline",
            str(base_path),
            "--current",
            str(cur_path),
            "--output-md",
            str(md_path),
        ]
    )
    assert rc == 0
    assert md_path.exists()


def test_cli_run_with_auto_device_falls_back_to_cpu_when_no_cuda(tmp_path):
    """``--device auto`` must not crash on a CUDA-less host."""
    rc = main(
        [
            "run",
            "--pipeline",
            "filter-chain",
            "--batch-sizes",
            "1",
            "--iterations",
            "3",
            "--warmup",
            "1",
            "--device",
            "auto",
            "--no-cold-start",
            "--output-json",
            str(tmp_path / "r.json"),
            "--output-md",
            str(tmp_path / "r.md"),
        ]
    )
    assert rc == 0
