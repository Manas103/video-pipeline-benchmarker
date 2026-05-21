"""Tests for the cold-start subprocess timer."""

import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from video_pipeline_benchmarker.cold_start import measure_cold_start
from video_pipeline_benchmarker.cold_start_child import main as child_main


def test_cold_start_child_emits_first_inference_ms(capsys):
    rc = child_main(["--pipeline", "filter-chain", "--batch-size", "1"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    parsed = json.loads(out)
    assert "first_inference_ms" in parsed
    assert parsed["first_inference_ms"] > 0


def test_measure_cold_start_returns_positive_wall_ms_for_filter_chain():
    ms = measure_cold_start("filter-chain", batch_size=1, timeout_s=60.0)
    assert ms > 0
    # The cold-start path spawns a fresh interpreter -- it cannot plausibly
    # finish in under 5ms even on the fastest hardware. If it does, our
    # timing primitive is broken (e.g. perf_counter returning a constant).
    assert ms > 5.0


def test_measure_cold_start_raises_on_child_nonzero_exit():
    # Patch subprocess.run to simulate a failed child.
    fake = subprocess.CompletedProcess(
        args=["python"], returncode=2, stdout="", stderr="boom"
    )
    with patch("video_pipeline_benchmarker.cold_start.subprocess.run", return_value=fake):
        with pytest.raises(RuntimeError) as ei:
            measure_cold_start("filter-chain")
        assert "boom" in str(ei.value)


def test_measure_cold_start_handles_malformed_child_stdout():
    fake = subprocess.CompletedProcess(
        args=["python"], returncode=0, stdout="not json", stderr=""
    )
    with patch("video_pipeline_benchmarker.cold_start.subprocess.run", return_value=fake):
        # Should not raise -- the wall time is still returned.
        ms = measure_cold_start("filter-chain")
        assert ms >= 0


def test_cold_start_child_module_invocation_works(tmp_path):
    """End-to-end: ``python -m video_pipeline_benchmarker.cold_start_child``."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "video_pipeline_benchmarker.cold_start_child",
            "--pipeline",
            "filter-chain",
            "--batch-size",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout.strip())
    assert parsed["first_inference_ms"] > 0
