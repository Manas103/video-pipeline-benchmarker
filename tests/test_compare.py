"""Tests for the regression detector.

The harness's job is to fail loudly when perf drops. These tests pin the
direction-of-failure semantics: latency / RSS up = bad; throughput down = bad.
"""

import json

import pytest

from video_pipeline_benchmarker.compare import (
    MetricThresholds,
    compare_reports,
    load_report,
    render_regression_markdown,
)


def _mk_result(
    pipeline="filter-chain",
    bs=1,
    device="cpu",
    p50=10.0,
    p95=12.0,
    p99=15.0,
    rss=100_000_000,
    fps=80.0,
    skipped=False,
):
    return {
        "pipeline": pipeline,
        "batch_size": bs,
        "device": device,
        "iterations": 10,
        "warmup": 2,
        "latency": {
            "count": 8,
            "mean_ms": p50,
            "std_ms": 0.5,
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "min_ms": p50 - 1,
            "max_ms": p99,
        },
        "peak_rss_bytes": rss,
        "peak_cuda_bytes": None,
        "throughput_fps": fps,
        "skipped": skipped,
        "skip_reason": None,
        "raw_latencies_ms": [p50] * 8,
    }


def _mk_payload(results):
    return {"metadata": {}, "results": results}


def test_compare_no_drift_is_not_regressed():
    base = _mk_payload([_mk_result()])
    cur = _mk_payload([_mk_result()])
    report = compare_reports(base, cur)
    assert not report.regressed
    assert report.cells[0].p95_drift_pct == pytest.approx(0.0)


def test_compare_p95_regression_above_threshold_trips():
    base = _mk_payload([_mk_result(p95=10.0)])
    # +20% on p95, default threshold is +10%.
    cur = _mk_payload([_mk_result(p95=12.0)])
    report = compare_reports(base, cur)
    assert report.regressed
    assert "p95_latency" in report.cells[0].regressed_metrics


def test_compare_p95_improvement_does_not_trip():
    base = _mk_payload([_mk_result(p95=10.0)])
    cur = _mk_payload([_mk_result(p95=7.0)])
    report = compare_reports(base, cur)
    assert not report.regressed
    assert report.cells[0].p95_drift_pct == pytest.approx(-30.0)


def test_compare_throughput_drop_trips():
    base = _mk_payload([_mk_result(fps=100.0)])
    # -20% on throughput, default threshold is -10%.
    cur = _mk_payload([_mk_result(fps=80.0)])
    report = compare_reports(base, cur)
    assert report.regressed
    assert "throughput" in report.cells[0].regressed_metrics
    assert report.cells[0].throughput_drift_pct == pytest.approx(20.0)


def test_compare_throughput_improvement_does_not_trip():
    base = _mk_payload([_mk_result(fps=100.0)])
    cur = _mk_payload([_mk_result(fps=120.0)])
    report = compare_reports(base, cur)
    assert not report.regressed


def test_compare_rss_growth_trips_at_configured_threshold():
    base = _mk_payload([_mk_result(rss=1_000_000)])
    # +20% RSS, threshold 5%.
    cur = _mk_payload([_mk_result(rss=1_200_000)])
    thresholds = MetricThresholds(peak_rss_pct=5.0)
    report = compare_reports(base, cur, thresholds=thresholds)
    assert report.regressed
    assert "peak_rss" in report.cells[0].regressed_metrics


def test_compare_skipped_cell_does_not_trip():
    base = _mk_payload([_mk_result(p95=10.0)])
    cur = _mk_payload([_mk_result(p95=10_000.0, skipped=True)])
    report = compare_reports(base, cur)
    assert not report.regressed
    assert report.cells[0].p95_drift_pct is None


def test_compare_only_in_baseline_listed():
    base = _mk_payload([_mk_result(bs=1), _mk_result(bs=4)])
    cur = _mk_payload([_mk_result(bs=1)])
    report = compare_reports(base, cur)
    assert any("bs=4" in k for k in report.only_in_baseline)


def test_compare_only_in_current_listed():
    base = _mk_payload([_mk_result(bs=1)])
    cur = _mk_payload([_mk_result(bs=1), _mk_result(bs=8)])
    report = compare_reports(base, cur)
    assert any("bs=8" in k for k in report.only_in_current)


def test_compare_zero_baseline_yields_none_drift():
    base = _mk_payload([_mk_result(p95=0.0)])
    cur = _mk_payload([_mk_result(p95=1.0)])
    report = compare_reports(base, cur)
    assert report.cells[0].p95_drift_pct is None


def test_render_regression_markdown_contains_verdict_and_table_header():
    base = _mk_payload([_mk_result(p95=10.0)])
    cur = _mk_payload([_mk_result(p95=20.0)])
    report = compare_reports(base, cur)
    md = render_regression_markdown(report)
    assert "REGRESSED" in md
    assert "| Cell |" in md


def test_render_regression_markdown_ok_when_within_thresholds():
    base = _mk_payload([_mk_result()])
    cur = _mk_payload([_mk_result()])
    report = compare_reports(base, cur)
    md = render_regression_markdown(report)
    assert "Overall: OK" in md


def test_load_report_roundtrip(tmp_path):
    payload = _mk_payload([_mk_result()])
    p = tmp_path / "r.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_report(p)
    assert loaded == payload


def test_to_dict_serialises_regression_report():
    base = _mk_payload([_mk_result(p95=10.0)])
    cur = _mk_payload([_mk_result(p95=20.0)])
    report = compare_reports(base, cur)
    d = report.to_dict()
    assert d["regressed"] is True
    assert "thresholds" in d
    assert "cells" in d
