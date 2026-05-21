"""Baseline regression detection.

The contract is intentionally narrow: read a baseline JSON, read a current
JSON, line them up by ``(pipeline, batch_size, device)``, and emit a row
per cell with the % drift on each tracked metric. A row is a "regression"
if any tracked metric drifts past its configured threshold *in the bad
direction* (higher latency, higher memory, lower throughput).

Cells present only in one side are surfaced as warnings; they don't gate.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class MetricThresholds:
    """Failure thresholds expressed as positive % drift in the bad direction.

    For example, ``p95_latency_pct=10.0`` means "fail if current p95 is more
    than 10% higher than baseline p95"; ``throughput_pct=10.0`` means "fail
    if current throughput drops by more than 10% versus baseline".
    """

    p95_latency_pct: float = 10.0
    p99_latency_pct: float = 15.0
    peak_rss_pct: float = 15.0
    throughput_pct: float = 10.0


@dataclass
class CellComparison:
    """One ``(pipeline, batch_size, device)`` triple's regression record."""

    key: str
    p95_drift_pct: Optional[float]
    p99_drift_pct: Optional[float]
    peak_rss_drift_pct: Optional[float]
    throughput_drift_pct: Optional[float]
    regressed_metrics: list[str] = field(default_factory=list)


@dataclass
class RegressionReport:
    """Aggregate regression report comparing baseline -> current."""

    thresholds: MetricThresholds
    cells: list[CellComparison]
    only_in_baseline: list[str]
    only_in_current: list[str]

    @property
    def regressed(self) -> bool:
        """True if at least one cell tripped at least one threshold."""
        return any(c.regressed_metrics for c in self.cells)

    def to_dict(self) -> dict:
        return {
            "thresholds": asdict(self.thresholds),
            "cells": [asdict(c) for c in self.cells],
            "only_in_baseline": self.only_in_baseline,
            "only_in_current": self.only_in_current,
            "regressed": self.regressed,
        }


def _pct_change(baseline: float, current: float) -> Optional[float]:
    """Signed percent change ``(current - baseline) / baseline * 100``.

    Returns ``None`` if ``baseline`` is zero (no meaningful ratio).
    """
    if baseline == 0:
        return None
    return (current - baseline) / baseline * 100.0


def _index_results(payload: dict) -> dict[str, dict]:
    """Index a report payload by ``f"{pipeline}|{device}|bs={batch_size}"``."""
    out: dict[str, dict] = {}
    for r in payload.get("results", []):
        key = f"{r['pipeline']}|{r['device']}|bs={r['batch_size']}"
        out[key] = r
    return out


def compare_reports(
    baseline_payload: dict,
    current_payload: dict,
    thresholds: Optional[MetricThresholds] = None,
) -> RegressionReport:
    """Compare two report payloads cell-by-cell.

    Args:
        baseline_payload: parsed JSON from a baseline run.
        current_payload: parsed JSON from the current run.
        thresholds: per-metric failure thresholds; defaults are conservative
            (10% on p95 latency / throughput, 15% on p99 latency / peak RSS).

    Returns:
        A ``RegressionReport`` summarising drift per overlapping cell.
    """
    thresholds = thresholds or MetricThresholds()
    base = _index_results(baseline_payload)
    cur = _index_results(current_payload)

    only_baseline = sorted(set(base) - set(cur))
    only_current = sorted(set(cur) - set(base))
    overlap = sorted(set(base) & set(cur))

    cells: list[CellComparison] = []
    for key in overlap:
        b = base[key]
        c = cur[key]
        if b.get("skipped") or c.get("skipped"):
            # One or both sides skipped this cell -- not a regression, just
            # surface the key with all-None drift so it's visible.
            cells.append(
                CellComparison(
                    key=key,
                    p95_drift_pct=None,
                    p99_drift_pct=None,
                    peak_rss_drift_pct=None,
                    throughput_drift_pct=None,
                    regressed_metrics=[],
                )
            )
            continue
        p95 = _pct_change(b["latency"]["p95_ms"], c["latency"]["p95_ms"])
        p99 = _pct_change(b["latency"]["p99_ms"], c["latency"]["p99_ms"])
        rss = _pct_change(b["peak_rss_bytes"], c["peak_rss_bytes"])
        # Throughput regression is a *drop*; expressed as positive-drift in the
        # bad direction = -(% change in throughput).
        tput_change = _pct_change(b["throughput_fps"], c["throughput_fps"])
        tput_drift = None if tput_change is None else -tput_change

        regressed: list[str] = []
        if p95 is not None and p95 > thresholds.p95_latency_pct:
            regressed.append("p95_latency")
        if p99 is not None and p99 > thresholds.p99_latency_pct:
            regressed.append("p99_latency")
        if rss is not None and rss > thresholds.peak_rss_pct:
            regressed.append("peak_rss")
        if tput_drift is not None and tput_drift > thresholds.throughput_pct:
            regressed.append("throughput")
        cells.append(
            CellComparison(
                key=key,
                p95_drift_pct=p95,
                p99_drift_pct=p99,
                peak_rss_drift_pct=rss,
                throughput_drift_pct=tput_drift,
                regressed_metrics=regressed,
            )
        )

    return RegressionReport(
        thresholds=thresholds,
        cells=cells,
        only_in_baseline=only_baseline,
        only_in_current=only_current,
    )


def render_regression_markdown(report: RegressionReport) -> str:
    """Render the regression report as a Markdown table."""
    lines: list[str] = []
    lines.append("# Regression report")
    lines.append("")
    t = report.thresholds
    lines.append(
        f"Thresholds: p95 +{t.p95_latency_pct}%, p99 +{t.p99_latency_pct}%, "
        f"peak RSS +{t.peak_rss_pct}%, throughput -{t.throughput_pct}%."
    )
    lines.append("")
    lines.append("| Cell | p95 % | p99 % | RSS % | throughput drop % | regressed |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for c in report.cells:
        regressed_str = ", ".join(c.regressed_metrics) if c.regressed_metrics else "no"
        lines.append(
            "| {k} | {p95} | {p99} | {rss} | {tp} | {reg} |".format(
                k=c.key,
                p95=_fmt_pct(c.p95_drift_pct),
                p99=_fmt_pct(c.p99_drift_pct),
                rss=_fmt_pct(c.peak_rss_drift_pct),
                tp=_fmt_pct(c.throughput_drift_pct),
                reg=regressed_str,
            )
        )
    if report.only_in_baseline:
        lines.append("")
        lines.append("**Only in baseline (current run is missing these cells):**")
        for k in report.only_in_baseline:
            lines.append(f"- `{k}`")
    if report.only_in_current:
        lines.append("")
        lines.append("**Only in current (new cells without a baseline number):**")
        for k in report.only_in_current:
            lines.append(f"- `{k}`")
    lines.append("")
    verdict = "REGRESSED" if report.regressed else "OK"
    lines.append(f"**Overall: {verdict}**")
    lines.append("")
    return "\n".join(lines)


def _fmt_pct(v: Optional[float]) -> str:
    if v is None:
        return "n/a"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}%"


def load_report(path: Path) -> dict:
    """Read a JSON report from disk."""
    return json.loads(path.read_text(encoding="utf-8"))
