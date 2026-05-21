"""JSON and Markdown serialisation for benchmark runs."""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .runner import BenchmarkResult


@dataclass
class RunMetadata:
    """Identifying metadata stamped on every report.

    Captures enough host info that two runs can be compared without spelunking
    through the parent shell -- python/platform versions, the harness commit
    inferred from the package version, and the wall-clock timestamp.
    """

    harness_version: str = __version__
    python_version: str = sys.version.split()[0]
    platform: str = field(default_factory=platform.platform)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    cold_start_ms: Optional[float] = None
    notes: Optional[str] = None


def to_json(results: Sequence[BenchmarkResult], metadata: RunMetadata) -> str:
    """Serialise a list of results + metadata as a pretty-printed JSON string."""
    payload = {
        "metadata": metadata.__dict__,
        "results": [r.to_dict() for r in results],
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def write_json(results: Sequence[BenchmarkResult], metadata: RunMetadata, path: Path) -> None:
    """Write the JSON report to ``path``, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(results, metadata), encoding="utf-8")


def _fmt_bytes(n: Optional[int]) -> str:
    if n is None:
        return "n/a"
    mb = n / (1024 * 1024)
    return f"{mb:.1f} MB"


def to_markdown(results: Sequence[BenchmarkResult], metadata: RunMetadata) -> str:
    """Render a human-readable markdown report.

    Layout: a metadata header, then one table with one row per
    ``(pipeline, batch_size, device)`` cell. Skipped cells render with
    ``--`` placeholders and the skip reason in a trailing footnotes block.
    """
    lines: list[str] = []
    lines.append("# Benchmark report")
    lines.append("")
    lines.append(f"- Harness version: `{metadata.harness_version}`")
    lines.append(f"- Python: `{metadata.python_version}`")
    lines.append(f"- Platform: `{metadata.platform}`")
    lines.append(f"- Timestamp (UTC): `{metadata.timestamp_utc}`")
    if metadata.cold_start_ms is not None:
        lines.append(f"- Cold start (wall, fresh subprocess): `{metadata.cold_start_ms:.1f} ms`")
    if metadata.notes:
        lines.append(f"- Notes: {metadata.notes}")
    lines.append("")
    lines.append(
        "| Pipeline | Device | Batch | N | Mean (ms) | p50 | p95 | p99 | Std | Peak RSS | Peak CUDA | FPS |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    footnotes: list[str] = []
    for i, r in enumerate(results):
        if r.skipped:
            footnotes.append(f"[{i + 1}] {r.pipeline}@bs={r.batch_size}: skipped -- {r.skip_reason}")
            lines.append(
                f"| {r.pipeline}[{i + 1}] | {r.device} | {r.batch_size} | -- | -- | -- | -- | -- | -- | -- | -- | -- |"
            )
            continue
        lines.append(
            "| {pl} | {dev} | {bs} | {n} | {mean:.2f} | {p50:.2f} | {p95:.2f} | {p99:.2f} | {std:.2f} | {rss} | {cuda} | {fps:.1f} |".format(
                pl=r.pipeline,
                dev=r.device,
                bs=r.batch_size,
                n=r.latency.count,
                mean=r.latency.mean_ms,
                p50=r.latency.p50_ms,
                p95=r.latency.p95_ms,
                p99=r.latency.p99_ms,
                std=r.latency.std_ms,
                rss=_fmt_bytes(r.peak_rss_bytes),
                cuda=_fmt_bytes(r.peak_cuda_bytes),
                fps=r.throughput_fps,
            )
        )
    if footnotes:
        lines.append("")
        lines.append("**Skipped cells:**")
        lines.append("")
        for fn in footnotes:
            lines.append(f"- {fn}")
    lines.append("")
    return "\n".join(lines)


def write_markdown(results: Sequence[BenchmarkResult], metadata: RunMetadata, path: Path) -> None:
    """Write the markdown report to ``path``, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(results, metadata), encoding="utf-8")
