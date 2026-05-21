"""Command-line entrypoint: ``vpbench run`` / ``vpbench compare``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from .compare import (
    MetricThresholds,
    compare_reports,
    load_report,
    render_regression_markdown,
)
from .cold_start import measure_cold_start
from .memory import cuda_available
from .pipelines import get_pipeline, list_pipelines
from .report import RunMetadata, to_json, to_markdown, write_json, write_markdown
from .runner import sweep_batches


def _parse_int_csv(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vpbench",
        description="Latency / memory / throughput benchmarks for video CV pipelines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run a benchmark sweep and emit JSON + markdown")
    p_run.add_argument("--pipeline", default="filter-chain", choices=list_pipelines())
    p_run.add_argument("--batch-sizes", default="1,4,8,16", help="comma-separated batch sizes")
    p_run.add_argument("--iterations", type=int, default=12)
    p_run.add_argument("--warmup", type=int, default=2)
    p_run.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="'auto' picks cuda when available, else cpu",
    )
    p_run.add_argument(
        "--no-cold-start",
        action="store_true",
        help="skip the cold-start subprocess timer (useful for fast smoke runs)",
    )
    p_run.add_argument("--output-json", type=Path, default=Path("benchmarks/results/run.json"))
    p_run.add_argument(
        "--output-md",
        type=Path,
        default=Path("benchmarks/results/run.md"),
    )

    p_cmp = sub.add_parser("compare", help="compare a current run against a baseline JSON")
    p_cmp.add_argument("--baseline", required=True, type=Path)
    p_cmp.add_argument("--current", required=True, type=Path)
    p_cmp.add_argument("--fail-threshold-p95", type=float, default=10.0)
    p_cmp.add_argument("--fail-threshold-p99", type=float, default=15.0)
    p_cmp.add_argument("--fail-threshold-rss", type=float, default=15.0)
    p_cmp.add_argument("--fail-threshold-throughput", type=float, default=10.0)
    p_cmp.add_argument("--output-md", type=Path, default=None)

    p_list = sub.add_parser("list-pipelines", help="list registered pipeline names")
    _ = p_list  # configured, no extra args

    return parser


def cmd_run(args: argparse.Namespace) -> int:
    batch_sizes = _parse_int_csv(args.batch_sizes)
    if args.device == "auto":
        device = "cuda" if cuda_available() else "cpu"
    else:
        device = args.device

    def factory():
        return get_pipeline(args.pipeline)

    results = sweep_batches(
        pipeline_factory=factory,
        batch_sizes=batch_sizes,
        iterations=args.iterations,
        warmup=args.warmup,
        device=device,
    )

    cold_start_ms: Optional[float] = None
    if not args.no_cold_start:
        try:
            cold_start_ms = measure_cold_start(args.pipeline, batch_size=1)
        except Exception as e:  # pragma: no cover - defensive
            print(f"warning: cold-start measurement failed: {e}", file=sys.stderr)

    metadata = RunMetadata(cold_start_ms=cold_start_ms)
    write_json(results, metadata, args.output_json)
    write_markdown(results, metadata, args.output_md)
    print(f"wrote {args.output_json}")
    print(f"wrote {args.output_md}")
    # Echo a tight summary to stdout so CI logs are readable without opening files.
    print()
    print(to_markdown(results, metadata))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    baseline = load_report(args.baseline)
    current = load_report(args.current)
    thresholds = MetricThresholds(
        p95_latency_pct=args.fail_threshold_p95,
        p99_latency_pct=args.fail_threshold_p99,
        peak_rss_pct=args.fail_threshold_rss,
        throughput_pct=args.fail_threshold_throughput,
    )
    report = compare_reports(baseline, current, thresholds=thresholds)
    md = render_regression_markdown(report)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
        print(f"wrote {args.output_md}")
    print(md)
    return 1 if report.regressed else 0


def cmd_list_pipelines(_args: argparse.Namespace) -> int:
    for name in list_pipelines():
        print(name)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "compare":
        return cmd_compare(args)
    if args.command == "list-pipelines":
        return cmd_list_pipelines(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


# Silence unused-export warning -- the JSON renderer is imported here so
# downstream programmatic users get the symbol from cli.
_ = to_json


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
