"""Child process for cold-start measurement.

Run as ``python -m video_pipeline_benchmarker.cold_start_child --pipeline NAME``.
Emits a one-line JSON object on stdout with the child's own perception of
how long the first inference took. The parent compares this against wall
time to attribute cost between interpreter startup and inference itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cold_start_child")
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)

    # Import inside main so the timing reflects what a fresh worker sees.
    from .pipelines import get_pipeline, make_synthetic_batch

    pipeline = get_pipeline(args.pipeline)
    batch = make_synthetic_batch(args.batch_size)

    t0 = time.perf_counter_ns()
    pipeline.run_batch(batch)
    t1 = time.perf_counter_ns()
    first_inference_ms = (t1 - t0) / 1_000_000.0
    json.dump({"first_inference_ms": first_inference_ms}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
