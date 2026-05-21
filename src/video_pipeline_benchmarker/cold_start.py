"""Cold-start timing for a pipeline.

"Cold start" here means: a fresh Python interpreter that has not yet
imported the pipeline, asked to run exactly one inference. This is the
metric a server team cares about for autoscaling and for measuring the cost
of a fresh worker spinning up. It cannot be approximated by warmup-discard
inside the parent process -- the parent has already paid the import cost.

Implementation: ``subprocess.run`` a tiny child script (``cold_start_child``)
with the pipeline name and batch size as arguments, and measure wall time
end to end from the parent.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time


def measure_cold_start(pipeline_name: str, batch_size: int = 1, timeout_s: float = 60.0) -> float:
    """Return cold-start latency in milliseconds.

    Args:
        pipeline_name: name registered in ``pipelines._REGISTRY``.
        batch_size: frames in the one warmup-cost-inclusive batch.
        timeout_s: kill the child if it hasn't responded within this many
            seconds. Defaults to 60s which is generous for any of the
            shipped pipelines; bump this when wiring up a heavy model.

    Returns:
        Wall-clock milliseconds from ``subprocess.run`` start to finish.

    Raises:
        RuntimeError: if the child exits non-zero. The child's stderr is
            preserved in the exception message for debugging.
    """
    cmd = [
        sys.executable,
        "-m",
        "video_pipeline_benchmarker.cold_start_child",
        "--pipeline",
        pipeline_name,
        "--batch-size",
        str(batch_size),
    ]
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    t1 = time.perf_counter_ns()
    if proc.returncode != 0:
        raise RuntimeError(
            f"cold-start child exited {proc.returncode}: stderr={proc.stderr.strip()!r}"
        )
    # The child also emits its own perceived inference time so we can
    # separate "interpreter startup + import" from "first inference".
    child_reported_ms = None
    try:
        payload = json.loads(proc.stdout.strip())
        child_reported_ms = float(payload["first_inference_ms"])
    except (ValueError, KeyError):
        # Older child versions or malformed output -- fall back to wall time.
        child_reported_ms = None
    wall_ms = (t1 - t0) / 1_000_000.0
    # We report wall time as cold start -- that's what an autoscaler sees.
    # The child-reported number is recorded for diagnostics but not returned;
    # if you want it programmatically, call the child directly.
    _ = child_reported_ms
    return wall_ms
