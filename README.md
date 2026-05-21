# video-pipeline-benchmarker

A small benchmark harness for video-adjacent computer-vision pipelines
(background removal, frame matting, anything that takes a batch of frames
and returns a batch of frames). It reports cold-start, p50 / p95 / p99
latency, peak RSS, peak CUDA memory when available, and throughput in
frames per second, sweeps across a configurable batch axis, and gates a
current run against a saved baseline.

I built this because the perf bench I wrote against Apache Arrow's
`BM_Tpch_Q1_ExecOnly` taught me that the *honest* part of a regression
harness is the warmup-and-allocator story, not the numbers themselves.
Most benchmark code I've read overstates how good its measurements are.
This repo is my attempt to make the failure modes loud, in the README, in
the structure of the runner, and in the threshold defaults.

## What it does

```bash
pip install -e .
vpbench run --pipeline filter-chain --batch-sizes 1,4,8,16 \
    --iterations 12 --warmup 2 \
    --output-json benchmarks/results/run.json \
    --output-md benchmarks/results/run.md
```

That emits a markdown table with one row per `(pipeline, device, batch_size)`
cell, plus a sibling JSON. Comparing against a baseline:

```bash
vpbench compare \
    --baseline benchmarks/baselines/v0.1.0.json \
    --current  benchmarks/results/run.json \
    --fail-threshold-p95 10 \
    --fail-threshold-rss 15 \
    --fail-threshold-throughput 10
```

Exits non-zero on any tripped threshold so it can sit in a CI gate.

## Why I built it

I want to interview into roles that ship visual-algorithm services at
scale; "I can read a perf number and know when to trust it" is the part
of the job no one writes a clean test for. So I built the harness I
wanted to inherit on day one: a runner with explicit warmup discard, a
hand-rolled nearest-rank percentile (no surprises around `numpy.percentile`
interpolation modes), and a CUDA path that is honest about needing
`torch.cuda.synchronize()` on both sides of the timer.

The shipped pipeline (`filter-chain`) is intentionally not a real model.
It's a deterministic PIL filter chain that costs roughly what a small
matting pass costs in pure-Python land. That keeps tests and CI fast,
keeps the repo dependency-light, and lets the harness exercise every
codepath including the variance-band stats. The `rembg` adapter is
shipped behind an optional extra (`pip install -e ".[rembg]"`) for when
you want real numbers from a real model.

## How to run it

* `vpbench run --pipeline filter-chain` -- single-pipeline sweep.
* `vpbench run --device auto` -- pick CUDA if `torch.cuda.is_available()`,
  else CPU. The CPU fallback is the default on my laptop.
* `vpbench list-pipelines` -- the registered names. Add your own via
  `register_pipeline(name, factory)` in `pipelines.py`.
* `vpbench compare --baseline ... --current ...` -- regression mode;
  exit code 1 if any cell trips its threshold.

The CLI re-prints the markdown report to stdout after writing it so CI
logs are readable without opening the artifact.

## Design notes

### Timing primitives

CPU timing is `time.perf_counter_ns()`. On Windows the resolution is
~100ns; on Linux it's a few ns. Either is fine for sub-second batches.

CUDA timing uses `torch.cuda.Event(enable_timing=True)` with explicit
`synchronize()` calls bracketing the measurement. Without those, the
timer measures kernel *enqueue* cost, not kernel runtime, and p95 / p99
become noise. The `_time_one_iteration_cuda` helper has both syncs.

### Percentiles

I went with nearest-rank percentile instead of `numpy.percentile` because
the rank semantics survive cross-platform drift: rank = `ceil(pct/100 * N)`,
return `samples[rank - 1]`. That makes p95 and p99 stable across N=10
and N=100 in a way that the various interpolation modes don't.

For N=10 with 2 warmups discarded you have 8 samples; p99 always returns
the max. That's fine, and documented -- if you want more resolution on the
tail you have to crank `--iterations`.

### Cold start

Cold start is a *separate subprocess timer*. The parent `subprocess.run`s
a tiny child script that imports the pipeline and runs one inference; the
parent measures wall time end to end. This captures interpreter startup
+ import + first inference, which is what a serving worker actually pays.
You can't approximate this with in-process warmup -- by the time you start
timing, the imports are already paid for.

The child also emits its own `first_inference_ms` so we can attribute
cost between "interpreter / import" and "first inference". Right now the
parent only returns wall time (the autoscaler metric); the
child-reported number is captured but unused, ready to be wired into the
report when I want it.

### Batch sweep

`sweep_batches` constructs a fresh pipeline per batch size via the
factory you pass it. That's deliberate -- it isolates allocator state
between cells so a later batch can't get a free ride off an earlier
batch's warm caches. The cost: each batch size pays the pipeline-init
cost once. The upside: numbers between batch sizes are actually
comparable.

A batch that raises `MemoryError` or `RuntimeError` (CUDA OOM is the
latter in torch) records a skipped cell with the reason and keeps the
sweep going. Anything else propagates -- if the pipeline is broken,
crashing loud is better than smearing the failure across a table.

### Regression detection

`compare_reports` lines up cells by `(pipeline, device, batch_size)` and
emits per-metric drift in percent. Direction-of-failure is explicit:

* p95 / p99 latency goes *up* = bad.
* Peak RSS / peak CUDA bytes go *up* = bad.
* Throughput (fps) goes *down* = bad. The drift is reported as a positive
  number so the threshold flag reads naturally (`--fail-threshold-throughput 10`
  means "fail if throughput drops by more than 10%").

Cells present only in the baseline or only in the current run are
surfaced but don't gate -- the harness should not fail just because the
matrix changed shape between runs.

## Where this harness over-reports performance

Every bench harness lies a little. The ones to know about here:

1. **Allocator caching across iterations.** Python's `pymalloc` and the
   torch CUDA caching allocator hold memory pools across iterations, so
   a hot run's p50 reflects a steady-state allocator that a cold run
   doesn't have. Mitigations: the cold-start subprocess timer
   (separate-process baseline), and discarding the first N=2 warmup
   iterations so the first allocation burst isn't in the stats.

2. **Pipeline-init amortisation.** When you sweep over batch sizes with
   the same pipeline factory, each cell pays the init cost once and then
   amortises across N=10 batches. The harness builds a fresh pipeline
   per batch size to make this consistent, but the *first* iteration of
   each cell is still cheaper for the second cell onward because the
   shared libraries are already in the page cache. Cold-start captures
   the first one in isolation; reported p95 / p99 do not.

3. **CPU frequency boost masking.** On laptops, the first iteration runs
   on a boosted clock; ten iterations in, thermal throttling kicks in and
   the same code is 20% slower. The reported mean smooths this over.
   The std deviation in the report is your only signal here -- if it's
   double-digit-percent of the mean, you're seeing the laptop misbehaving.
   For production numbers, pin frequency: on Linux, `cpupower frequency-set
   -g performance`; on Windows, "high performance" power plan.

4. **JIT / AOT warmup.** Onnxruntime compiles a graph on first inference;
   torch dynamo similarly defers compilation. Both look like a 10-100x
   penalty on iteration zero. Default `--warmup 2` is usually enough to
   absorb this; bump it when wiring up a JIT-heavy backend.

5. **Dataloader vs model time.** The harness measures `pipeline.run_batch`,
   not data loading. If your real workload is bottlenecked on disk I/O
   or PNG decode, these numbers will look better than the production
   pipeline ever sees. The recommended fix is to write your dataloader
   shim into the pipeline's `run_batch` so it's on the timer.

6. **Sync vs async timing on CUDA.** The CUDA path uses
   `torch.cuda.synchronize()` before *and* after the event timer.
   Forgetting either one is the most common way to get a "10x speedup"
   PR that doesn't replicate on the cluster. The runner's
   `_time_one_iteration_cuda` function is exactly six lines for a
   reason -- read them.

7. **`PYTORCH_CUDA_ALLOC_CONF` and `MALLOC_TRIM`.** The CUDA caching
   allocator and glibc's tunables both affect what "peak RSS" means.
   The harness records the raw bytes; if you want to compare to a CI
   baseline pinned with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
   re-run the baseline under the same env.

If the report says p95 = 12.3ms +/- 0.4ms over N=10, treat it as "12 to
13ish on this machine, today." It is not a contract with reality. The
regression-gate thresholds default to 10% precisely because anything
tighter is below the noise floor of a laptop measurement.

## What's not done

* No `rembg` numbers committed to `benchmarks/baselines/` -- the model
  download is the slowest thing in this repo and I didn't want it in the
  repo's reproducibility story. Run it locally with the `[rembg]` extra
  and commit your own baseline if you care.
* CI doesn't gate regressions, only smoke-runs the harness, because the
  GitHub Actions runner's perf characteristics are too noisy for the
  thresholds I picked. Regression gating belongs on a fixed-hardware
  runner.
* No frame-interpolation pipeline yet. The `Pipeline` ABC is the natural
  place to add one; PRs welcome (to my future self).
* No statistical regression test (e.g. a Mann-Whitney U on
  `raw_latencies_ms` between two runs). The current %-drift threshold
  is intentionally simple; I'd want a real statistical test before
  trusting tight thresholds.

## Project layout

```
src/video_pipeline_benchmarker/
  __init__.py
  cli.py                # vpbench entrypoint
  pipelines.py          # FilterChainPipeline + Rembg adapter + registry
  runner.py             # sweep + per-cell run_benchmark
  stats.py              # nearest-rank percentile, warmup discard
  memory.py             # psutil RSS + optional CUDA peak
  cold_start.py         # subprocess wall-time timer
  cold_start_child.py   # the child script the timer runs
  report.py             # JSON + markdown serialiser
  compare.py            # baseline regression detector
tests/                  # pytest, no GPU required
benchmarks/
  results/              # default output location
  baselines/            # checked-in baseline JSONs
```

## Running tests

```bash
pip install -e ".[dev]"
pytest --cov=video_pipeline_benchmarker --cov-fail-under=60
```

## License

MIT.
