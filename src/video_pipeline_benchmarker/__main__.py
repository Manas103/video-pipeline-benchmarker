"""Allow ``python -m video_pipeline_benchmarker``."""

from .cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
