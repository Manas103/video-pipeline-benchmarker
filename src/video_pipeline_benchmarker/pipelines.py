"""Pipelines under benchmark.

Two adapters are shipped:

* ``filter-chain``: a deterministic, dependency-light PIL/numpy pipeline that
  mimics the shape of a background-removal / matting workflow well enough to
  exercise the harness end-to-end. It is the default because it lets the suite
  and the CI smoke job run in seconds with no model downloads.

* ``rembg``: the real `rembg` background-removal model (pinned to 2.0.59 in
  the optional ``[rembg]`` extra). Only constructed lazily so import doesn't
  pay the onnxruntime cost when the user picks ``filter-chain``.

Adding a new pipeline is a two-step process: subclass ``Pipeline`` and
register it via ``register_pipeline``. The harness only assumes a
``run_batch(frames)`` method that returns a list of output frames of the
same length.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageFilter


Frame = Image.Image


class Pipeline(ABC):
    """Minimal pipeline contract for benchmarking.

    Implementations must be:

    * **Deterministic for a fixed input.** The harness re-runs identical
      frames N times; non-deterministic output makes the variance bands
      meaningless.
    * **Stateful is OK across ``run_batch`` calls.** Allocator caching across
      iterations is normal and documented in the README under "where the
      harness over-reports perf".
    """

    name: str = "abstract"

    @abstractmethod
    def run_batch(self, frames: Sequence[Frame]) -> list[Frame]:
        """Process a batch of frames and return outputs of the same length."""


class FilterChainPipeline(Pipeline):
    """Deterministic stand-in for a background-removal pipeline.

    Pipeline stages (each applied per-frame, in order):
      1. RGB -> grayscale luminance map
      2. Gaussian blur (radius=2) on the luma map -- foreground estimate
      3. Threshold the luma map at its median to derive an alpha mask
      4. Composite: keep RGB where alpha=1, zero out where alpha=0
      5. Re-pack into an RGBA Pillow image

    None of those stages is "real" background removal, but together they
    cost roughly what a small UNet matting pass costs in pure-Python land:
    a few millseconds per 256x256 frame on a modern laptop CPU. That is the
    point. The harness measures *itself* and *the pipeline shape*, not the
    pipeline's accuracy.
    """

    name = "filter-chain"

    def __init__(self, blur_radius: float = 2.0) -> None:
        if blur_radius < 0:
            raise ValueError(f"blur_radius must be >= 0, got {blur_radius}")
        self.blur_radius = blur_radius

    def run_batch(self, frames: Sequence[Frame]) -> list[Frame]:
        outputs: list[Frame] = []
        for frame in frames:
            rgb = frame.convert("RGB")
            luma = rgb.convert("L").filter(ImageFilter.GaussianBlur(self.blur_radius))
            arr = np.asarray(luma, dtype=np.uint8)
            threshold = int(np.median(arr))
            mask = (arr >= threshold).astype(np.uint8) * 255
            rgb_arr = np.asarray(rgb, dtype=np.uint8)
            rgba = np.dstack([rgb_arr, mask])
            outputs.append(Image.fromarray(rgba, mode="RGBA"))
        return outputs


class RembgPipeline(Pipeline):  # pragma: no cover - exercised only with extras installed
    """Adapter for the real ``rembg`` background-removal pipeline.

    The model session is built lazily on first ``run_batch`` so cold-start
    cost is captured by the cold-start subprocess timer rather than smeared
    into warmup. This mirrors how a server would amortise model load: pay
    once, then run.
    """

    name = "rembg"

    def __init__(self, model_name: str = "u2netp") -> None:
        self.model_name = model_name
        self._session = None

    def _ensure_session(self):
        if self._session is None:
            from rembg import new_session  # type: ignore[import-not-found]

            self._session = new_session(self.model_name)
        return self._session

    def run_batch(self, frames: Sequence[Frame]) -> list[Frame]:
        from rembg import remove  # type: ignore[import-not-found]

        session = self._ensure_session()
        return [remove(frame, session=session) for frame in frames]


_REGISTRY: dict[str, Callable[[], Pipeline]] = {
    "filter-chain": FilterChainPipeline,
    "rembg": RembgPipeline,
}


def register_pipeline(name: str, factory: Callable[[], Pipeline]) -> None:
    """Register a custom pipeline factory under ``name`` for ``--pipeline``."""
    if not name:
        raise ValueError("pipeline name must be non-empty")
    _REGISTRY[name] = factory


def list_pipelines() -> list[str]:
    """List the names of all registered pipelines."""
    return sorted(_REGISTRY.keys())


def get_pipeline(name: str) -> Pipeline:
    """Construct a registered pipeline by name.

    Raises:
        KeyError: if ``name`` is not a registered pipeline.
    """
    if name not in _REGISTRY:
        raise KeyError(f"unknown pipeline {name!r}; available: {list_pipelines()}")
    return _REGISTRY[name]()


def make_synthetic_frame(seed: int, width: int = 256, height: int = 256) -> Frame:
    """Deterministic synthetic RGB frame keyed by ``seed``.

    Uses a SHA-256-seeded numpy RNG so the same ``seed`` produces the same
    pixels across runs. That is what makes warmup-vs-measured deltas
    interpretable: the input bytes are identical between iterations.
    """
    digest = hashlib.sha256(str(seed).encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def make_synthetic_batch(batch_size: int, seed_base: int = 0) -> list[Frame]:
    """Build a list of ``batch_size`` deterministic synthetic frames."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    return [make_synthetic_frame(seed_base + i) for i in range(batch_size)]
