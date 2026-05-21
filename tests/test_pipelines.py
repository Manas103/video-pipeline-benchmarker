"""Tests for the pipeline registry and the shipped filter-chain pipeline."""

import pytest
from PIL import Image

from video_pipeline_benchmarker.pipelines import (
    FilterChainPipeline,
    Pipeline,
    get_pipeline,
    list_pipelines,
    make_synthetic_batch,
    make_synthetic_frame,
    register_pipeline,
)


def test_make_synthetic_frame_is_deterministic_for_same_seed():
    f1 = make_synthetic_frame(7)
    f2 = make_synthetic_frame(7)
    assert f1.tobytes() == f2.tobytes()


def test_make_synthetic_frame_changes_with_seed():
    assert make_synthetic_frame(1).tobytes() != make_synthetic_frame(2).tobytes()


def test_make_synthetic_frame_has_expected_shape():
    f = make_synthetic_frame(0, width=64, height=32)
    assert f.size == (64, 32)
    assert f.mode == "RGB"


def test_make_synthetic_batch_size_and_uniqueness():
    batch = make_synthetic_batch(4)
    assert len(batch) == 4
    # Each frame keyed off a different seed -> different pixel data.
    distinct = {f.tobytes() for f in batch}
    assert len(distinct) == 4


def test_make_synthetic_batch_rejects_zero_batch_size():
    with pytest.raises(ValueError):
        make_synthetic_batch(0)
    with pytest.raises(ValueError):
        make_synthetic_batch(-1)


def test_filter_chain_pipeline_preserves_count_and_emits_rgba():
    p = FilterChainPipeline()
    batch = make_synthetic_batch(3)
    out = p.run_batch(batch)
    assert len(out) == 3
    for frame in out:
        assert isinstance(frame, Image.Image)
        assert frame.mode == "RGBA"


def test_filter_chain_pipeline_is_deterministic():
    p1 = FilterChainPipeline()
    p2 = FilterChainPipeline()
    batch = make_synthetic_batch(2)
    out1 = p1.run_batch(batch)
    out2 = p2.run_batch(batch)
    for a, b in zip(out1, out2):
        assert a.tobytes() == b.tobytes()


def test_filter_chain_pipeline_rejects_negative_blur_radius():
    with pytest.raises(ValueError):
        FilterChainPipeline(blur_radius=-1.0)


def test_list_pipelines_contains_shipped_defaults():
    names = list_pipelines()
    assert "filter-chain" in names
    assert "rembg" in names


def test_get_pipeline_returns_a_pipeline_instance():
    p = get_pipeline("filter-chain")
    assert isinstance(p, Pipeline)
    assert p.name == "filter-chain"


def test_get_pipeline_unknown_raises_keyerror():
    with pytest.raises(KeyError):
        get_pipeline("does-not-exist")


def test_register_pipeline_round_trip():
    class _Dummy(Pipeline):
        name = "dummy"

        def run_batch(self, frames):
            return list(frames)

    register_pipeline("dummy-test", _Dummy)
    assert "dummy-test" in list_pipelines()
    assert isinstance(get_pipeline("dummy-test"), _Dummy)


def test_register_pipeline_rejects_empty_name():
    with pytest.raises(ValueError):
        register_pipeline("", lambda: FilterChainPipeline())
