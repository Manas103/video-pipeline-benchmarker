"""Tests for the memory probes.

CUDA paths are mocked so the test suite runs on a CPU-only host.
"""

from unittest.mock import patch

from video_pipeline_benchmarker import memory as mem_mod
from video_pipeline_benchmarker.memory import (
    MemorySample,
    current_rss_bytes,
    cuda_available,
    read_cuda_peak,
    reset_cuda_peak,
    sample_memory,
)


def test_current_rss_bytes_returns_positive_int():
    rss = current_rss_bytes()
    assert isinstance(rss, int)
    assert rss > 0


def test_cuda_available_caches_result():
    # Reset cache, then call twice and confirm only the first does real work.
    mem_mod._cuda_cache.clear()
    first = cuda_available()
    second = cuda_available()
    assert first == second
    assert "result" in mem_mod._cuda_cache


def test_read_cuda_peak_returns_none_on_cpu_host():
    mem_mod._cuda_cache.clear()
    mem_mod._cuda_cache["result"] = False  # force "no CUDA" verdict
    assert read_cuda_peak() is None


def test_reset_cuda_peak_is_noop_without_cuda():
    mem_mod._cuda_cache.clear()
    mem_mod._cuda_cache["result"] = False
    reset_cuda_peak()  # must not raise


def test_sample_memory_returns_memorysample_with_int_rss():
    s = sample_memory()
    assert isinstance(s, MemorySample)
    assert isinstance(s.rss_bytes, int)
    assert s.rss_bytes > 0


def test_sample_memory_cuda_field_none_when_cuda_absent():
    mem_mod._cuda_cache.clear()
    mem_mod._cuda_cache["result"] = False
    s = sample_memory()
    assert s.cuda_peak_bytes is None


def test_cuda_available_false_when_torch_import_fails():
    mem_mod._cuda_cache.clear()
    # Patch builtins.__import__ for the duration; the test makes sure the
    # ImportError branch in cuda_available is exercised.
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("synthetic")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_import):
        assert cuda_available() is False
