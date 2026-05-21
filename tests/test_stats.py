"""Tests for the stats module.

These are the centre of gravity for the harness: a wrong percentile or a
silently dropped warmup turns every other number in the report into a lie.
"""

import math

import pytest

from video_pipeline_benchmarker.stats import (
    discard_warmup,
    percentile,
    summarize_latencies,
)


def test_percentile_nearest_rank_p50_returns_middle_element():
    # 9 samples sorted -> rank for p50 = ceil(0.5 * 9) = 5, index 4 -> value 5.
    assert percentile([5, 2, 9, 1, 8, 3, 7, 4, 6], 50) == 5.0


def test_percentile_p99_returns_max_for_small_sample():
    # With N=10, p99 rank = ceil(0.99 * 10) = 10, index 9 -> max.
    samples = list(range(1, 11))
    assert percentile(samples, 99) == 10.0


def test_percentile_p95_correctness_against_handworked_case():
    # N=20, p95 rank = ceil(0.95 * 20) = 19, index 18 -> 19.
    samples = list(range(1, 21))
    assert percentile(samples, 95) == 19.0


def test_percentile_rejects_empty():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_percentile_rejects_out_of_range_pct():
    with pytest.raises(ValueError):
        percentile([1, 2, 3], 0)
    with pytest.raises(ValueError):
        percentile([1, 2, 3], 101)


def test_summarize_latencies_basic_shape():
    samples = [10.0, 11.0, 12.0, 13.0, 14.0]
    s = summarize_latencies(samples)
    assert s.count == 5
    assert s.min_ms == 10.0
    assert s.max_ms == 14.0
    assert s.mean_ms == pytest.approx(12.0)
    # sample stddev of [10..14] = sqrt(10/4) = sqrt(2.5)
    assert s.std_ms == pytest.approx(math.sqrt(2.5))


def test_summarize_latencies_std_zero_for_single_sample():
    s = summarize_latencies([42.0])
    assert s.std_ms == 0.0
    assert s.count == 1


def test_summarize_latencies_to_dict_round_trip_preserves_keys():
    s = summarize_latencies([1.0, 2.0, 3.0, 4.0])
    d = s.to_dict()
    for key in ("count", "mean_ms", "std_ms", "p50_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"):
        assert key in d


def test_summarize_latencies_rejects_empty():
    with pytest.raises(ValueError):
        summarize_latencies([])


def test_discard_warmup_drops_correct_count():
    assert discard_warmup([1, 2, 3, 4, 5], 2) == [3, 4, 5]


def test_discard_warmup_zero_warmup_is_identity():
    assert discard_warmup([1, 2, 3], 0) == [1, 2, 3]


def test_discard_warmup_rejects_too_aggressive_warmup():
    with pytest.raises(ValueError):
        discard_warmup([1, 2, 3], 3)
    with pytest.raises(ValueError):
        discard_warmup([1, 2, 3], 5)


def test_discard_warmup_rejects_negative_warmup():
    with pytest.raises(ValueError):
        discard_warmup([1, 2, 3], -1)
