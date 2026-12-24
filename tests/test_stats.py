import pytest

from benchmark.stats import format_ms, min_samples, percentile


def test_percentile_is_always_a_measured_value():
    values = [float(v) for v in range(100, 0, -1)]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 99) == 99


def test_small_samples_are_refused_instead_of_extrapolated():
    # statistics.quantiles reported a p95 of 128 for these three values
    assert percentile([100.0, 110.0, 120.0], 95) is None
    assert percentile([1.0] * 19, 95) is None
    assert percentile([1.0] * 20, 95) == 1.0
    assert percentile([], 50) is None
    assert "at least 20" in format_ms(None, 95)


def test_minimum_sample_sizes():
    assert [min_samples(q) for q in (50, 90, 95, 99)] == [2, 10, 20, 100]


@pytest.mark.parametrize("q", [0, 100, -5])
def test_percentile_outside_range_is_an_error(q):
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], q)
