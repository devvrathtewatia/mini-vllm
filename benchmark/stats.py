"""Percentiles for benchmark results."""
import math
from typing import List, Optional


def min_samples(q: float) -> int:
    """Fewest samples for which at least one lies above the q-th percentile rank.

    20 for p95 and 100 for p99. This is a floor, not a guarantee of a stable
    value: at the floor, the result depends on only one or two slow requests.
    """
    return math.ceil(round(100 / (100 - q), 9))


def percentile(values: List[float], q: float) -> Optional[float]:
    """Nearest-rank percentile, for q above 0 and below 100.

    Returns the smallest measured value that is at least as large as q% of all
    values, so the result is always a latency that really happened. Returns None
    when there are fewer than min_samples(q) values.
    """
    if not 0 < q < 100:
        raise ValueError("q must be between 0 and 100")
    if len(values) < min_samples(q):
        return None
    rank = math.ceil(round(q * len(values) / 100, 9))
    return sorted(values)[rank - 1]


def format_ms(value: Optional[float], q: float) -> str:
    if value is None:
        return f"n/a (needs at least {min_samples(q)} successful requests)"
    return f"{value:.2f} ms"
