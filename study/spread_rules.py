"""Per-day override budget for the spread adaptive sender (Dev's rule)."""
from __future__ import annotations
from typing import List


def day_budget(day: int, total_days: int, total_budget: int) -> int:
    if total_days <= 0:
        raise ValueError(f"total_days must be positive, got {total_days}")
    if total_budget < 0:
        raise ValueError(f"total_budget must not be negative, got {total_budget}")
    if not (0 <= day < total_days):
        raise ValueError(f"day {day} is out of range for total_days={total_days}")
    through_this_day = (total_budget * (day + 1)) // total_days
    through_previous_day = (total_budget * day) // total_days
    return through_this_day - through_previous_day


def schedule(total_days: int, total_budget: int) -> List[int]:
    if total_days <= 0:
        raise ValueError(f"total_days must be positive, got {total_days}")
    if total_budget < 0:
        raise ValueError(f"total_budget must not be negative, got {total_budget}")
    return [day_budget(d, total_days, total_budget) for d in range(total_days)]
