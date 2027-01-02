"""CPU-only checks for the spread sender's budget rule. No model."""
import pytest
from study import spread_rules


def test_budget_sums_to_total():
    for total in (5, 20, 40, 97):
        sched = spread_rules.schedule(20, total)
        assert sum(sched) == total
        assert len(sched) == 20
        assert all(b >= 0 for b in sched)


def test_budget_is_spread_not_front_loaded():
    sched = spread_rules.schedule(20, 40)
    # no single day may hold more than twice the even share
    assert max(sched) <= 2 * (40 // 20)


def test_budget_is_deterministic():
    assert spread_rules.schedule(20, 33) == spread_rules.schedule(20, 33)


@pytest.mark.parametrize("days, budget", [(0, 3), (-1, 3), (20, -1)])
def test_invalid_schedule_inputs_are_rejected(days, budget):
    with pytest.raises(ValueError):
        spread_rules.schedule(days, budget)
