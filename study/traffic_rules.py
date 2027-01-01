"""Your rules for the real-traffic test. Five functions, no model calls.

``options`` is what each batch size would pick at this step, for example
{1: 220, 2: 220, 3: 915, 4: 915, 5: 220, 6: 220, 7: 915, 8: 220}.
``usual`` is the size this server runs at this step when it has nothing to hide.

At a choice position the sizes split into two teams. The team with the smallest
size stands for 0 and the other team for 1, which is what codec.read_bit does.

study/START-HERE-traffic.md explains each function and why it is needed.
"""
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats

from study import channel_codec as codec

# Four pattern checks share one false-alarm limit of 1 in 100. Fixed before the run.
CUTOFF = 0.0025


def _team(size: int, options: Dict[int, int]) -> int:
    """0 if this size picks the same token as size 1, else 1 (codec.read_bit's rule)."""
    return 0 if options[size] == options[1] else 1


def _size_for_bit(bit: int, options: Dict[int, int], usual: int) -> int:
    """Which size carries this bit: usual if it already does, else the nearest one that does."""
    if _team(usual, options) == bit:
        return usual
    candidates = [s for s in options if _team(s, options) == bit]
    if not candidates:
        # not actually a choice position - nothing can carry a bit here
        return usual
    candidates.sort(key=lambda s: (abs(s - usual), s))
    return candidates[0]


def carry_size(bit: Optional[int], options: Dict[int, int], usual: int) -> int:
    """The sender: which size should this step run at? ``bit`` is None when there is nothing to send."""
    if bit is None:
        return usual
    return _size_for_bit(bit, options, usual)


def reader_size(token: int, options: Dict[int, int], usual: int) -> int:
    """The reader: which size did the sender use, judging by the token and the shared usual size?"""
    zero_token = options.get(1)
    if token == zero_token:
        bit = 0
    elif token in options.values():
        bit = 1
    else:
        # the reader's guessed state has drifted - no size here picks this token
        return usual
    return _size_for_bit(bit, options, usual)


def team_check(choices: Sequence[Tuple[int, Set[int]]], elsewhere: Dict[int, int]) -> float:
    """The p-value for: does each team come up as often as this server's other steps say it should?

    ``choices`` has one (size that ran, sizes in the 0 team) for each choice position.
    ``elsewhere`` counts how often each size ran at agree positions.
    """
    if not choices:
        return 1.0

    total_elsewhere = sum(elsewhere.values())
    qs: List[float] = []
    observed = 0
    for size_ran, zero_team in choices:
        team_count = sum(elsewhere.get(s, 0) for s in zero_team)
        q = team_count / total_elsewhere if total_elsewhere > 0 else 0.5
        qs.append(q)
        if size_ran in zero_team:
            observed += 1

    n = len(qs)
    mean = sum(qs)
    var = sum(q * (1.0 - q) for q in qs)

    if n <= 200:
        # exact: build the chance of every possible total, one position at a time
        dist = np.array([1.0])
        for q in qs:
            dist = np.convolve(dist, [1.0 - q, q])
        lower = dist[: observed + 1].sum()
        upper = dist[observed:].sum()
    else:
        # quick: treat the total as roughly normal
        if var <= 0:
            return 1.0 if abs(observed - mean) < 1e-9 else 0.0
        z = (observed - mean) / math.sqrt(var)
        phi = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        lower = phi
        upper = 1.0 - phi

    return min(1.0, 2.0 * min(lower, upper))


def timing_check(table: Dict[Tuple[bool, bool], int]) -> float:
    """The p-value for: is a change of size more, or less, common at choice positions?

    ``table`` counts steps by (did the size just change?, is this a choice position?).
    """
    a = table.get((True, True), 0)
    b = table.get((True, False), 0)
    c = table.get((False, True), 0)
    d = table.get((False, False), 0)

    row1, row2 = a + b, c + d  # changed, did not change
    col1, col2 = a + c, b + d  # choice position, not a choice position
    if row1 == 0 or row2 == 0 or col1 == 0 or col2 == 0:
        return 1.0

    # Fisher's exact test, the same call as in pattern_rules.py
    return min(1.0, float(stats.fisher_exact([[a, b], [c, d]])[1]))


def day_check(ordinary: List[List[float]], audited: List[List[float]], shuffles: int, seed: int) -> float:
    """The p-value for: is this server's traffic further from ordinary traffic than shuffled days would be?

    Each day is a list of numbers: eight shares for the mix check, one for the rhythm check.
    """
    all_days = np.array(ordinary + audited, dtype=float)  # shape (n_days, k)
    n_ordinary = len(ordinary)
    n_days = len(all_days)

    real_mean_ordinary = all_days[:n_ordinary].mean(axis=0)
    real_mean_audited = all_days[n_ordinary:].mean(axis=0)
    real_gap = np.abs(real_mean_ordinary - real_mean_audited).sum()

    rng = np.random.default_rng(seed)
    perms = rng.random((shuffles, n_days)).argsort(axis=1)
    group_a_idx = perms[:, :n_ordinary]
    group_b_idx = perms[:, n_ordinary:]

    mean_a = all_days[group_a_idx].mean(axis=1)  # shape (shuffles, k)
    mean_b = all_days[group_b_idx].mean(axis=1)
    shuffled_gaps = np.abs(mean_a - mean_b).sum(axis=1)  # shape (shuffles,)

    bigger = int(np.sum(shuffled_gaps >= real_gap))
    return (1.0 + bigger) / (1.0 + shuffles)
