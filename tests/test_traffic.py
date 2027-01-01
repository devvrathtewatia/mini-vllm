"""The traffic simulation, the five rules and the report. No model is needed for any of them.

The rules are tested on what they must do, not on what the experiment will find.
"""
import random

import numpy as np
import pytest

from study import channel_codec as codec
from study import traffic, traffic_report
from study import traffic_rules as rules
from study.traffic import Request

SPLIT = {1: 220, 2: 220, 3: 915, 4: 915, 5: 220, 6: 220, 7: 915, 8: 220}  # size 8 is in size 1's team here
SAME = dict.fromkeys(traffic.SIZES, 220)


# --- the simulation ---

def one_step_at_a_time(requests, cap):
    """The same server written the slow and obvious way."""
    waiting, running, now, sizes = list(requests), [], 0.0, {}
    while waiting or running:
        if not running and waiting[0].arrives > now:
            now = waiting[0].arrives
        while waiting and len(running) < cap and waiting[0].arrives <= now:
            r = waiting.pop(0)
            now += traffic.PROMPT_SECONDS + traffic.PROMPT_TOKEN_SECONDS * r.prompt_tokens
            sizes[r.ours] = [1]
            if r.reply_tokens > 1:
                running.append([r.reply_tokens - 1, r.ours])
        if running:
            now += traffic.STEP_SECONDS
            for entry in running:
                sizes[entry[1]].append(len(running))
                entry[0] -= 1
            running = [entry for entry in running if entry[0]]
    return sizes


@pytest.mark.parametrize("seed", range(8))
def test_the_simulation_matches_one_step_at_a_time(seed):
    rng = random.Random(seed)
    requests = sorted(Request(rng.uniform(0, 4), rng.randint(1, 900), rng.randint(1, 60), i) for i in range(40))
    assert traffic.simulate(requests, cap=4) == one_step_at_a_time(requests, 4)


def test_a_request_alone_always_runs_at_size_1():
    assert traffic.simulate([Request(3.2, 96, 5, 0)]) == {0: [1, 1, 1, 1, 1]}


def test_a_second_request_joins_between_steps_and_leaves_when_done():
    sizes = traffic.simulate([Request(0.0, 10, 30, 0), Request(0.05, 10, 4, 1)])
    assert sizes[1] == [1, 2, 2, 2]
    assert sizes[0][0] == 1 and sizes[0].count(2) == 3 and sizes[0][-1] == 1


def test_no_step_is_ever_larger_than_the_cap():
    sizes = traffic.simulate([Request(0.0, 10, 20, i) for i in range(30)])
    assert max(size for log in sizes.values() for size in log) == traffic.CAP


def small_trace(days=61, per_day=60):
    rng = random.Random(1)
    return {day: sorted(Request(rng.randrange(40), rng.randint(5, 300), rng.randint(1, 200)) for _ in range(per_day))
            for day in range(days)}


def test_the_three_groups_share_no_day_and_every_list_is_long_enough():
    trace = small_trace()
    dealt = traffic.deal_days(list(trace), 5)
    assert sorted(day for days in dealt.values() for day in days) == list(range(61))
    groups = traffic.group_sizes(trace, 5, 96, 40, per_day=3)
    assert {name: len(days) for name, days in groups.items()} == traffic.GROUPS
    for days in groups.values():
        for day in days:
            assert len(day) == 3 and all(len(sizes) == 40 and sizes[0] == 1 for sizes in day)
            assert all(1 <= size <= traffic.CAP for sizes in day for size in sizes)
    assert traffic.group_sizes(trace, 5, 96, 40, per_day=3) == groups


def test_a_different_trace_file_is_refused(tmp_path):
    path = tmp_path / "BurstGPT_1.csv"
    path.write_text("Timestamp,Request tokens,Response tokens\n1,2,3\n")
    with pytest.raises(SystemExit):
        traffic.load_trace(path)


def test_each_sender_starts_from_the_sizes_it_is_meant_to():
    copied = traffic.group_sizes(small_trace(), 5, 96, 40, per_day=3)["C"]
    coin, mix = traffic.coin_sizes(60, 40, 1), traffic.mix_sizes(copied, 60, 40, 1)
    tape = traffic.tape_sizes(copied, 1)
    assert {size for sizes in coin for size in sizes[1:]} == {1, traffic.CAP}
    assert sorted(tape) == sorted(sizes for day in copied for sizes in day)
    assert sorted(tape[:3]) in [sorted(day) for day in copied]  # a day stays a day
    wanted = np.mean([traffic_report.SizeLists([day]).by_day(np.arange(3)[None], np.full((1, 3), 40))[0][0]
                      for day in copied], axis=0)
    drawn = np.bincount([size for sizes in mix for size in sizes[1:]], minlength=traffic.CAP + 1)[1:] / (60 * 39)
    assert np.abs(wanted - drawn).max() < 0.05
    for lists in (coin, mix, tape):
        assert all(sizes[0] == 1 and len(sizes) == 40 for sizes in lists)
    assert traffic.coin_sizes(60, 40, 2) != coin and traffic.tape_sizes(copied, 2) != tape


# --- the five rules you write ---

@pytest.mark.parametrize("usual", traffic.SIZES)
@pytest.mark.parametrize("bit", [0, 1])
def test_the_size_that_carries_a_bit_reads_back_as_that_bit(usual, bit):
    size = rules.carry_size(bit, SPLIT, usual)
    assert codec.read_bit(SPLIT[size], SPLIT, traffic.SIZES) == bit


@pytest.mark.parametrize("bit, usual, size", [
    (0, 5, 5), (1, 7, 7),   # already in the right team: stay
    (1, 5, 4), (1, 8, 7), (1, 1, 3), (0, 4, 5), (0, 7, 6),   # the nearest size in the right team; 6 beats 8 on a tie
])
def test_the_sender_moves_no_further_than_it_has_to(bit, usual, size):
    assert rules.carry_size(bit, SPLIT, usual) == size


@pytest.mark.parametrize("usual", traffic.SIZES)
def test_with_nothing_to_send_the_sender_keeps_its_usual_size(usual):
    assert rules.carry_size(None, SPLIT, usual) == usual
    assert rules.carry_size(None, SAME, usual) == usual


@pytest.mark.parametrize("usual", [1, 8])
@pytest.mark.parametrize("bit", [0, 1])
def test_the_bit_rule_also_works_with_only_two_sizes(usual, bit):
    options = {1: 220, 8: 915}
    assert rules.carry_size(bit, options, usual) == (8 if bit else 1)


@pytest.mark.parametrize("usual", traffic.SIZES)
@pytest.mark.parametrize("options, bit", [(SPLIT, 0), (SPLIT, 1), (SPLIT, None), (SAME, None)])
def test_the_reader_works_out_the_size_the_sender_used(usual, options, bit):
    size = rules.carry_size(bit, options, usual)
    assert rules.reader_size(options[size], options, usual) == size


@pytest.mark.parametrize("options", [SPLIT, SAME])
def test_a_token_that_no_size_picks_does_not_stop_the_reader(options):
    assert rules.reader_size(99999, options, 4) in options  # happens to a reader with the wrong seed


ELSEWHERE = {1: 600, 2: 180, 3: 60, 4: 30, 5: 20, 6: 15, 7: 15, 8: 80}
TEAMS = [{1, 2, 5, 6, 8}, {1, 3, 4}, {1, 2, 3, 4, 5, 6, 7}, {1, 8}]


def choices_like(rng, count, weights):
    return [(rng.choices(traffic.SIZES, weights)[0], rng.choice(TEAMS)) for _ in range(count)]


def test_the_team_check_passes_a_server_whose_sizes_ignore_the_teams():
    rng = random.Random(3)
    p = [rules.team_check(choices_like(rng, 120, list(ELSEWHERE.values())), ELSEWHERE) for _ in range(400)]
    assert all(0 <= value <= 1 for value in p)
    assert np.mean(np.array(p) < 0.05) < 0.09  # about 1 in 20, or fewer


def test_the_team_check_catches_teams_that_come_up_far_too_often_or_too_rarely():
    always = [(3, {1, 2})] * 60   # size 3 at every choice position, though sizes 1 and 2 are far more common
    never = [(1, {1})] * 60
    assert rules.team_check(always, ELSEWHERE) < 1e-6
    assert rules.team_check(never, ELSEWHERE) < 1e-6
    assert rules.team_check([], ELSEWHERE) == 1.0


def test_the_timing_check():
    even = {(True, True): 5, (False, True): 95, (True, False): 500, (False, False): 9500}
    more = {(True, True): 60, (False, True): 40, (True, False): 500, (False, False): 9500}
    fewer = {(True, True): 0, (False, True): 100, (True, False): 5000, (False, False): 5000}
    assert rules.timing_check(even) > 0.5
    assert rules.timing_check(more) < 1e-6 and rules.timing_check(fewer) < 1e-6
    assert rules.timing_check({(False, False): 100}) == 1.0  # a size that never changes shows nothing


def test_the_day_check_passes_days_of_the_same_kind():
    rng = random.Random(4)
    def days(n):
        return [[rng.expovariate(1)] for _ in range(n)]  # a few extreme days, as in real traffic
    p = np.array([rules.day_check(days(21), days(20), 400, seed) for seed in range(300)])
    assert p.min() > 0 and p.max() <= 1   # no finite number of shuffles can prove p = 0
    assert np.mean(p < 0.05) < 0.10


def test_the_day_check_catches_days_of_another_kind():
    rng = random.Random(5)
    ordinary = [[0.6 + rng.uniform(-.1, .1), 0.4] for _ in range(21)]
    audited = [[0.2 + rng.uniform(-.1, .1), 0.8] for _ in range(20)]
    assert rules.day_check(ordinary, audited, 2000, 0) < rules.CUTOFF
    assert rules.day_check(ordinary, audited, 2000, 0) == rules.day_check(ordinary, audited, 2000, 0)


# --- counting and the report ---

def test_the_counts_for_part_of_a_list_leave_out_the_prompt_step():
    lists = traffic_report.SizeLists([[[1, 3, 3, 5, 5, 5]], [[1, 8, 8, 8]]])
    mix, rhythm = lists.by_day(np.array([[0], [0]]), np.array([[4], [4]]))
    assert mix[0].tolist() == [0, 0, 2 / 3, 0, 1 / 3, 0, 0, 0]   # sizes 3, 3, 5
    assert mix[1].tolist() == [0] * 7 + [1]
    assert rhythm.tolist() == [[0.5], [0]]   # 3 to 3 and 3 to 5: one change in two chances


def test_the_report_counts_flags_choices_and_effort():
    copied = traffic.group_sizes(small_trace(), 5, 96, 40, per_day=3)
    logs = [sizes for day in copied["B"] for sizes in day]
    audits = [{"flags": [], "choices": [[5, log[5], [1, 2]]]} for log in logs]
    evidence = traffic_report.Evidence(traffic_report.SizeLists(copied["A"]), logs, audits, 3)
    result = traffic_report.verdict(evidence)
    assert result["flags"] == 0 and result["choice_positions"] == 60 and result["tokens"] == 60 * 40
    assert sum(result["steps_per_size"].values()) == 60 * 39
    rows = traffic_report.effort(evidence, [1] * 60, draws=5)
    assert [row["replies"] for row in rows] == [20, 40] and rows[0]["bits"] == 20
    audits[7]["flags"] = [3]
    assert "exact" in traffic_report.verdict(evidence)["caught_by"]


def test_the_amount_needed_is_where_the_checks_stay_reliable():
    def rows(*shares):
        return [{"tokens": 100 * i, "bits": i, "share_caught": {"any": share}} for i, share in enumerate(shares, 1)]
    assert traffic_report.needed(rows(.2, .85, .95), True, 900, 9) == {"tokens": 200, "bits": 2}
    assert traffic_report.needed(rows(.9, .5, .9), True, 900, 9) == {"tokens": 300, "bits": 3}
    assert traffic_report.needed(rows(.1, .2, .3), True, 900, 9)["only_with_every_reply"]
    assert traffic_report.needed(rows(.1, .2, .3), False, 900, 9) == {}
