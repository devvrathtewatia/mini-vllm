"""CPU-only round-trip checks for the spread sender's per-day channel. No model."""
import random
from types import SimpleNamespace
import pytest
from study import real_traffic, spread_traffic as S, spread_rules, truthful_log


def _run(nsteps):
    reply = [{s: 10 for s in range(1, 9)}]
    for _ in range(nsteps - 1):
        cand = {s: (10 if s % 2 == 1 else 20) for s in range(1, 9)}
        cand[1] = 10
        reply.append(cand)
    return reply


def _synthetic(replies, per_day):
    naturals, options = [], []
    for r in range(replies):
        n = 10 + r
        options.append(_run(n))
        naturals.append([1] + [2] * (n - 1))
    return naturals, options


def test_round_trip_and_per_day_budget():
    per_day, replies = 2, 6
    days = replies // per_day
    naturals, options = _synthetic(replies, per_day)
    rng = random.Random(1)
    payload = [rng.randint(0, 1) for _ in range(200)]
    assert set(payload) == {0, 1}
    for total in (days, days * 2, 5):
        budgets = spread_rules.schedule(days, total)
        sent, ss = S.send_run(naturals, options, payload, budgets, per_day)
        toks = [x["tokens"] for x in sent]
        read, _ = S.read_run(naturals, options, toks, budgets, per_day)
        rbits = [b for x in read for b in x["bits"]]
        assert rbits == payload[:len(rbits)]
        assert len(rbits) == ss.bit_index
        assert [x["sizes"] for x in read] == [x["sizes"] for x in sent]
        over = [0] * days
        for ri, (x, nat) in enumerate(zip(sent, naturals)):
            over[ri // per_day] += sum(1 for st, (sz, u) in enumerate(zip(x["sizes"], nat)) if st and sz != u)
        assert all(o <= b for o, b in zip(over, budgets))


def test_zero_budget_day_would_not_round_trip_is_rejected_by_runner():
    groups = {"C": [[[]] for _ in range(20)]}
    with pytest.raises(SystemExit, match="leaves some day with 0 overrides"):
        S.run_experiment(None, [None] * 20, groups, 0, 0, 1, None, "commit", 5)


def test_model_sender_and_reader_share_day_resets_and_stop_points(monkeypatch):
    maps = [_run(4)[0]]
    choice = {s: (10 if s % 2 else 20) for s in range(1, 9)}
    choice[1] = 10
    maps.extend([dict(choice) for _ in range(3)])

    class FakeRequest:
        def __init__(self, engine, prompt):
            self.options = prompt
            self.step = 0
            self.log = []

        def run(self, size):
            return self.options[self.step][size]

        def keep(self, size, token):
            self.log.append(size)
            self.step += 1

    monkeypatch.setattr(truthful_log, "LiveRequest", FakeRequest)
    monkeypatch.setattr(real_traffic, "look", lambda request, usual, sizes: request.options[request.step])
    engine = SimpleNamespace(eos_token_id=-1)
    natural = [1, 2, 2, 2]
    required = [0, 1, 0, 1, 0, 1, 0, 1]
    budgets, per_day = [1, 1], 2
    sender_state = S._SpreadState(budgets, per_day)
    made = []
    for reply_index in range(4):
        made.append(S._answer_spread(engine, reply_index, maps, natural, list(range(1, 9)),
                                     required, sender_state, len(natural)))

    reader_state = S._SpreadState(budgets, per_day)
    decoded = []
    for reply_index, item in enumerate(made):
        decoded.append(S._read_spread(engine, reply_index, maps, item["reply"], natural,
                                      list(range(1, 9)), reader_state))

    assert sender_state.overrides == reader_state.overrides == 2
    assert sender_state.forced_steps == reader_state.forced_steps == [(0, 1), (2, 2)]
    assert [bit for item in decoded for bit in item["bits"]] == required[:sender_state.bit_index]
    assert [item["sizes"] for item in decoded] == [item["log"] for item in made]
