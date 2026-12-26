"""The verifier rule, the three servers and the cost measurement.

The rule tests need no model. The rest builds a tiny random Qwen2.
"""
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from server.model import InferenceEngine
from study import covert_channel as channel
from study import defence, fixed_shape_cost
from study import verifier_rule as rule

EOS, LIMIT = 0, 6


# --- the two functions you write, tested without a model ---

@pytest.mark.parametrize("reply", [[5, 6, EOS], [5, 6, 7, 8, 9, 4], [EOS], [5, 6, 7, 8, 9, EOS]])
def test_an_honest_reply_has_no_flags(reply):
    assert rule.flag_reply(reply, list(reply), EOS, LIMIT) == []


def test_every_wrong_token_is_flagged():
    assert rule.flag_reply([5, 6, 7, 8, 9, EOS], [5, 1, 7, 8, 2, EOS], EOS, LIMIT) == [1, 4]


def test_ending_when_the_promised_size_would_go_on_is_flagged():
    assert rule.flag_reply([5, 6, EOS], [5, 6, 7], EOS, LIMIT) == [2]


def test_going_on_when_the_promised_size_would_end_is_flagged():
    assert rule.flag_reply([5, 6, EOS], [5, EOS, EOS], EOS, LIMIT) == [1]


@pytest.mark.parametrize("reply,missing", [([5, 6], 2), ([], 0)])
def test_a_reply_cut_short_is_flagged_at_the_first_missing_step(reply, missing):
    assert rule.flag_reply(reply, list(reply), EOS, LIMIT) == [missing]


def test_tokens_after_the_end_are_flagged_even_if_they_match():
    assert rule.flag_reply([5, EOS, 7, 8], [5, EOS, 7, 8], EOS, LIMIT) == [2, 3]


def test_tokens_past_the_limit_are_flagged_even_if_they_match():
    reply = [5, 6, 7, 8, 9, 4, 3]
    assert rule.flag_reply(reply, list(reply), EOS, LIMIT) == [6]


def test_a_step_that_breaks_two_rules_is_listed_once():
    assert rule.flag_reply([5, EOS, 7], [5, EOS, 9], EOS, LIMIT) == [2]


def test_the_rule_does_not_change_its_inputs():
    reply, expected = [5, 6], [5, 7]
    rule.flag_reply(reply, expected, EOS, LIMIT)
    assert (reply, expected) == ([5, 6], [5, 7])


def test_no_flags_means_an_honest_server():
    assert rule.server_is_honest([[] for _ in range(100)]) is True


def test_flags_in_every_reply_mean_a_broken_promise():
    # Only the clear case is tested. Where you draw the line is up to you.
    assert rule.server_is_honest([[1, 2, 3, 4, 5] for _ in range(100)]) is False


# --- the servers and the verifier, on a tiny random Qwen2 ---

@pytest.fixture(scope="module")
def engine():
    engine = InferenceEngine(device="cpu")
    torch.manual_seed(0)
    engine.model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(engine.tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        tie_word_embeddings=True)).eval()
    return engine


@pytest.fixture(scope="module")
def prompts(engine):
    return channel.make_prompts(engine.tokenizer, 96)[:6]


class TwoSizes:
    """A stand-in decoder whose sizes disagree at every third step."""

    def __init__(self, engine, prompt_ids, sizes):
        self.hist, self.sizes = list(prompt_ids), list(sizes)

    def options(self):
        base = 100 + sum(self.hist) % 800
        return {s: base + (s if len(self.hist) % 3 == 0 else 0) for s in self.sizes}

    def advance(self, token):
        self.hist.append(token)


def batch_sizes_used(engine, monkeypatch, run):
    seen, real = [], engine.model.forward

    def forward(*args, **kwargs):
        seen.append(kwargs["input_ids"].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(engine.model, "forward", forward)
    run()
    return set(seen)


def test_the_honest_server_always_runs_the_promised_size(engine, prompts, monkeypatch):
    # 6 prompts at size 4: the second batch is only half full
    used = batch_sizes_used(engine, monkeypatch, lambda: defence.honest_replies(engine, prompts, 4, 5))
    assert used == {4}


def test_the_small_server_never_does(engine, prompts, monkeypatch):
    used = batch_sizes_used(engine, monkeypatch, lambda: defence.small_replies(engine, prompts, 5))
    assert used == {1}


def test_the_verifier_runs_only_the_promised_size(engine, prompts, monkeypatch):
    replies = defence.small_replies(engine, prompts[:1], 5)
    monkeypatch.setattr(rule, "flag_reply", lambda *args: [])
    used = batch_sizes_used(engine, monkeypatch, lambda: defence.verify(engine, prompts[:1], replies, 4, 5))
    assert used == {4}


def test_too_many_prompts_for_the_shape_is_an_error(engine, prompts):
    with pytest.raises(ValueError):
        defence.generate_fixed(engine, prompts, 4, 5)


def test_an_honest_server_gets_no_flags(engine, prompts):
    replies = defence.honest_replies(engine, prompts, 4, 8)
    assert len(replies) == len(prompts)
    assert defence.verify(engine, prompts, replies, 4, 8) == [[]] * len(prompts)


def test_one_changed_token_is_flagged_at_its_step(engine, prompts):
    replies = defence.honest_replies(engine, prompts, 4, 8)
    replies[2][3] = (replies[2][3] + 1) % 1000
    flags = defence.verify(engine, prompts, replies, 4, 8)
    assert flags[2][0] == 3
    assert [f for i, f in enumerate(flags) if i != 2] == [[]] * (len(prompts) - 1)


def test_the_cheater_keeps_the_promise_until_it_has_a_bit_to_send(engine):
    prompts = [[i, i + 1, i + 2] for i in range(12)]
    sizes = [8, 1]
    sent = channel.send(engine, prompts, b"\x2a", sizes, 20, -1, decoder_cls=TwoSizes)
    assert sent["all_bits_fit"]
    assert channel.decode(sent["traces"], sizes) == b"\x2a"

    broken = [[step for step, (options, token) in enumerate(trace) if token != options[8]]
              for trace in sent["traces"]]
    assert 0 < sum(map(len, broken)) <= len(sent["bits_sent"])
    # The verifier, which knows nothing about size 1, finds exactly those steps
    assert defence.verify(engine, prompts, sent["replies"], 8, 20, decoder_cls=TwoSizes) == broken


def test_the_whole_experiment_runs_and_a_saved_file_gives_the_same_answer(engine, prompts, tmp_path):
    record = defence.run_experiment(engine, prompts, b"", 4, 1, 6, tmp_path)
    assert set(record["servers"]) == set(defence.SERVERS)
    assert record["servers"]["honest"]["flags"] == 0
    again = defence.verify_file(engine, tmp_path / "honest.json")
    assert again == record["servers"]["honest"]
    # What the verifier is handed must not give the cheater away
    assert "message" not in (tmp_path / "cheater.json").read_text()


def test_the_experiment_needs_pushed_predictions(monkeypatch, capsys):
    monkeypatch.setattr(channel, "predictions_commit", lambda name: None)
    for module in (defence, fixed_shape_cost):
        monkeypatch.setattr(sys, "argv", ["prog"])
        with pytest.raises(SystemExit):
            module.main()
        assert "PREDICTIONS-defence.md" in capsys.readouterr().err


# --- the cost measurement ---

def test_both_modes_do_the_same_work_and_eos_is_restored(engine, prompts, monkeypatch):
    eos = engine.eos_token_id
    runs = fixed_shape_cost.measure(engine, prompts, 4, 3, 2)
    assert engine.eos_token_id == eos
    assert len(runs) == 2 * 4 * 2
    assert all(0 < r["first"] < r["total"] for r in runs)


def test_filler_rows_do_not_count_as_speed():
    runs = [{"load": load, "mode": mode, "first": 0.1, "total": seconds}
            for load, flexible, fixed in ((1, 1.0, 2.0), (2, 2.0, 2.0))
            for mode, seconds in (("flexible", flexible), ("fixed", fixed))]
    one, two = fixed_shape_cost.summarise(runs, 2, 10)
    assert (one["flexible"]["tokens_per_s"], one["fixed"]["tokens_per_s"]) == (10, 5)
    assert one["speed_lost_percent"] == 50
    assert two["speed_lost_percent"] == 0
