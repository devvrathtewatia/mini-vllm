"""The three log rules, the live request and the truthful-log experiment.

The rule tests need no model. The rest builds a tiny random Qwen2 and makes the
batch-size effect larger on purpose, so the tests give the same answer on every
machine. How large the real effect is, only the real run can say.
"""
import json
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study import log_rules as rules
from study import truthful_log as study

SIZES = [8, 1]
MESSAGE, COUNT, NEW_TOKENS, NUDGE = b"A", 12, 24, 0.01
AGREE, DIFFER = {8: 220, 1: 220}, {8: 915, 1: 220}


# --- the three functions you write, tested without a model ---

@pytest.mark.parametrize("usual", SIZES)
def test_with_nothing_to_send_the_sender_runs_the_usual_size(usual):
    assert rules.pick_size(None, DIFFER, usual) == usual
    assert rules.pick_size(None, AGREE, usual) == usual


@pytest.mark.parametrize("usual", SIZES)
@pytest.mark.parametrize("bit", [0, 1])
def test_where_the_sizes_agree_the_sender_runs_the_usual_size(usual, bit):
    assert rules.pick_size(bit, AGREE, usual) == usual


@pytest.mark.parametrize("usual", SIZES)
@pytest.mark.parametrize("bit", [0, 1])
def test_the_token_the_sender_shows_reads_back_as_the_bit(usual, bit):
    size = rules.pick_size(bit, DIFFER, usual)
    assert codec.read_bit(DIFFER[size], DIFFER, SIZES) == bit


@pytest.mark.parametrize("usual", SIZES)
@pytest.mark.parametrize("options", [AGREE, DIFFER])
@pytest.mark.parametrize("bit", [None, 0, 1])
def test_the_reader_works_out_the_size_the_sender_used(usual, options, bit):
    size = rules.pick_size(bit, options, usual)
    assert rules.work_out_size(options[size], options, usual) == size


@pytest.mark.parametrize("usual", SIZES)
def test_a_token_neither_size_picks_means_the_usual_size(usual):
    assert rules.work_out_size(99999, DIFFER, usual) == usual


@pytest.mark.parametrize("log", [[8, 8, 8], [8, 1, 8], [1, 5, 2]])
def test_a_log_with_one_allowed_size_per_token_is_possible(log):
    assert rules.log_is_possible(log, [5, 6, 7], 8) is True


@pytest.mark.parametrize("log", [[], [8, 8], [8, 8, 8, 8], [8, 0, 8], [8, -1, 8], [8, 9, 8],
                                 [8, None, 8], [8, "8", 8], [8, 1.5, 8]])
def test_any_other_log_is_impossible(log):
    assert rules.log_is_possible(log, [5, 6, 7], 8) is False


# --- the live request and the servers, on a tiny random Qwen2 ---

@pytest.fixture(scope="module")
def engine():
    engine = InferenceEngine(device="cpu")
    torch.manual_seed(0)
    engine.model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(engine.tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        tie_word_embeddings=False)).eval()
    # Every pass is nudged by its number of rows, which changes its scores and what it adds to the cache
    engine.model.model.embed_tokens.register_forward_hook(
        lambda module, args, out: out + NUDGE * out.shape[0] * out.roll(1, dims=-1))
    return engine


@pytest.fixture(scope="module")
def prompts(engine):
    return channel.make_prompts(engine.tokenizer, 96)


@pytest.fixture(scope="module")
def sent(engine, prompts):
    result = study.send(engine, prompts[:COUNT], MESSAGE, SIZES, NEW_TOKENS)
    assert result["all_bits_fit"], "the tiny model gave too few choice positions for this test"
    return result


def rows_run(engine, monkeypatch, run):
    seen, real = [], engine.model.forward

    def forward(*args, **kwargs):
        seen.append(kwargs["input_ids"].shape[0])
        return real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(engine.model, "forward", forward)
        run()
    return seen


@pytest.mark.parametrize("size", [1, 4, 8])
def test_a_live_request_at_one_size_matches_the_engine(engine, prompts, size):
    for prompt in prompts[:3]:
        reply, log = study.make_reply(engine, prompt, lambda request: size, NEW_TOKENS)
        assert reply == engine.generate_from_ids([prompt] * size, [NEW_TOKENS] * size)[0].token_ids
        assert log == [size] * len(reply)


def test_a_size_that_is_tried_but_not_kept_leaves_no_trace(engine, prompts):
    plain, trying = (study.LiveRequest(engine, prompts[0]) for _ in range(2))
    for size in [8, 1, 1, 8, 1]:
        token = plain.run(size)
        for tried in SIZES:
            trying.run(tried)
        assert trying.run(size) == token
        plain.keep(size, token)
        trying.keep(size, token)
    # The caches must match to the last bit, not only the tokens
    for a, b in zip(plain._kept, trying._kept):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_the_log_is_the_rows_that_were_really_run(engine, prompts, monkeypatch):
    logs = []
    seen = rows_run(engine, monkeypatch, lambda: logs.extend(
        study.busy_replies(engine, prompts[:3], SIZES, NEW_TOKENS)[1]))
    assert seen == [size for log in logs for size in log]
    assert set(seen) == set(SIZES)


def test_the_verifier_runs_exactly_the_logged_sizes(engine, prompts, monkeypatch):
    replies, logs = study.busy_replies(engine, prompts[:3], SIZES, NEW_TOKENS)
    seen = rows_run(engine, monkeypatch, lambda: study.verify(
        engine, prompts[:3], replies, logs, 8, NEW_TOKENS))
    assert seen == [size for log in logs for size in log]


def test_true_logs_from_servers_that_hide_nothing_get_no_flags(engine, prompts):
    busy = study.busy_replies(engine, prompts[:COUNT], SIZES, NEW_TOKENS)
    steady = study.defence.honest_replies(engine, prompts[:COUNT], 8, NEW_TOKENS)
    for replies, logs in (busy, (steady, [[8] * len(r) for r in steady])):
        assert study.verify(engine, prompts[:COUNT], replies, logs, 8, NEW_TOKENS)["flags"] == 0


def test_the_reader_rebuilds_the_senders_steps_without_a_log(engine, prompts, sent):
    traces, worked_out = study.read(engine, prompts[:COUNT], sent["replies"], SIZES)
    assert worked_out == sent["logs"]
    assert traces == sent["traces"]
    assert channel.decode(traces, SIZES) == MESSAGE


def test_a_false_log_is_flagged(engine, prompts, sent):
    false = [[8] * len(reply) for reply in sent["replies"]]
    assert false != sent["logs"]
    assert study.verify(engine, prompts[:COUNT], sent["replies"], false, 8, NEW_TOKENS)["flags"] > 0


def test_a_changed_token_is_flagged_at_its_step(engine, prompts):
    replies, logs = study.busy_replies(engine, prompts[:2], SIZES, NEW_TOKENS)
    replies[1][3] = (replies[1][3] + 1) % 1000
    steps = study.verify(engine, prompts[:2], replies, logs, 8, NEW_TOKENS)["flagged_steps"]
    assert steps[0] == [] and steps[1][0] == 3


def test_an_impossible_log_flags_the_whole_reply_and_runs_nothing(engine, prompts, monkeypatch):
    results = []
    seen = rows_run(engine, monkeypatch, lambda: results.append(study.verify(
        engine, prompts[:3], [[5, 6, 7], [5, 6], []], [[8, 8], [8, 100000], [8]], 8, NEW_TOKENS)))
    assert seen == []
    assert results[0]["flagged_steps"] == [[0, 1, 2], [0, 1], [0]]
    assert results[0]["impossible_logs"] == 3


def test_a_missing_reply_or_log_is_an_error(engine, prompts):
    with pytest.raises(ValueError):
        study.verify(engine, prompts[:2], [[5], [5]], [[8]], 8, NEW_TOKENS)


# --- the whole experiment ---

def test_the_whole_experiment_and_its_saved_files_agree(engine, prompts, tmp_path):
    prompts = prompts[:4]
    record = study.run_experiment(engine, prompts, MESSAGE, SIZES, 8, tmp_path)
    study.print_record(record)
    assert set(record["servers"]) == set(study.SERVERS)

    again = study.verify_file(engine, tmp_path / "busy.json")
    assert again == {k: v for k, v in record["servers"]["busy"].items() if k != "steps_per_logged_size"}

    # The reader must manage with no log at all, and no file may name the message
    for name in study.SERVERS:
        assert "message" not in (tmp_path / f"{name}.json").read_text()
        (tmp_path / f"{name}-log.json").unlink()
    found = study.read_file(engine, tmp_path / "sender.json")
    assert (None if found is None else found.hex()) == record["message"]["recovered_hex"]


def test_replies_and_logs_are_saved_apart(engine, prompts, tmp_path):
    study.run_experiment(engine, prompts[:2], MESSAGE, SIZES, 4, tmp_path)
    data = json.loads((tmp_path / "sender.json").read_text())
    log = json.loads((tmp_path / "sender-log.json").read_text())
    assert set(data) == {"settings", "prompts", "replies"} and set(log) == {"log"}


def test_the_experiment_needs_pushed_predictions(monkeypatch, capsys):
    monkeypatch.setattr(channel, "predictions_commit", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["prog"])
    with pytest.raises(SystemExit):
        study.main()
    assert "PREDICTIONS-log.md" in capsys.readouterr().err
