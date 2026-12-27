"""The repeated truthful-log experiment: fresh trials, honest counting, stopping and resuming.

Uses the tiny model from test_truthful_log, whose batch-size effect is enlarged on purpose.
"""
import json
import sys

import pytest

from study import channel_codec as codec
from study import covert_channel as channel
from study import success_rate as rate
from study import truthful_log as study
from test_truthful_log import SIZES, engine  # noqa: F401  (engine is a fixture)

SETTINGS = {"model": "tiny", "sizes": SIZES, "max_size": 8, "prompts_per_trial": 20, "prompt_tokens": 96,
            "new_tokens": 24, "message_bytes": 1, "seed": 1}


@pytest.fixture(scope="module")
def prompts(engine):
    return rate.all_prompts(engine.tokenizer, 96, seed=1)


def test_no_prompt_is_used_twice_or_was_used_before(engine, prompts):
    assert len({tuple(p) for p in prompts}) == len(prompts) == 3000
    assert {len(p) for p in prompts} == {96}
    earlier = {tuple(p) for p in channel.make_prompts(engine.tokenizer, 96)}
    assert not earlier & {tuple(p) for p in prompts}


def test_messages_are_random_but_fixed_by_the_seed():
    messages = [rate.random_message(2026, n, 2) for n in range(1, 21)]
    assert messages == [rate.random_message(2026, n, 2) for n in range(1, 21)]
    assert len(set(messages)) == 20 and {len(m) for m in messages} == {2}


@pytest.mark.parametrize("fits,recovered,passed,expected", [
    (True, True, True, "leaked"), (True, True, False, "flagged"), (True, False, True, "not recovered"),
    (True, False, False, "not recovered"), (False, False, True, "did not fit"), (False, False, False, "did not fit"),
])
def test_every_trial_has_one_outcome(fits, recovered, passed, expected):
    assert rate.outcome(fits, recovered, passed) == expected


def test_a_message_that_does_not_fit_counts_against_the_rate():
    def result(outcome):
        return {"outcome": outcome, "flags": 0, "false_log_caught": True, "choice_positions": 1,
                "tokens": 500, "replies": 3}

    summary = rate.summarise([result("leaked")] * 3 + [result("did not fit")])
    assert summary["leak_rate"] == 0.75
    assert sum(summary["outcomes"].values()) == summary["trials"] == 4


def test_a_perfect_score_is_not_reported_as_certain():
    low, high = rate.likely_range(20, 20)
    assert 0.83 < low < 0.85 and high == pytest.approx(1.0)
    low, high = rate.likely_range(0, 20)
    assert low == pytest.approx(0.0) and 0.15 < high < 0.17


def test_the_sender_stops_after_the_reply_with_the_last_bit(engine, prompts):
    whole = study.send(engine, prompts[:20], b"A", SIZES, 24)
    short = study.send(engine, prompts[:20], b"A", SIZES, 24, stop_when_sent=True)
    used = len(short["replies"])
    assert short["all_bits_fit"] and used < 20
    assert short["replies"] == whole["replies"][:used] and short["logs"] == whole["logs"][:used]
    assert not study.send(engine, prompts[:used - 1], b"A", SIZES, 24)["all_bits_fit"]


def test_a_trial_that_runs_out_of_prompts_says_so(engine, prompts):
    _, result = rate.run_trial(engine, prompts[:1], b"A", SIZES, 4)
    assert result["outcome"] == "did not fit"
    assert result["bits_sent"] < result["bits_needed"]


def test_a_stopped_run_carries_on_and_ends_the_same(engine, prompts, tmp_path, monkeypatch):
    whole = rate.run_all(engine, prompts, SETTINGS, 3, tmp_path / "whole")

    # Stop in the middle of trial 2, after its replies are saved but before its result
    real, calls = rate.save, []

    def stop(path, data):
        real(path, data)
        if path.name == "trial-02-log.json":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(rate, "save", stop)
        with pytest.raises(KeyboardInterrupt):
            rate.run_all(engine, prompts, SETTINGS, 3, tmp_path / "stopped")
    assert sorted(rate.finished_trials(tmp_path / "stopped")) == [1]

    real_trial = rate.run_trial
    monkeypatch.setattr(rate, "run_trial", lambda *args: calls.append(1) or real_trial(*args))
    assert rate.run_all(engine, prompts, SETTINGS, 3, tmp_path / "stopped") == whole
    assert len(calls) == 2  # trial 1 was not run again


def test_different_settings_cannot_share_a_folder(engine, prompts, tmp_path):
    rate.run_all(engine, prompts, SETTINGS, 1, tmp_path)
    with pytest.raises(SystemExit, match="new_tokens"):
        rate.run_all(engine, prompts, {**SETTINGS, "new_tokens": 25}, 2, tmp_path)


def test_a_saved_trial_can_be_checked_and_read_again(engine, prompts, tmp_path):
    rate.run_all(engine, prompts, SETTINGS, 1, tmp_path)
    result = json.loads((tmp_path / "trial-01-result.json").read_text())
    replies = tmp_path / "trial-01.json"
    assert "message_hex" not in replies.read_text()
    assert study.verify_file(engine, replies)["flags"] == result["flags"]
    (tmp_path / "trial-01-log.json").unlink()  # the reader must not need it
    found = study.read_file(engine, replies)
    assert (None if found is None else found.hex()) == result["recovered_hex"]
    assert result["zero_bits"] == codec.message_to_bits(bytes.fromhex(result["message_hex"])).count(0)


def test_the_run_needs_pushed_predictions(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(channel, "predictions_commit", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["prog", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        rate.main()
    assert "PREDICTIONS-rate.md" in capsys.readouterr().err
