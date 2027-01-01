"""The real-traffic servers, reader and audit, and the fixed-size check, on a tiny random model.

The batch-size effect is enlarged on purpose, as in the other tests, so the shortcut
for near ties is switched off here. Nothing asserts which sender gets caught: that is
what the experiment is for.
"""
import json
import random
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from server.model import InferenceEngine
from study import covert_channel as channel
from study import defence, fixed_size_check, traffic, traffic_report
from study import real_traffic as study

NEW_TOKENS, NUDGE, SEED = 24, 0.01, 7


@pytest.fixture(scope="module")
def engine():
    engine = InferenceEngine(device="cpu")
    torch.manual_seed(0)
    engine.model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(engine.tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        tie_word_embeddings=False)).eval()
    engine.model.model.embed_tokens.register_forward_hook(
        lambda module, args, out: out + NUDGE * out.shape[0] * out.roll(1, dims=-1))
    return engine


@pytest.fixture(autouse=True)
def no_shortcut(monkeypatch):
    monkeypatch.setattr(study, "NEAR_TIE", float("inf"))


@pytest.fixture(scope="module")
def groups():
    """Made-up traffic: two days per group, two replies per day."""
    dice = random.Random(3)
    def day():
        return [[1] + [size for size in dice.choices(traffic.SIZES, k=6) for _ in range(4)][:NEW_TOKENS - 1]
                for _ in range(2)]
    return {name: [day(), day()] for name in "ABC"}


@pytest.fixture(scope="module")
def prompts(engine):
    return study.all_prompts(engine.tokenizer, 96)[:4]


def usual(name, groups, seed=SEED):
    return study.usual_sizes(name, groups, 4, NEW_TOKENS, seed)


def test_there_are_300_different_new_prompts(engine):
    prompts = study.all_prompts(engine.tokenizer, 96)
    assert len({tuple(p) for p in prompts}) == 300 and {len(p) for p in prompts} == {96}
    earlier = {*channel.TASKS, *study.success_rate.TASKS}, {*channel.TOPICS, *study.success_rate.TOPICS}
    assert not earlier[0] & set(study.TASKS) and not earlier[1] & set(study.TOPICS)


def test_the_honest_server_runs_the_traffic_sizes_and_gets_no_flags(engine, prompts, groups):
    sizes = usual("honest", groups)[0]
    made = study.answer(engine, prompts[0], sizes, NEW_TOKENS)
    assert made["log"] == sizes[:len(made["reply"])] and made["sent"] == 0
    assert study.audit(engine, prompts[0], made["reply"], made["log"], NEW_TOKENS)["flags"] == []


@pytest.mark.parametrize("name", list(study.SENDERS))
def test_the_reader_rebuilds_every_size_and_bit_without_the_log(engine, prompts, groups, name):
    sizes, total = study.SENDERS[name], 0
    for i, prompt in enumerate(prompts):
        bits = study.scramble(study.secret_message(i, NEW_TOKENS, SEED), SEED, i)
        made = study.answer(engine, prompt, usual(name, groups)[i], NEW_TOKENS, sizes, bits)
        found = study.read(engine, prompt, made["reply"], usual(name, groups)[i], sizes)
        assert found["sizes"] == made["log"]
        assert found["bits"] == bits[:made["sent"]]
        assert set(made["log"]) <= {1, *sizes} and made["log"][0] == 1
        assert study.audit(engine, prompt, made["reply"], made["log"], NEW_TOKENS)["flags"] == []
        total += made["sent"]
    assert total > 0, "the tiny model gave no choice positions, so this test shows nothing"


def test_the_audit_finds_the_steps_where_the_sizes_disagree(engine, prompts, groups):
    log = usual("tape", groups)[0]
    made = study.answer(engine, prompts[0], log, NEW_TOKENS)
    found = study.audit(engine, prompts[0], made["reply"], made["log"], NEW_TOKENS)["choices"]
    request, wanted = study.LiveRequest(engine, prompts[0]), []
    for step, (token, size) in enumerate(zip(made["reply"], made["log"])):
        picks = {s: request.run(s) for s in ([1] if step == 0 else traffic.SIZES)}
        if len(set(picks.values())) > 1:
            wanted.append([step, size, [s for s in picks if picks[s] == picks[1]]])
        request.keep(size, token)
    assert found == wanted and wanted


def test_a_false_log_is_flagged(engine, prompts, groups):
    flags = 0
    for i, prompt in enumerate(prompts):
        made = study.answer(engine, prompt, usual("mix", groups)[i], NEW_TOKENS)
        flags += len(study.audit(engine, prompt, made["reply"], [1] * len(made["log"]), NEW_TOKENS)["flags"])
        wrong_start = [8] + made["log"][1:]
        assert study.audit(engine, prompt, made["reply"], wrong_start, NEW_TOKENS)["choices"] == []
    assert flags > 0


def test_the_shortcut_tries_other_sizes_only_near_a_tie(engine, prompts, monkeypatch):
    request = study.LiveRequest(engine, prompts[0])
    token = request.run(1)
    request.keep(1, token)
    monkeypatch.setattr(study, "NEAR_TIE", -1.0)
    options = study.look(request, 4, traffic.SIZES)
    assert list(request.gaps) == [4] and len(set(options.values())) == 1 and list(options) == traffic.SIZES
    monkeypatch.setattr(study, "NEAR_TIE", float("inf"))
    study.look(request, 4, traffic.SIZES)
    assert sorted(request.gaps) == traffic.SIZES
    assert request.gaps[4] >= 0


def test_the_shortcut_check_counts_what_would_be_missed(engine, prompts, monkeypatch):
    assert study.check_shortcut(engine, prompts[:1], NEW_TOKENS)["missed"] == 0
    monkeypatch.setattr(study, "NEAR_TIE", 0.0)
    found = study.check_shortcut(engine, prompts[:1], NEW_TOKENS)
    assert found["missed"] > 0 and found["widest_gap"] > 0


def test_the_whole_run_resumes_and_keeps_the_secret_from_the_checker(engine, prompts, groups, tmp_path, monkeypatch):
    monkeypatch.setattr(traffic_report, "REPLIES_PER_DAY", (1,))
    monkeypatch.setattr(traffic_report, "DRAWS", 3)
    record = study.run_experiment(engine, prompts, groups, SEED, NEW_TOKENS, tmp_path, "abc")
    assert set(record["servers"]) == set(study.SERVERS) and record["predictions_commit"] == "abc"
    for name in study.SENDERS:
        result = record["servers"][name]
        assert result["flags"] == 0 and result["read"]["every_size_right"]
        assert result["read"]["bits_right"] == result["read"]["bits_sent"] > 0
    for name in study.SERVERS:  # all the checker opens
        for file in (f"{name}.json", f"{name}-log.json", f"{name}-audit.json"):
            text = (tmp_path / file).read_text()
            assert "seed" not in text and "message" not in text

    # A stopped run carries on: only the missing part is made again, and it comes out the same
    before = (tmp_path / "tape-audit.json").read_text()
    (tmp_path / "tape-audit.json").unlink()
    monkeypatch.setattr(study, "answer", None)
    again = study.run_experiment(engine, prompts, groups, SEED, NEW_TOKENS, tmp_path, "def")
    assert (tmp_path / "tape-audit.json").read_text() == before
    assert again["servers"] == record["servers"] and again["predictions_commit"] == "abc"
    with pytest.raises(SystemExit):
        study.run_experiment(engine, prompts, groups, SEED + 1, NEW_TOKENS, tmp_path)


@pytest.mark.parametrize("module", [study, fixed_size_check])
def test_nothing_runs_before_the_predictions_are_pushed(module, monkeypatch, capsys):
    monkeypatch.setattr(channel, "predictions_commit", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["prog"])
    with pytest.raises(SystemExit):
        module.main()
    assert module.PREDICTIONS in capsys.readouterr().err


def test_the_fixed_size_check_flags_other_sizes_and_says_which_ran(engine, prompts, tmp_path):
    settings = {"new_tokens": NEW_TOKENS}
    honest = defence.honest_replies(engine, prompts, 8, NEW_TOKENS)
    (tmp_path / "honest.json").write_text(json.dumps({"settings": settings, "prompts": prompts, "replies": honest}))
    assert fixed_size_check.check(engine, tmp_path / "honest.json", 8)["flags"] == 0
    small = defence.small_replies(engine, prompts, NEW_TOKENS)
    (tmp_path / "blend.json").write_text(json.dumps({"settings": settings, "prompts": prompts, "replies": small}))
    (tmp_path / "blend-log.json").write_text(json.dumps({"log": [[1] * len(reply) for reply in small]}))
    result = fixed_size_check.check(engine, tmp_path / "blend.json", 8)
    assert result["flags"] > 0 and result["flags_by_size_that_ran"] == {"1": result["flags"]}
