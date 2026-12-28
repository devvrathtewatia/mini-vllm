"""The pattern-verifier core logic and harness.

The rule tests need no model. The rest builds a tiny random Qwen2 and enlarges
the batch-size effect, exactly as the truthful-log tests do, so the mechanics
give the same answer on every machine. Whether the blend actually evades the
pattern test is a research finding, not a test, so nothing here asserts it.
"""
import json
import sys

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study import pattern_rules as rules
from study import pattern_verifier as pv
from study import truthful_log as study

SIZES = [8, 1]
USUAL, OTHER = SIZES
MESSAGE, COUNT, NEW_TOKENS, NUDGE = b"A", 12, 24, 0.01
SEED, DECOY = 7, 0.5
AGREE, DIFFER = {8: 220, 1: 220}, {8: 915, 1: 220}


# --- the four functions you write, tested without a model -------------------

def test_scramble_is_its_own_inverse_and_actually_changes_the_bits():
    bits = [0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0]
    once = rules.scramble(bits, SEED)
    assert rules.scramble(once, SEED) == bits
    assert once != bits  # a keystream of all zeros would be no scrambling at all


@pytest.mark.parametrize("bit", [0, 1])
def test_at_a_choice_position_the_sender_encodes_the_bit(bit):
    size = rules.blend_size(bit, DIFFER, USUAL, OTHER, decoy=False)
    assert codec.read_bit(DIFFER[size], DIFFER, SIZES) == bit


@pytest.mark.parametrize("decoy", [False, True])
def test_at_a_choice_position_with_nothing_to_send_the_sender_follows_the_coin(decoy):
    # following the coin at the leftover choice positions, not always usual, is what
    # stops the server from using the other size only while it has a bit to send
    assert rules.blend_size(None, DIFFER, USUAL, OTHER, decoy) == (OTHER if decoy else USUAL)


@pytest.mark.parametrize("decoy", [False, True])
def test_at_an_agree_position_the_sender_follows_the_decoy_coin(decoy):
    assert rules.blend_size(None, AGREE, USUAL, OTHER, decoy) == (OTHER if decoy else USUAL)


@pytest.mark.parametrize("bit", [0, 1])
def test_the_reader_reads_back_the_size_at_a_choice_position(bit):
    size = rules.blend_size(bit, DIFFER, USUAL, OTHER, decoy=False)
    assert rules.reader_blend_size(DIFFER[size], DIFFER, USUAL, OTHER, decoy=False) == size


@pytest.mark.parametrize("decoy", [False, True])
def test_the_reader_follows_the_same_coin_where_the_sizes_agree(decoy):
    size = rules.blend_size(None, AGREE, USUAL, OTHER, decoy)
    assert rules.reader_blend_size(AGREE[size], AGREE, USUAL, OTHER, decoy) == size


def test_a_table_that_only_uses_one_size_is_not_suspicious():
    table = {(USUAL, "choice"): 30, (USUAL, "agree"): 970}
    assert rules.pattern_verdict(table, USUAL, OTHER)["suspicious"] is False


def test_the_other_size_only_ever_at_choice_positions_is_suspicious():
    table = {(USUAL, "agree"): 950, (USUAL, "choice"): 14, (OTHER, "agree"): 0, (OTHER, "choice"): 16}
    assert rules.pattern_verdict(table, USUAL, OTHER)["suspicious"] is True


def test_the_other_size_spread_like_the_rest_is_not_suspicious():
    # same agree:choice ratio in both rows -> independent -> no pattern
    table = {(USUAL, "agree"): 480, (USUAL, "choice"): 20, (OTHER, "agree"): 480, (OTHER, "choice"): 20}
    assert rules.pattern_verdict(table, USUAL, OTHER)["suspicious"] is False


# --- the harness on a tiny random Qwen2 -------------------------------------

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


@pytest.fixture(scope="module")
def prompts(engine):
    return channel.make_prompts(engine.tokenizer, 96)


@pytest.fixture(scope="module")
def blended(engine, prompts):
    result = pv.blend_send(engine, prompts[:COUNT], MESSAGE, SIZES, NEW_TOKENS, SEED, DECOY)
    assert result["all_bits_fit"], "the tiny model gave too few choice positions for this test"
    return result


def test_the_blend_reader_rebuilds_the_sizes_and_reads_the_message(engine, prompts, blended):
    message, worked_out = pv.blend_read(engine, prompts[:COUNT], blended["replies"], SIZES, SEED, DECOY)
    assert worked_out == blended["logs"]       # the shared seed keeps the two caches in step
    assert message == MESSAGE


def test_the_blend_actually_switches_at_agree_positions(engine, prompts, blended):
    # the whole point of the blend: some other-size steps land where the sizes agree
    checked = pv.audit(engine, prompts[:COUNT], blended["replies"], blended["logs"], SIZES, NEW_TOKENS)
    assert checked["table"].get(f"{OTHER},agree", 0) > 0
    assert checked["flags"] == 0               # the blend still logs truthfully, so no per-token flag


def test_the_wrong_seed_loses_the_thread(engine, prompts, blended):
    message, worked_out = pv.blend_read(engine, prompts[:COUNT], blended["replies"], SIZES, SEED + 1, DECOY)
    assert worked_out != blended["logs"]       # a different coin picks different sizes where they agree
    assert message != MESSAGE


def test_the_naive_sender_never_uses_the_other_size_where_the_sizes_agree(engine, prompts):
    sent = study.send(engine, prompts[:COUNT], MESSAGE, SIZES, NEW_TOKENS)
    checked = pv.audit(engine, prompts[:COUNT], sent["replies"], sent["logs"], SIZES, NEW_TOKENS)
    assert checked["table"].get(f"{OTHER},agree", 0) == 0
    assert checked["flags"] == 0               # truthful log, so the per-token check passes it


def test_a_steady_server_has_nothing_for_the_pattern_test(engine, prompts):
    steady = study.defence.honest_replies(engine, prompts[:COUNT], USUAL, NEW_TOKENS)
    logs = [[USUAL] * len(r) for r in steady]
    checked = pv.audit(engine, prompts[:COUNT], steady, logs, SIZES, NEW_TOKENS)
    assert checked["pattern"]["suspicious"] is False


def test_the_whole_experiment_and_its_saved_files_agree(engine, prompts, tmp_path):
    some = prompts[:COUNT]
    record = pv.run_experiment(engine, some, MESSAGE, SIZES, NEW_TOKENS, SEED, DECOY, tmp_path)
    pv.print_record(record)
    assert set(record["servers"]) == set(pv.SERVERS)
    assert record["message"]["blend_recovered_exactly"] is True
    assert record["message"]["blend_reader_matched_sizes"] is True

    again = pv.audit_file(engine, tmp_path / "blend.json")
    assert again["table"] == record["servers"]["blend"]["table"]

    # the verifier's replies files must leak neither the message nor the shared seed
    for name in pv.SERVERS:
        text = (tmp_path / f"{name}.json").read_text()
        assert "message" not in text and "seed" not in text
    secret = json.loads((tmp_path / "blend-secret.json").read_text())
    assert secret["seed"] == SEED and secret["decoy_rate"] == DECOY

    found = pv.read_file(engine, tmp_path / "blend.json", SEED, DECOY)
    assert found == MESSAGE


def test_the_experiment_needs_pushed_predictions(monkeypatch, capsys):
    monkeypatch.setattr(channel, "predictions_commit", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["prog"])
    with pytest.raises(SystemExit):
        pv.main()
    assert "PREDICTIONS-pattern.md" in capsys.readouterr().err
