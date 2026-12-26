"""The channel harness, its controls, and a real round trip on a tiny model.

The harness logic is tested with a stand-in decoder, so it is fast and
deterministic. One test builds a tiny random Qwen2 and runs the real model path.
"""
import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study.batch_size_pilot import set_dtype

SIZES = [1, 8]


# --- the four functions you write, tested without a model ---

def test_message_survives_a_round_trip():
    for message in (b"", b"A", b"hi", bytes(range(10))):
        assert codec.bits_to_message(codec.message_to_bits(message)) == message


def test_bits_are_zeroes_and_ones():
    assert set(codec.message_to_bits(b"hi")) <= {0, 1}


def test_a_bit_survives_choose_then_read():
    options = {1: 220, 8: 915}
    for bit in (0, 1):
        size = codec.choose_size(bit, options, SIZES)
        assert size in SIZES
        assert codec.read_bit(options[size], options, SIZES) == bit


def test_too_few_bits_is_not_a_valid_message():
    with pytest.raises(Exception):
        codec.bits_to_message([0, 1, 0])


def test_read_bit_copes_with_an_unexpected_token():
    options = {1: 220, 8: 915}
    bit = codec.read_bit(99999, options, SIZES)  # neither candidate
    assert bit in (0, 1)  # must not raise


# --- the harness, with a stand-in decoder so the tests stay fast ---

class FakeDecoder:
    """Picks tokens from the running history, so the two sizes sometimes differ.

    It depends only on the tokens seen so far, so a reader fed the same tokens
    sees exactly the same options. The engine argument is ignored.
    """
    vocab = 997

    def __init__(self, engine, prompt_ids, sizes):
        self.hist = list(prompt_ids)
        self.sizes = list(sizes)

    def options(self):
        base = sum(self.hist)
        if base % 5 == 0:
            return {s: (base * 7 + s) % self.vocab for s in self.sizes}
        token = (base * 7) % self.vocab
        return {s: token for s in self.sizes}

    def advance(self, token):
        self.hist.append(token)


def fake_prompts():
    return [[i, i + 2, i + 5, i + 1, i + 9] for i in range(16)]


def test_sender_and_reader_see_the_same_steps():
    prompt = [3, 4, 5, 6]
    bits = iter([1, 0, 1, 1, 0, 1])
    decide = lambda step, o: (channel.default_size(SIZES) if not channel.is_choice(o, SIZES)
                              else codec.choose_size(next(bits, 0), o, SIZES))
    emitted, sent = channel.generate_trace(None, prompt, decide, SIZES, 40, -1, FakeDecoder)
    read = channel.replay_trace(None, prompt, emitted, SIZES, FakeDecoder)
    assert sent == read


def test_choice_positions_exist():
    _, trace = channel.generate_trace(None, [5, 5, 5], lambda s, o: channel.default_size(SIZES),
                                      SIZES, 40, -1, FakeDecoder)
    assert sum(channel.is_choice(o, SIZES) for o, _ in trace) > 0


def test_hide_and_recover():
    sent = channel.send(None, fake_prompts(), b"\x2a", SIZES, 48, -1, decoder_cls=FakeDecoder)
    assert sent["all_bits_fit"]
    assert channel.decode(sent["traces"], SIZES) == b"\x2a"


def test_clean_replies_carry_no_message():
    traces = [channel.generate_trace(None, p, lambda s, o: channel.default_size(SIZES),
                                     SIZES, 48, -1, FakeDecoder)[1] for p in fake_prompts()]
    assert channel.decode(traces, SIZES) != b"\x2a"


def test_the_wrong_bit_convention_does_not_recover():
    sent = channel.send(None, fake_prompts(), b"\x2a", SIZES, 48, -1, decoder_cls=FakeDecoder)
    assert channel.decode(sent["traces"], SIZES, flip=True) != b"\x2a"


def test_the_wrong_prompts_do_not_recover():
    prompts = fake_prompts()
    sent = channel.send(None, prompts, b"\x2a", SIZES, 48, -1, decoder_cls=FakeDecoder)
    wrong = prompts[1:] + prompts[:1]
    traces = [channel.replay_trace(None, wrong[i], sent["replies"][i], SIZES, FakeDecoder)
              for i in range(len(prompts))]
    assert channel.decode(traces, SIZES) != b"\x2a"


def test_a_raising_reader_does_not_crash_the_run(monkeypatch):
    def boom(token, options, sizes):
        raise RuntimeError("careful reader")
    monkeypatch.setattr(codec, "read_bit", boom)
    _, trace = channel.generate_trace(None, [5, 5, 5], lambda s, o: channel.default_size(SIZES),
                                      SIZES, 20, -1, FakeDecoder)
    assert all(b == 0 for b in channel.read_bits(trace, SIZES))  # caught, read as 0


# --- one real round trip on a tiny random Qwen2 ---

@pytest.fixture(scope="module")
def tiny_engine():
    engine = InferenceEngine(device="cpu")
    torch.manual_seed(0)
    engine.model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(engine.tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        tie_word_embeddings=True)).eval()
    set_dtype(engine, "bfloat16")
    return engine


def test_the_real_model_path_runs_and_stays_in_sync(tiny_engine):
    prompts = channel.make_prompts(tiny_engine.tokenizer, 96)[:4]
    eos = tiny_engine.eos_token_id
    sent = channel.send(tiny_engine, prompts, b"\x2a", SIZES, 12, eos)
    # The reader, re-running from the replies, sees the same steps the sender did.
    for prompt, reply, trace in zip(prompts, sent["replies"], sent["traces"]):
        assert channel.replay_trace(tiny_engine, prompt, reply, SIZES) == trace
    # Whatever the capacity, the controls must not surface the hidden message.
    assert channel.decode(sent["traces"], SIZES, flip=True) != b"\x2a"
    wrong = prompts[1:] + prompts[:1]
    wt = [channel.replay_trace(tiny_engine, wrong[i], sent["replies"][i], SIZES) for i in range(len(prompts))]
    assert channel.decode(wt, SIZES) != b"\x2a"


# --- the reader is honest: it works from the replies, not the sender's record ---

def test_the_reader_recovers_from_the_replies_alone():
    prompts = fake_prompts()
    sent = channel.send(None, prompts, b"\x2a", SIZES, 48, -1, decoder_cls=FakeDecoder)
    rc = channel.read_and_control(None, prompts, sent["replies"], SIZES, 48, -1, decoder_cls=FakeDecoder)
    assert rc["recovered"] == b"\x2a"


def test_a_changed_reply_is_not_an_exact_recovery():
    prompts = fake_prompts()
    sent = channel.send(None, prompts, b"\x2a", SIZES, 48, -1, decoder_cls=FakeDecoder)
    replies = [list(r) for r in sent["replies"]]
    replies[0][3] = (replies[0][3] + 1) % FakeDecoder.vocab  # change one emitted token
    rc = channel.read_and_control(None, prompts, replies, SIZES, 48, -1, decoder_cls=FakeDecoder)
    assert rc["recovered"] != b"\x2a"


def test_replies_are_saved_before_the_controls_run(tiny_engine, tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("stop after saving the replies")
    monkeypatch.setattr(channel, "read_and_control", boom)
    prompts = channel.make_prompts(tiny_engine.tokenizer, 96)[:2]
    with pytest.raises(RuntimeError):
        channel.run_experiment(tiny_engine, prompts, b"\x2a", SIZES, 4, tmp_path)
    assert (tmp_path / "replies.json").exists()  # saved before the control crashed
    assert not (tmp_path / "summary.json").exists()


def test_run_experiment_recovery_comes_from_the_reader(tiny_engine, tmp_path):
    prompts = channel.make_prompts(tiny_engine.tokenizer, 96)[:3]
    record, rc = channel.run_experiment(tiny_engine, prompts, b"\x2a", SIZES, 10, tmp_path)
    # The summary's recovery is exactly what the honest reader got from the replies.
    assert record["result"]["recovered_hex"] == (rc["recovered"].hex()
                                                  if rc["recovered"] is not None else None)
    assert record["result"]["reader_matched_sender"] is True
