"""Greedy decoding must match Hugging Face, alone and in a batch.

Runs on CPU in float32. In lower precision a different batch shape can change
near-tied logits, so exact equality is not expected there.
"""
import pytest

from server.model import InferenceEngine, InvalidRequestError

PROMPTS = [
    "Hello",
    "The future of AI is",
    "Explain in one line why testing matters for software",
    "Once upon a time in a faraway land there lived a king who had three daughters, and",
]


@pytest.fixture(scope="module")
def engine():
    return InferenceEngine(device="cpu")


def hf_tokens(engine, prompt, max_new_tokens, eos_token_id=None):
    inputs = engine.tokenizer(prompt, return_tensors="pt")
    output = engine.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=engine.eos_token_id if eos_token_id is None else eos_token_id,
        pad_token_id=engine.pad_token_id,
    )
    return output[0, inputs["input_ids"].shape[1]:].tolist()


@pytest.mark.parametrize("prompt", PROMPTS)
def test_single_matches_hugging_face(engine, prompt):
    assert engine.generate(prompt, 30).token_ids == hf_tokens(engine, prompt, 30)


def test_batch_of_different_lengths_matches_hugging_face(engine):
    results = engine.generate_batch(PROMPTS, 30)
    assert [r.token_ids for r in results] == [hf_tokens(engine, p, 30) for p in PROMPTS]


def test_each_sequence_keeps_its_own_limit(engine):
    limits = [1, 25, 7, 12]
    results = engine.generate_batch(PROMPTS, limits)
    for prompt, limit, result in zip(PROMPTS, limits, results):
        assert len(result.token_ids) == limit
        assert result.token_ids == hf_tokens(engine, prompt, limit)
        assert result.finish_reason == "length"


def test_eos_stops_only_the_sequence_that_produced_it(engine, monkeypatch):
    # GPT-2 rarely emits its real EOS, so treat a token from one output as EOS
    free_run = [hf_tokens(engine, p, 20) for p in PROMPTS]
    eos = next(t for t in free_run[1] if t not in free_run[2])
    monkeypatch.setattr(engine, "eos_token_id", eos)

    results = engine.generate_batch(PROMPTS, 20)
    assert [r.token_ids for r in results] == [hf_tokens(engine, p, 20, eos) for p in PROMPTS]
    assert results[1].finish_reason == "stop"
    assert results[1].token_ids.count(eos) == 1
    assert engine.tokenizer.decode(results[1].token_ids[:-1]) == results[1].text
    assert results[2].finish_reason == "length"


def test_long_finished_sequence_does_not_break_a_running_one(engine):
    # The finished row's filler tokens would pass position 1023 if left unclamped
    long_prompt = engine.tokenizer.decode(engine.tokenizer("word " * 1010)["input_ids"][:1010])
    n = len(engine.tokenizer(long_prompt)["input_ids"])
    results = engine.generate_batch([long_prompt, "Hello"], [engine.max_context - n, 40])
    assert results[1].token_ids == hf_tokens(engine, "Hello", 40)


@pytest.mark.parametrize("prompt,limit", [("", 5), ("Hello", 0), ("Hello", -1), ("Hello", 1024), ("word " * 2000, 1)])
def test_impossible_requests_are_rejected(engine, prompt, limit):
    with pytest.raises(InvalidRequestError):
        engine.validate(prompt, limit)


def test_request_that_exactly_fills_the_context_is_allowed(engine):
    n = len(engine.tokenizer("Hello")["input_ids"])
    engine.validate("Hello", engine.max_context - n)
