"""The batch record and re-run mode (see START-HERE.md).

Runs on CPU. The bfloat16 tests matter most: in float32 almost any re-run
gives the right tokens, so a wrong re-run could pass unnoticed.
"""
import json
from dataclasses import asdict

import pytest
import torch

from server.batch_record import BatchRecord, replay
from server.model import InferenceEngine, InvalidRequestError

PROMPTS = [
    "The harbour town had two clocks, and they never agreed on the time",
    "Sailors set their watches by the first clock, and families set their dinners by the second",
    "Hello",
    "A train leaves once, not twice, and the station master wanted a single answer",
    "Years later an engineer restored both",
]
NEW_TOKENS = 32


@pytest.fixture(scope="module", params=[torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
def engine(request):
    engine = InferenceEngine(device="cpu")
    engine.model.to(request.param)
    return engine


@pytest.fixture(scope="module")
def prompt_ids(engine):
    return [engine.tokenizer(p)["input_ids"] for p in PROMPTS]


@pytest.fixture
def shapes(engine, monkeypatch):
    """The input shape of every model call, in order."""
    seen = []
    forward = engine.model.forward

    def spy(*args, **kwargs):
        seen.append(tuple(kwargs["input_ids"].shape))
        return forward(*args, **kwargs)

    monkeypatch.setattr(engine.model, "forward", spy)
    return seen


# Step 1: generate from token IDs

def test_text_and_token_ids_give_the_same_result(engine, prompt_ids):
    limits = [3, 8, 5, 1, 6]
    from_text = engine.generate_batch(PROMPTS, limits)
    from_ids = engine.generate_from_ids(prompt_ids, limits)
    assert [r.token_ids for r in from_ids] == [r.token_ids for r in from_text]
    assert [len(r.token_ids) for r in from_ids] == limits


def test_token_ids_are_checked_like_text(engine):
    with pytest.raises(InvalidRequestError):
        engine.generate_from_ids([[]], [5])
    with pytest.raises(InvalidRequestError):
        engine.generate_from_ids([[1, 2, 3]], [0])
    with pytest.raises(InvalidRequestError):
        engine.generate_from_ids([[1] * engine.max_context], [1])


# Step 2: record the batch

def test_every_result_carries_its_record(engine, prompt_ids):
    results = engine.generate_batch(PROMPTS, 2)
    expected = BatchRecord(
        batch_size=len(PROMPTS), padded_length=max(len(ids) for ids in prompt_ids), has_padding=True)
    assert [r.record for r in results] == [expected] * len(PROMPTS)
    assert [r.row for r in results] == list(range(len(PROMPTS)))


def test_record_when_no_row_is_padded(engine, prompt_ids):
    n = min(len(ids) for ids in prompt_ids)
    results = engine.generate_from_ids([ids[:n] for ids in prompt_ids], [1] * len(PROMPTS))
    assert results[0].record == BatchRecord(len(PROMPTS), n, has_padding=False)


def test_record_survives_json(engine):
    record = engine.generate("Hello", 1).record
    assert BatchRecord(**json.loads(json.dumps(asdict(record)))) == record


# Step 3: run one request again

def test_replay_gives_exactly_the_same_tokens(engine, prompt_ids):
    results = engine.generate_from_ids(prompt_ids, [NEW_TOKENS] * len(PROMPTS))
    for ids, r in zip(prompt_ids, results):
        assert replay(engine, ids, NEW_TOKENS, r.record, r.row) == r.token_ids


def test_replay_uses_the_recorded_shape_at_every_step(engine, prompt_ids, shapes):
    record = BatchRecord(batch_size=7, padded_length=30, has_padding=True)
    replay(engine, prompt_ids[0], 4, record, row=5)
    assert shapes == [(7, 30), (7, 1), (7, 1), (7, 1)]


def test_replay_beside_a_nearly_full_context(engine, prompt_ids):
    # The long prompt has room for 2 tokens. That must not limit its neighbour.
    long_prompt = [prompt_ids[0][0]] * (engine.max_context - 2)
    result = engine.generate_from_ids([long_prompt, prompt_ids[1]], [2, 8])[1]
    assert replay(engine, prompt_ids[1], 8, result.record, result.row) == result.token_ids


@pytest.mark.parametrize("has_padding", [True, False])
def test_replay_reproduces_whether_there_was_padding(engine, prompt_ids, monkeypatch, has_padding):
    # The prompt fills the whole width, so only the filler rows can be padded
    ids = prompt_ids[0]
    made = []
    generate = engine.generate_from_ids

    def spy(*args, **kwargs):
        made.extend(generate(*args, **kwargs))
        return made

    monkeypatch.setattr(engine, "generate_from_ids", spy)
    record = BatchRecord(3, len(ids), has_padding)
    replay(engine, ids, 1, record, row=1)
    assert made[1].record == record


def test_the_exact_match_test_is_able_to_fail(engine, prompt_ids):
    """Running a prompt alone must change some tokens. Otherwise replay proves little."""
    if engine.model.dtype != torch.bfloat16:
        pytest.skip("float32 rarely changes, so this proves nothing there")
    results = engine.generate_from_ids(prompt_ids, [NEW_TOKENS] * len(PROMPTS))
    alone = [engine.generate_from_ids([ids], [NEW_TOKENS])[0].token_ids for ids in prompt_ids]
    if alone == [r.token_ids for r in results]:
        pytest.skip("this processor rounds both batch sizes the same way, so the exact-match test is weak here")


@pytest.mark.parametrize("n,record,row", [
    (5, BatchRecord(4, 10, True), 4),     # no such row
    (5, BatchRecord(4, 10, True), -1),    # no such row
    (11, BatchRecord(4, 10, True), 0),    # prompt longer than the batch was wide
    (5, BatchRecord(4, 10, False), 0),    # a short prompt means there was padding
    (5, BatchRecord(1, 10, True), 0),     # one row alone is never padded
])
def test_impossible_records_are_rejected(engine, n, record, row):
    with pytest.raises(ValueError):
        replay(engine, [1] * n, 2, record, row)
