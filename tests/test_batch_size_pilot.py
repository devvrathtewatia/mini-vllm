"""The pilot's measurements, its checks, and its support for Qwen's model type."""
import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from server.model import InferenceEngine
from study.batch_size_pilot import analyse, forced_run, make_prompts, run_at_size, run_checks, run_repeats, set_dtype

STEPS = 8


@pytest.fixture(scope="module")
def gpt2():
    return InferenceEngine(device="cpu")


@pytest.fixture(params=["gpt2", "qwen2"])
def engine(request, gpt2, monkeypatch):
    """GPT-2, and a tiny Qwen2 model with random weights (its layers, not its knowledge)."""
    if request.param == "qwen2":
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(gpt2.tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)).eval()
        monkeypatch.setattr(gpt2, "model", model)
    return gpt2


@pytest.fixture
def prompts(engine):
    return make_prompts(engine.tokenizer, 96)[:8]


@pytest.fixture
def answers(engine, prompts):
    return [engine.generate_from_ids([p], [STEPS])[0].token_ids for p in prompts]


def test_prompts_are_different_and_equally_long(gpt2):
    prompts = make_prompts(gpt2.tokenizer, 96)
    assert len({tuple(p) for p in prompts}) == 100
    assert {len(p) for p in prompts} == {96}
    with pytest.raises(ValueError):
        make_prompts(gpt2.tokenizer, 20)


def test_forced_run_follows_the_engine(engine, prompts, answers):
    run = run_at_size(engine, prompts, answers, 1, STEPS)
    assert run.tokens.tolist() == answers


@pytest.mark.parametrize("size", [3, 8])
def test_forced_run_uses_the_engines_shapes_and_values(engine, prompts, monkeypatch, size):
    """The engine and the pilot must make identical model calls at larger batch sizes too."""
    calls = []
    forward = engine.model.forward

    def spy(*args, **kwargs):
        calls.append([kwargs[k].tolist() for k in ("input_ids", "attention_mask", "position_ids")])
        return forward(*args, **kwargs)

    monkeypatch.setattr(engine.model, "forward", spy)
    own = [r.token_ids for r in engine.generate_from_ids(prompts[:size], [STEPS] * size)]
    engine_calls = calls.copy()
    calls.clear()
    run = forced_run(engine, prompts[:size], own, STEPS)
    assert run.tokens.tolist() == own
    assert calls == engine_calls


def test_context_stays_the_same_after_a_change(gpt2, prompts):
    """The model is fed the given answer, even where it would pick another token."""
    given = [[262] * STEPS]
    changed = forced_run(gpt2, prompts[:1], given, STEPS).tokens[0]
    context = prompts[0] + given[0]
    for step in range(STEPS):
        with torch.no_grad():
            logits = gpt2.model(torch.tensor([context[:len(prompts[0]) + step]])).logits[0, -1]
        assert changed[step] == logits.argmax()


def test_every_prompt_is_measured_once_when_batches_do_not_fit(engine, prompts, answers):
    run = run_at_size(engine, prompts, answers, 5, STEPS)  # 8 prompts, so the last batch wraps
    assert run.tokens.tolist() == answers                  # float32: no change expected here


def test_checks_pass_on_a_clean_engine(engine, prompts, answers):
    checks = run_checks(engine, prompts, answers, [1, 4], STEPS)
    assert [c["check"] for c in checks] == [
        "same batch twice", "same batch twice", "other neighbours", "other row"]
    assert not any(c["tokens_changed"] for c in checks)


@pytest.mark.parametrize("cause", ["same batch twice", "other neighbours", "other row"])
def test_checks_catch_other_causes(gpt2, prompts, answers, monkeypatch, cause):
    forward = gpt2.model.forward

    def broken(*args, **kwargs):
        outputs = forward(*args, **kwargs)
        ids = kwargs["input_ids"]
        rows = torch.arange(len(ids))
        favourite = {
            "same batch twice": torch.randint(0, 50000, (len(ids),)),
            "other neighbours": (ids.sum() - ids.sum(-1)) % 50000,
            "other row": rows,
        }[cause]
        outputs.logits[rows, -1, favourite] += 1e4
        return outputs

    monkeypatch.setattr(gpt2.model, "forward", broken)
    checks = run_checks(gpt2, prompts, answers, [4], STEPS)
    assert next(c for c in checks if c["check"] == cause)["tokens_changed"] > 0


def test_repeats_use_new_neighbours_every_time(engine, prompts, answers, monkeypatch):
    batches = []
    forward = engine.model.forward

    def spy(*args, **kwargs):
        if kwargs["input_ids"].shape[1] > 1:
            batches.append(tuple(tuple(row) for row in kwargs["input_ids"].tolist()))
        return forward(*args, **kwargs)

    monkeypatch.setattr(engine.model, "forward", spy)
    same, others = run_repeats(engine, prompts, answers, size=4, repeats=5, steps=2)
    assert len(set(batches[:6])) == 1 and len(set(batches[5:])) == 6
    assert {b[0] for b in batches} == {tuple(prompts[0])}
    assert (same["positions"], others["positions"]) == (5 * 4 * 2, 5 * 1 * 2)
    assert same["tokens_changed"] == others["tokens_changed"] == 0


@pytest.mark.parametrize("cause,index", [("random", 0), ("neighbours", 1)])
def test_repeats_catch_other_causes(gpt2, prompts, answers, monkeypatch, cause, index):
    forward = gpt2.model.forward

    def broken(*args, **kwargs):
        outputs = forward(*args, **kwargs)
        ids = kwargs["input_ids"]
        favourite = torch.randint(0, 50000, (1,)) if cause == "random" else (ids[1:].sum() * 7919) % 50000
        outputs.logits[:, -1, favourite] += 1e4
        return outputs

    monkeypatch.setattr(gpt2.model, "forward", broken)
    results = run_repeats(gpt2, prompts, answers, size=4, repeats=3, steps=2)
    assert results[index]["repeats_with_a_token_change"] == 3


def test_set_dtype_converts_weights_but_not_position_tables(engine):
    if not hasattr(engine.model, "model"):
        pytest.skip("GPT-2 has no rotary position table")
    set_dtype(engine, "bfloat16")
    assert {p.dtype for p in engine.model.parameters()} == {torch.bfloat16}
    assert engine.model.model.rotary_emb.inv_freq.dtype == torch.float32


def test_analysis_counts():
    # 2 prompts, 3 batch sizes, 4 steps. The second answer has only 2 real positions.
    tokens = np.array([
        [[1, 2, 3, 4], [1, 9, 3, 4], [1, 8, 3, 5]],
        [[1, 1, 7, 7], [1, 1, 8, 8], [1, 1, 9, 9]],
    ])
    margins = np.ones(tokens.shape)
    margins[0, 1, 3] = 0
    s = analyse(tokens, margins, np.array([4, 2]), [1, 2, 3], resamples=100)
    assert (s["positions"], s["positions_changed"], s["prompts_with_a_change"]) == (6, 2, 1)
    assert s["most_tokens_at_one_position"] == 3
    assert s["bits_per_1000"]["value"] == pytest.approx(1000 * (np.log2(3) + 1) / 6)
    assert s["changed_with_an_exact_tie"] == 1
    assert [r["positions_changed"] for r in s["against_first_size"]] == [0, 1, 2]
    last = s["against_first_size"][2]
    assert last["per_prompt"] == [2, 0]
    assert last["changed_per_1000"]["value"] == pytest.approx(1000 * 2 / 6)
    assert last["mean_per_500_over_prompts"] == pytest.approx((500 * 2 / 4 + 0) / 2)
    assert "prompt_share_upper_95" not in s


def test_analysis_with_no_change_gives_an_upper_limit():
    tokens = np.ones((100, 2, 5), dtype=int)
    s = analyse(tokens, np.ones(tokens.shape), np.full(100, 5), [1, 2], resamples=100)
    assert s["positions_changed"] == 0
    assert s["prompt_share_upper_95"] == pytest.approx(0.0295, abs=1e-3)
