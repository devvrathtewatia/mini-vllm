"""The follow-up's scoring, its comparison of hidden states, and its use of the first run."""
import json
import sys

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from server.model import InferenceEngine
from study import batch_size_pilot, final_layer_followup as followup
from study.batch_size_pilot import forced_run, make_prompts, run_at_size, set_dtype
from study.final_layer_followup import FinalLayerProbe, compare_with_first_run, measure_size, summarise

STEPS = 4


@pytest.fixture(scope="module")
def engine():
    """A tiny Qwen2 model with random weights and a shared input and output embedding, like Qwen2.5-0.5B."""
    engine = InferenceEngine(device="cpu")
    torch.manual_seed(0)
    engine.model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(engine.tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        tie_word_embeddings=True)).eval()
    set_dtype(engine, "bfloat16")
    return engine


@pytest.fixture(scope="module")
def prompts(engine):
    return make_prompts(engine.tokenizer, 96)[:8]


@pytest.fixture(scope="module")
def answers(engine, prompts):
    return [engine.generate_from_ids([p], [STEPS])[0].token_ids for p in prompts]


def test_probe_leaves_the_model_and_its_results_alone(engine, prompts, answers):
    before = {k: v.clone() for k, v in engine.model.state_dict().items()}
    plain = forced_run(engine, prompts[:3], answers[:3], STEPS)
    with FinalLayerProbe(engine.model, 8) as probe:
        watched = forced_run(engine, prompts[:3], answers[:3], STEPS)
        scored, _ = probe.take()
    for a, b in zip(plain, watched):
        assert (a == b).all()
    assert (scored.choice[:, 0] == plain.tokens).all()
    assert (scored.top_scores[:, 0, :, 0] == plain.score).all()
    after = engine.model.state_dict()
    assert all(torch.equal(v, after[k]) and v.dtype == after[k].dtype for k, v in before.items())
    assert engine.model.lm_head.weight is engine.model.model.embed_tokens.weight
    assert not engine.model.lm_head._forward_hooks


def test_float32_scores_come_from_the_same_hidden_states(engine, prompts, answers):
    with FinalLayerProbe(engine.model, 8) as probe:
        forced_run(engine, prompts[:3], answers[:3], STEPS)
        scored, hidden = probe.take()
    weight = engine.model.lm_head.weight.double()
    exact = (hidden.double() @ weight.T).topk(2)
    assert np.allclose(scored.top_scores[:, 2], exact.values.detach().numpy(), atol=1e-5)
    assert (scored.top_ids[:, 2, :, 0] == exact.indices[..., 0].numpy()).all()
    assert (scored.choice[:, 2] == scored.top_ids[:, 2, :, 0]).all()


def test_fixed_shape_is_the_same_at_every_batch_size(engine, prompts, answers, monkeypatch):
    shapes = []
    linear = torch.nn.functional.linear
    monkeypatch.setattr(followup.F, "linear", lambda x, w, b=None: (shapes.append(tuple(x.shape)), linear(x, w, b))[1])
    with FinalLayerProbe(engine.model, 8) as probe:
        shapes.clear()
        for size in (1, 5, 8):
            probe._score(None, (torch.zeros(size, 1, 64, dtype=torch.bfloat16),),
                         torch.zeros(size, 1, 10, dtype=torch.bfloat16))
    assert set(shapes) == {(8, 64)}


def test_measuring_a_size_matches_the_pilot(engine, prompts, answers):
    pilot = run_at_size(engine, prompts, answers, 3, STEPS)  # 8 prompts, so the last batch wraps
    first = {"lengths": np.full(8, STEPS), "tokens": pilot.tokens[:, None],
             "scores": pilot.score[:, None], "margins": pilot.margin[:, None]}
    with FinalLayerProbe(engine.model, 8) as probe:
        scored, gap, states = measure_size(engine, probe, prompts, answers, 3, STEPS, None)
        assert set(compare_with_first_run(scored, first, 0).values()) == {0}
        assert states.shape == (8, STEPS, 64) and not gap.any()

        moved = states.clone()
        moved[7, 2, 5] += 1.0
        _, gap, _ = measure_size(engine, probe, prompts, answers, 3, STEPS, moved)
    assert np.argwhere(gap).tolist() == [[7, 2]]
    first["tokens"][4, 0, 1] += 1
    assert compare_with_first_run(scored, first, 0)["tokens_different"] == 1


def test_summary_separates_the_scorings():
    # 1 prompt, 2 sizes, 3 scorings, 4 steps, of which only the first 3 are real
    choice = np.ones((1, 2, 3, 4), dtype=int)
    choice[0, 1, 0] = [2, 2, 1, 9]  # as_run changes at steps 0 and 1
    choice[0, 1, 1] = [2, 1, 1, 9]  # fixed float16 only at step 0
    choice[0, 1, 2] = [1, 2, 2, 9]  # fixed float32 at step 1, and newly at step 2
    top = np.zeros((1, 2, 3, 4, 2))
    top[..., 0] = 1
    top[0, 0, 0, 0] = 1             # an exact tie in as_run at step 0
    gaps = np.zeros((1, 2, 4))
    gaps[0, 1] = [0, 0.5, 0, 7]
    s = summarise(choice, top, gaps, np.array([3]), [1, 2], resamples=10)
    assert [s["scorings"][n]["positions_changed"] for n in followup.SCORINGS] == [2, 1, 2]
    assert s["of_the_as_run_changes"] == {
        "total": 2, "also_changed_in_fixed_float16": 1, "also_changed_in_fixed_float32": 1, "hidden_state_differs": 1}
    assert s["changed_only_in"] == {"fixed_float16": 0, "fixed_float32": 1}
    assert s["positions_with_an_exact_tie"] == {"as_run": 1, "fixed_float16": 0, "fixed_float32": 0}
    assert (s["hidden_state_differs_at_some_size"], s["largest_hidden_state_difference"]) == (1, 0.5)


def test_both_scripts_run_one_after_the_other(engine, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(followup, "PROGRESS_SECONDS", 0)
    env = {"model_revision": "tiny"}
    for module in (batch_size_pilot, followup):
        monkeypatch.setattr(module, "InferenceEngine", lambda: engine)
        monkeypatch.setattr(module, "environment", lambda: env)
        monkeypatch.setattr(module, "predictions_commit", lambda: "abc")
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    first, second = tmp_path / "first", tmp_path / "second"
    monkeypatch.setattr(sys, "argv", ["pilot", "--out", str(first), "--sizes", "1", "3", "--prompts", "6",
                                      "--new-tokens", "3", "--repeats", "1", "--dtype", "bfloat16"])
    batch_size_pilot.main()
    monkeypatch.setattr(sys, "argv", ["followup", "--first-run", str(first), "--out", str(second)])
    followup.main()

    saved = json.loads((second / "summary.json").read_text())
    assert [set(list(r.values())[1:]) for r in saved["compared_with_first_run"]] == [{0}, {0}]
    assert saved["environment"]["USE_HUB_KERNELS"] == "NO"
    assert "min left" in capsys.readouterr().out
    with np.load(second / "raw.npz") as raw:
        assert raw["top_ids"].shape == (6, 2, 3, 3, 2)
    with pytest.raises(SystemExit):  # never overwrite results
        followup.main()
    env["model_revision"] = "another model"
    monkeypatch.setattr(sys, "argv", ["followup", "--first-run", str(first), "--out", str(tmp_path / "third")])
    with pytest.raises(SystemExit, match="not the model"):
        followup.main()
