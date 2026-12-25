"""Follow-up to the pilot: do the token changes survive a more precise final layer?

The last layer turns the model's final hidden state into one score per word. This
script runs the pilot's batches again, on the pilot's prompts and fed tokens, and
scores every hidden state in three ways:

  as_run          the model's own float16 scores, as in the first run
  fixed_float16   float16 again, but always in a batch of the same shape
  fixed_float32   float32, in that same fixed shape

Everything before the last layer is unchanged and stays in float16. Because the
last two always use the same shape, the batch size can't affect their arithmetic.
If they still pick different tokens, the hidden states were already different.
The hidden states are also compared directly with those from batch size 1.

Usage:
  export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 MODEL_NAME=~/models/Qwen2.5-0.5B-Instruct
  python -m study.final_layer_followup --time       # speed and memory only, no results
  python -m study.final_layer_followup --out study/results/final-layer
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from benchmark.common import ROOT, environment, save
from server.model import InferenceEngine
from study.batch_size_pilot import analyse, forced_run, set_dtype

PREDICTIONS = "PREDICTIONS-final-layer.md"
SCORINGS = ("as_run", "fixed_float16", "fixed_float32")
PROGRESS_SECONDS = 20


class Scored(NamedTuple):
    """One entry per row, scoring and step: arrays are (rows, 3, steps, ...)."""
    choice: np.ndarray      # the token picked, as the engine picks it
    top_ids: np.ndarray     # the two best tokens; their order means nothing in an exact tie
    top_scores: np.ndarray


class FinalLayerProbe:
    """Watches the last layer and scores its input again. The model's own output is not touched."""

    def __init__(self, model, fixed_rows: int, on_step=lambda: None):
        self.head = model.get_output_embeddings()
        self.fixed_rows = fixed_rows
        self.on_step = on_step
        # A separate copy. Qwen shares this weight with its input embedding, so
        # converting it in place would also change the first layer.
        self.weight32 = self.head.weight.detach().to(torch.float32, copy=True)
        self.bias = self.head.bias
        self.steps, self.hidden = [], []

    def __enter__(self):
        self.hook = self.head.register_forward_hook(self._score)
        return self

    def __exit__(self, *_):
        self.hook.remove()

    def _score(self, _module, inputs, output):
        hidden = inputs[0][:, -1, :]
        rows = len(hidden)
        padded = hidden.new_zeros((self.fixed_rows, hidden.shape[1]))
        padded[:rows] = hidden
        bias32 = None if self.bias is None else self.bias.float()
        scorings = (
            output[:, -1, :],
            F.linear(padded, self.head.weight, self.bias)[:rows],
            F.linear(padded.float(), self.weight32, bias32)[:rows],
        )
        best = [s.topk(2, dim=-1) for s in scorings]
        self.steps.append((
            torch.stack([s.argmax(-1) for s in scorings], 1),
            torch.stack([b.indices for b in best], 1),
            torch.stack([b.values.float() for b in best], 1),
        ))
        self.hidden.append(hidden.clone())
        self.on_step()

    def take(self):
        """Everything seen since the last call: the scores, and hidden states as (rows, steps, width)."""
        scored = Scored(*(torch.stack(x, 2).cpu().numpy() for x in zip(*self.steps)))
        hidden = torch.stack(self.hidden, 1)
        self.steps, self.hidden = [], []
        return scored, hidden


class Progress:
    def __init__(self, total_steps: int):
        self.total, self.done = total_steps, 0
        self.start = self.last = time.perf_counter()
        self.label = ""

    def step(self):
        self.done += 1
        now = time.perf_counter()
        if now - self.last >= PROGRESS_SECONDS:
            self.last = now
            left = (now - self.start) / self.done * (self.total - self.done)
            print(f"  {self.label}: {100 * self.done / self.total:.0f}% of the whole run, "
                  f"about {left / 60:.0f} min left", flush=True)


def measure_size(engine, probe, prompts, answers, size: int, steps: int, reference: Optional[torch.Tensor]):
    """All prompts at one batch size, in the pilot's batches.

    Returns the scores, the largest hidden-state difference from `reference` at
    each position, and the hidden states on the CPU.
    """
    n, scores, gaps, states = len(prompts), [], [], []
    for first in range(0, n, size):
        rows = [(first + i) % n for i in range(size)]  # the last batch wraps around, as in the pilot
        keep = min(size, n - first)
        forced_run(engine, [prompts[r] for r in rows], [answers[r] for r in rows], steps)
        scored, hidden = probe.take()
        scores.append([x[:keep] for x in scored])
        hidden = hidden[:keep]
        compared = hidden if reference is None else reference[first:first + keep].to(hidden.device)
        gaps.append((hidden.float() - compared.float()).abs().amax(-1).cpu().numpy())
        states.append(hidden.cpu())
    return Scored(*(np.concatenate(x) for x in zip(*scores))), np.concatenate(gaps), torch.cat(states)


def compare_with_first_run(scored: Scored, first: Dict[str, np.ndarray], index: int) -> Dict[str, int]:
    """How far the as_run scores differ from what the pilot saved for this batch size."""
    counted = np.arange(scored.choice.shape[2]) < first["lengths"][:, None]
    top = scored.top_scores[:, 0].astype(np.float64)
    return {
        "tokens_different": int(((scored.choice[:, 0] != first["tokens"][:, index]) & counted).sum()),
        "scores_different": int(((top[..., 0] != first["scores"][:, index]) & counted).sum()),
        "margins_different": int(((top[..., 0] - top[..., 1] != first["margins"][:, index]) & counted).sum()),
    }


def summarise(choice, top_scores, gaps, lengths, sizes, resamples: int = 10_000) -> Dict:
    """choice is (prompts, sizes, 3, steps), top_scores adds a last axis of 2, gaps is (prompts, sizes, steps)."""
    counted = np.arange(choice.shape[-1]) < lengths[:, None]
    margins = (top_scores[..., 0].astype(np.float64) - top_scores[..., 1])
    changed = {name: (choice[:, :, i] != choice[:, :1, i]).any(1) & counted for i, name in enumerate(SCORINGS)}
    hidden = (gaps > 0).any(1) & counted
    was = changed["as_run"]
    tied = (margins == 0).any(1)
    return {
        "scorings": {name: analyse(choice[:, :, i], margins[:, :, i], lengths, sizes, resamples)
                     for i, name in enumerate(SCORINGS)},
        "of_the_as_run_changes": {
            "total": int(was.sum()),
            **{f"also_changed_in_{name}": int((was & changed[name]).sum()) for name in SCORINGS[1:]},
            "hidden_state_differs": int((was & hidden).sum()),
        },
        "changed_only_in": {name: int((changed[name] & ~was).sum()) for name in SCORINGS[1:]},
        "positions_with_an_exact_tie": {name: int((tied[:, i] & counted).sum()) for i, name in enumerate(SCORINGS)},
        "hidden_state_differs_at_some_size": int(hidden.sum()),
        "largest_hidden_state_difference": float(np.where(counted[:, None], gaps, 0).max()),
    }


def print_summary(s: Dict) -> None:
    names = {"as_run": "float16, as in the first run", "fixed_float16": "float16, fixed shape",
             "fixed_float32": "float32, fixed shape"}
    positions = s["scorings"]["as_run"]["positions"]
    print(f"\n{positions} positions. Where the batch size changed the token:")
    for name, label in names.items():
        a = s["scorings"][name]
        if a["positions_changed"]:
            low, high = a["changed_per_1000"]["ci95"]
            detail = (f"{a['changed_per_1000']['value']:.2f} per 1,000, 95% interval {low:.2f} to {high:.2f}; "
                      f"{a['prompts_with_a_change']} answers")
        else:
            detail = "no change seen"
        print(f"  {label:<29} {a['positions_changed']:5d}  ({detail})")
    print("Positions with an exact tie at some batch size: " + ", ".join(
        f"{names[n]}: {v}" for n, v in s["positions_with_an_exact_tie"].items()))
    of = s["of_the_as_run_changes"]
    print(f"\nOf the {of['total']} changes with the first run's scoring:")
    print(f"  {of['also_changed_in_fixed_float16']} also change in float16 with a fixed shape")
    print(f"  {of['also_changed_in_fixed_float32']} also change in float32 with a fixed shape")
    print(f"  {of['hidden_state_differs']} have a hidden state that differs from batch size 1 at some size")
    print(f"New changes seen only in fixed float16: {s['changed_only_in']['fixed_float16']}, "
          f"only in fixed float32: {s['changed_only_in']['fixed_float32']}")
    print(f"\nHidden state differs from batch size 1 at {s['hidden_state_differs_at_some_size']} of {positions} "
          f"positions. Largest difference: {s['largest_hidden_state_difference']:.4g}")


def predictions_commit() -> Optional[str]:
    """The pushed commit that last changed this experiment's predictions, or None."""
    def git(*args):
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("log", "-1", "--format=%H", "--", PREDICTIONS)
    clean = not git("status", "--porcelain", "--", PREDICTIONS)
    pushed = commit and git("branch", "-r", "--contains", commit)
    return commit if (ROOT / PREDICTIONS).exists() and clean and pushed else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-run", type=Path, default=Path("study/results/pilot"))
    parser.add_argument("--out", type=Path, default=Path("study/results/final-layer"))
    parser.add_argument("--time", action="store_true", help="measure speed and memory, then stop")
    args = parser.parse_args()
    if (args.out / "summary.json").exists() and not args.time:
        parser.error(f"{args.out} already holds results; choose another --out")
    commit = predictions_commit()
    if commit is None and not args.time:
        parser.error(f"write your predictions in {PREDICTIONS}, commit and push them, then run this again")

    raw_file = args.first_run / "raw.npz"
    with np.load(raw_file) as raw:
        first = {k: raw[k] for k in raw.files}
    first_summary = json.loads((args.first_run / "summary.json").read_text(encoding="utf-8"))
    sizes, lengths, steps = first["sizes"].tolist(), first["lengths"], first["tokens"].shape[2]
    if sizes[0] != 1:
        sys.exit("The first run must include batch size 1, because the hidden states are compared with it.")
    prompts = first["prompts"].tolist()
    answers: List[Sequence[int]] = [a[:n].tolist() for a, n in zip(first["answers"], lengths)]

    engine = InferenceEngine()
    dtype = first_summary["settings"]["dtype"]
    set_dtype(engine, dtype)
    if len({p.device for p in engine.model.parameters()}) > 1:
        sys.exit("Part of the model did not fit on the GPU. Close other GPU programs and try again.")
    env = {**environment(), "precision": dtype}
    if env["model_revision"] != first_summary["environment"]["model_revision"]:
        sys.exit("MODEL_NAME is not the model used in the first run.")

    batches = {size: math.ceil(len(prompts) / size) for size in sizes}
    if args.time:
        size, trial = sizes[-1], min(32, steps)
        with FinalLayerProbe(engine.model, size) as probe:
            forced_run(engine, prompts[:size], answers[:size], 2)  # warm-up
            probe.take()
            start = time.perf_counter()
            forced_run(engine, prompts[:size], answers[:size], trial)
            per_step = (time.perf_counter() - start) / trial
        print(f"Model {engine.model_name} in {dtype} on {engine.device}")
        print(f"One step at batch {size}: {1000 * per_step:.0f} ms. "
              f"Full run: about {sum(batches.values()) * steps * per_step / 60:.0f} minutes or less.")
        if engine.device == "cuda":
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return

    record = {
        "environment": {
            **env,
            "USE_HUB_KERNELS": os.getenv("USE_HUB_KERNELS"),
            "HF_HUB_OFFLINE": os.getenv("HF_HUB_OFFLINE"),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "predictions_commit": commit,
        "settings": {
            "model": engine.model_name, "dtype": dtype, "sizes": sizes, "prompts": len(prompts), "steps": steps,
            "fixed_rows": max(sizes), "scorings": SCORINGS,
            "first_run_sha256": hashlib.sha256(raw_file.read_bytes()).hexdigest(),
        },
    }
    progress = Progress(sum(batches.values()) * steps)
    args.out.mkdir(parents=True, exist_ok=True)
    scored, gaps, reproduced, reference = [], [], [], None
    with FinalLayerProbe(engine.model, max(sizes), progress.step) as probe:
        for index, size in enumerate(sizes):
            progress.label = f"batch size {size}"
            result, gap, states = measure_size(engine, probe, prompts, answers, size, steps, reference)
            if reference is None:
                reference = states
            scored.append(result)
            gaps.append(gap)
            same = {"batch_size": size, **compare_with_first_run(result, first, index)}
            reproduced.append(same)
            differences = same["tokens_different"], same["scores_different"], same["margins_different"]
            print(f"Batch size {size} done. Differences from the first run: {differences[0]} tokens, "
                  f"{differences[1]} scores, {differences[2]} margins", flush=True)
            choice, top_ids, top_scores = (np.stack(x, 1) for x in zip(*scored))
            np.savez_compressed(
                args.out / "raw.npz", sizes=sizes[:index + 1], scorings=SCORINGS, lengths=lengths,
                choice=choice.astype(np.int32), top_ids=top_ids.astype(np.int32), top_scores=top_scores,
                hidden_gap=np.stack(gaps, 1))

    if any(r["tokens_different"] or r["scores_different"] or r["margins_different"] for r in reproduced):
        print("\nNOTE: this did not reproduce the first run exactly. The three scorings can still be compared "
              "with each other, because they come from the same hidden states.")
    summary = summarise(choice, top_scores, np.stack(gaps, 1), lengths, sizes)
    print_summary(summary)
    save(args.out / "summary.json", {**record, "compared_with_first_run": reproduced, "summary": summary})


if __name__ == "__main__":
    main()
