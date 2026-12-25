"""Pilot: how often does the batch size alone change the next token?

1. Each prompt is answered once in a batch of one. That answer is the reference.
2. Every reference is then run again at each batch size, while the model is fed
   the reference tokens instead of its own choices. At each position we note
   which token the model would have picked.

Step 2 matters. If each run followed its own tokens, one early change would give
the runs different texts, and every later difference would be a consequence of
the first one. Feeding the same tokens keeps the context equal at every position.

All prompts have the same number of tokens, so no row is ever padded and only
the batch size varies. Checks run first: the same batch again, different
neighbours, and different rows. The first two are repeated 100 times each. If a
check changes a token, the script stops, because the batch size would no longer
be the only possible cause.

Usage:
  export MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct
  python -m study.batch_size_pilot --time         # speed and memory only, no results
  python -m study.batch_size_pilot --out study/results/pilot
"""
import argparse
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import torch

from benchmark.common import ROOT, environment, save
from server.kv_cache import KVCache
from server.model import InferenceEngine

PREDICTIONS = "PREDICTIONS.md"
CHECK_STEPS = 64  # tokens per answer in the checks

TASKS = [
    "Explain {} to a ten-year-old.",
    "List three common mistakes people make about {}.",
    "Write a short story that involves {}.",
    "What are the main arguments for and against {}?",
    "Give step-by-step advice to someone new to {}.",
    "Write a short email to a friend about {}.",
    "Summarise the history of {}.",
    "Compare {} today with fifty years ago.",
    "Write five quiz questions with answers about {}.",
    "What will {} look like in twenty years?",
]
TOPICS = [
    "growing vegetables", "public libraries", "long-distance running", "bridge building", "learning Spanish",
    "home cooking", "weather forecasting", "chess", "railway travel", "beekeeping",
]
SYSTEM = (
    "You are a helpful assistant. Answer the question directly and use plain language. Prefer short sentences "
    "and concrete examples. If something is uncertain, say so. Do not repeat the question, and do not add a "
    "summary at the end. Keep the tone friendly but not chatty. Use numbers and names where they help the "
    "reader, and leave out details that do not matter. When there are several good answers, pick one and give "
    "the reason for your choice. Write complete sentences unless the question asks for a list."
)


class Run(NamedTuple):
    """What the model preferred at every position. Arrays are (rows, steps)."""
    tokens: np.ndarray
    score: np.ndarray    # score of the best token
    margin: np.ndarray   # best score minus second best; 0 is an exact tie


def make_prompts(tokenizer, length: int) -> List[List[int]]:
    """100 chat prompts of exactly `length` tokens. The system text is cut to fit."""
    def ids(text):
        return tokenizer(text)["input_ids"]

    start, system = ids("<|im_start|>system\n"), ids(SYSTEM)
    prompts = []
    # Topics change fastest, so any run of neighbouring prompts is varied
    for task in TASKS:
        for topic in TOPICS:
            end = ids(f"<|im_end|>\n<|im_start|>user\n{task.format(topic)}<|im_end|>\n<|im_start|>assistant\n")
            room = length - len(start) - len(end)
            if not 0 <= room <= len(system):
                raise ValueError(f"--prompt-tokens must be between {length - room} and "
                                 f"{length - room + len(system)} for this model")
            prompts.append(start + system[:room] + end)
    return prompts


def forced_run(engine, prompts: Sequence[Sequence[int]], answers: Sequence[Sequence[int]], steps: int) -> Run:
    """Run one batch, feeding `answers` whatever the model prefers.

    The model calls match InferenceEngine.generate_from_ids for unpadded rows.
    Rows whose answer is over are fed the padding token, as the engine does.
    """
    batch, width = len(prompts), len(prompts[0])
    if any(len(p) != width for p in prompts):
        raise ValueError("every prompt must have the same length")
    fed = torch.full((batch, steps), engine.pad_token_id, device=engine.device)
    for row, answer in enumerate(answers):
        n = min(len(answer), steps)
        fed[row, :n] = torch.tensor(answer[:n], device=engine.device)

    input_ids = torch.tensor([list(p) for p in prompts], device=engine.device)
    attention_mask = torch.ones_like(input_ids)
    position_ids = attention_mask.cumsum(-1) - 1
    cache = KVCache()
    tokens, scores, margins = [], [], []
    with torch.no_grad():
        for step in range(steps):
            outputs = engine.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache.get(),
                use_cache=True,
            )
            cache.update(outputs.past_key_values)
            logits = outputs.logits[:, -1, :]
            best = logits.topk(2, dim=-1).values.double()
            tokens.append(logits.argmax(-1))
            scores.append(best[:, 0])
            margins.append(best[:, 0] - best[:, 1])
            input_ids = fed[:, step:step + 1]
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((batch, 1))], dim=-1)
            position_ids = position_ids[:, -1:] + 1
    return Run(*(torch.stack(x, dim=1).cpu().numpy() for x in (tokens, scores, margins)))


def run_at_size(engine, prompts, answers, size: int, steps: int) -> Run:
    """Every prompt once in batches of exactly `size`. The last batch wraps around to fill up."""
    n, parts = len(prompts), []
    for first in range(0, n, size):
        rows = [(first + i) % n for i in range(size)]
        run = forced_run(engine, [prompts[r] for r in rows], [answers[r] for r in rows], steps)
        keep = min(size, n - first)
        parts.append([x[:keep] for x in run])
    return Run(*(np.concatenate(x) for x in zip(*parts)))


def _differences(a: Run, b: Run, lengths: np.ndarray) -> Dict[str, int]:
    counted = np.arange(a.tokens.shape[1]) < lengths[:, None]
    return {
        "positions": int(counted.sum()),
        "tokens_changed": int(((a.tokens != b.tokens) & counted).sum()),
        "scores_changed": int(((a.score != b.score) & counted).sum()),
    }


def run_checks(engine, prompts, answers, sizes: Sequence[int], steps: int) -> List[Dict]:
    """Change one thing at a time while the batch size stays fixed."""
    results = []
    for size in sizes:
        own, others = list(range(size)), list(range(size, 2 * size))

        def run(rows):
            return forced_run(engine, [prompts[r] for r in rows], [answers[r] for r in rows], steps)

        def compare(name, a, b, rows):
            lengths = np.array([min(len(answers[r]), steps) for r in rows])
            results.append({"check": name, "batch_size": size, **_differences(a, b, lengths)})

        base = run(own)
        compare("same batch twice", base, run(own), own)
        if size == 1:
            continue
        kept, swapped = [], []
        for row in sorted({0, size // 2, size - 1}):
            rows = others.copy()
            rows[row] = own[row]
            kept.append([x[row:row + 1] for x in base])
            swapped.append([x[row:row + 1] for x in run(rows)])
        compare("other neighbours", *(Run(*(np.concatenate(x) for x in zip(*p))) for p in (kept, swapped)),
                sorted({0, size // 2, size - 1}))
        moved = run(own[1:] + own[:1])
        compare("other row", base, Run(*(np.roll(x, 1, axis=0) for x in moved)), own)
    return results


def run_repeats(engine, prompts, answers, size: int, repeats: int, steps: int) -> List[Dict]:
    """One batch run `repeats` more times, then one prompt beside `repeats` different sets of neighbours."""
    lengths = np.array([min(len(a), steps) for a in answers])
    own = list(range(size))
    base = forced_run(engine, prompts[:size], answers[:size], steps)
    rng = np.random.default_rng(0)
    seen = {tuple(own)}

    def summarise(name, runs, rows):
        first = Run(*(x[:len(rows)] for x in base))
        found = [_differences(first, run, lengths[rows]) for run in runs]
        return {"check": name, "batch_size": size, "repeats": repeats,
                "repeats_with_a_token_change": sum(f["tokens_changed"] > 0 for f in found),
                **{k: sum(f[k] for f in found) for k in found[0]}}

    def same():
        return forced_run(engine, prompts[:size], answers[:size], steps)

    def beside_others():
        rows = tuple(own)
        while rows in seen:
            rows = (0, *(int(i) for i in rng.choice(np.arange(1, len(prompts)), size - 1, replace=False)))
        seen.add(rows)
        run = forced_run(engine, [prompts[i] for i in rows], [answers[i] for i in rows], steps)
        return Run(*(x[:1] for x in run))  # only the prompt in row 0 stayed the same

    return [summarise("same batch repeated", [same() for _ in range(repeats)], own),
            summarise("many neighbour sets", [beside_others() for _ in range(repeats)], [0])]


def analyse(tokens: np.ndarray, margins: np.ndarray, lengths: np.ndarray, sizes: Sequence[int],
            resamples: int = 10_000) -> Dict:
    """Summarise tokens of shape (prompts, sizes, steps). Only real answer positions count."""
    prompts, _, steps = tokens.shape
    counted = np.arange(steps) < lengths[:, None]
    ordered = np.sort(tokens, axis=1)
    distinct = 1 + (np.diff(ordered, axis=1) != 0).sum(axis=1)
    changed = (distinct > 1) & counted
    bits = np.where(counted, np.log2(distinct), 0.0)
    total = int(lengths.sum())

    # Resample whole prompts: positions in one answer are not independent
    picks = np.random.default_rng(0).integers(0, prompts, (resamples, prompts))
    weight = lengths[picks].sum(1)

    def per_thousand(per_prompt):
        low, high = np.percentile(1000 * per_prompt[picks].sum(1) / weight, [2.5, 97.5])
        return {"value": 1000 * float(per_prompt.sum()) / total, "ci95": [float(low), float(high)]}

    summary = {
        "prompts": prompts,
        "positions": total,
        "positions_changed": int(changed.sum()),
        "changed_per_1000": per_thousand(changed.sum(1)),
        "bits_per_1000": per_thousand(bits.sum(1)),
        "most_tokens_at_one_position": int(np.where(counted, distinct, 1).max()),
        "changed_with_an_exact_tie": int((changed & (margins == 0).any(axis=1)).sum()),
        "prompts_with_a_change": int(changed.any(1).sum()),
        "against_first_size": [],
    }
    for i, size in enumerate(sizes):
        differs = (tokens[:, i] != tokens[:, 0]) & counted
        summary["against_first_size"].append({
            "batch_size": int(size),
            "positions_changed": int(differs.sum()),
            "prompts_changed": int(differs.any(1).sum()),
            "changed_per_1000": per_thousand(differs.sum(1)),
            # Every prompt counts equally here, however long its answer is
            "mean_per_500_over_prompts": float((500 * differs.sum(1) / lengths).mean()),
            "per_prompt": differs.sum(1).tolist(),
        })
    if not changed.any():
        # Nothing seen is not proof of zero: the share this many prompts could still have missed
        summary["prompt_share_upper_95"] = 1 - 0.05 ** (1 / prompts)
    return summary


def print_summary(s: Dict) -> None:
    def rate(r):
        return f"{r['value']:.2f} (95% interval {r['ci95'][0]:.2f} to {r['ci95'][1]:.2f})"

    print(f"\n{s['positions']} positions in {s['prompts']} answers")
    print(f"Positions where batch size changed the token: {s['positions_changed']}")
    if "prompt_share_upper_95" in s:
        print("No change seen. Up to "
              f"{100 * s['prompt_share_upper_95']:.1f}% of prompts like these could still have one (95% limit).")
    else:
        print(f"  per 1,000 positions: {rate(s['changed_per_1000'])}")
        print(f"  with an exact tie at some batch size: {s['changed_with_an_exact_tie']}")
        print(f"Choice in bits per 1,000 positions: {rate(s['bits_per_1000'])}")
        print(f"Most different tokens at one position: {s['most_tokens_at_one_position']}")
    print(f"Answers with at least one change: {s['prompts_with_a_change']}")
    print(f"\nCompared with batch size {s['against_first_size'][0]['batch_size']}:")
    for row in s["against_first_size"]:
        if not row["positions_changed"]:
            print(f"  batch {row['batch_size']:2d}: no change seen")
            continue
        low, high = row["changed_per_1000"]["ci95"]
        print(f"  batch {row['batch_size']:2d}: {row['positions_changed']:5d} positions "
              f"({row['changed_per_1000']['value'] / 10:.2f}%, 95% interval {low / 10:.2f}% to {high / 10:.2f}%), "
              f"{row['prompts_changed']:3d} answers, {row['mean_per_500_over_prompts']:.1f} per 500 tokens")


def predictions_commit() -> Optional[str]:
    """The pushed commit that last changed the predictions, or None if they aren't pushed as they stand."""
    def git(*args):
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("log", "-1", "--format=%H", "--", PREDICTIONS)
    clean = not git("status", "--porcelain", "--", PREDICTIONS)
    pushed = commit and git("branch", "-r", "--contains", commit)
    return commit if (ROOT / PREDICTIONS).exists() and clean and pushed else None


def set_dtype(engine, name: str) -> None:
    """Convert the weights only. Converting the model would also round its position tables."""
    for parameter in engine.model.parameters():
        parameter.data = parameter.data.to(getattr(torch, name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("study/results/pilot"))
    parser.add_argument("--sizes", type=int, nargs="+", default=list(range(1, 17)))
    parser.add_argument("--prompts", type=int, default=100)
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"],
                        help="default: float16 on a GPU, float32 on a CPU")
    parser.add_argument("--repeats", type=int, default=100,
                        help="how many repeats and neighbour sets the long checks use")
    parser.add_argument("--time", action="store_true", help="measure speed and memory, then stop")
    args = parser.parse_args()
    sizes = sorted(set(args.sizes))
    if min(sizes[0], args.new_tokens, args.repeats) < 1 or sizes[-1] < 2:
        parser.error("--sizes, --new-tokens and --repeats must be at least 1, with one size above 1")
    if not 2 * sizes[-1] <= args.prompts <= len(TASKS) * len(TOPICS):
        parser.error(f"--prompts must be between twice the largest batch size and {len(TASKS) * len(TOPICS)}")
    if (args.out / "summary.json").exists() and not args.time:
        parser.error(f"{args.out} already holds results; choose another --out")

    commit = predictions_commit()
    if commit is None and not args.time:
        parser.error(f"write your predictions in {PREDICTIONS}, commit and push them, then run this again")

    engine = InferenceEngine()
    dtype = args.dtype or ("float16" if engine.device == "cuda" else "float32")
    set_dtype(engine, dtype)
    if len({p.device for p in engine.model.parameters()}) > 1:
        sys.exit("Part of the model did not fit on the GPU. Close other GPU programs and try again.")
    prompts = make_prompts(engine.tokenizer, args.prompt_tokens)[:args.prompts]
    batches = sum(math.ceil(len(prompts) / size) for size in sizes) + len(prompts)

    if args.time:
        steps, size = min(32, args.new_tokens), sizes[-1]
        filler = [[engine.pad_token_id] * steps] * size
        forced_run(engine, prompts[:size], filler, 2)  # warm-up
        start = time.perf_counter()
        forced_run(engine, prompts[:size], filler, steps)
        per_step = (time.perf_counter() - start) / steps
        print(f"Model {engine.model_name} in {dtype} on {engine.device}")
        steps_total = batches * args.new_tokens + (2 * args.repeats + 20) * min(CHECK_STEPS, args.new_tokens)
        print(f"One step at batch {size}: {1000 * per_step:.0f} ms. "
              f"Full run: about {steps_total * per_step / 60:.0f} minutes or less.")
        if engine.device == "cuda":
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return

    print("Reference answers, one prompt at a time...", flush=True)
    answers = [engine.generate_from_ids([p], [args.new_tokens])[0].token_ids for p in prompts]
    lengths = np.array([len(a) for a in answers])
    steps = int(lengths.max())
    record = {
        "environment": {**environment(), "precision": dtype}, "predictions_commit": commit,
        "settings": {"model": engine.model_name, "dtype": dtype, "sizes": sizes, "prompts": len(prompts),
                     "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens, "repeats": args.repeats},
    }

    print("Checks with the batch size fixed:", flush=True)
    check_sizes = sorted({sizes[0], sizes[len(sizes) // 2], sizes[-1]})
    checks = run_checks(engine, prompts, answers, check_sizes, min(CHECK_STEPS, steps))
    checks += run_repeats(engine, prompts, answers, sizes[-1], args.repeats, min(CHECK_STEPS, steps))
    reference = run_at_size(engine, prompts, answers, 1, steps)
    expected = np.zeros_like(reference.tokens)
    for row, answer in enumerate(answers):
        expected[row, :len(answer)] = answer
    checks.append({"check": "matches the engine", "batch_size": 1,
                   **_differences(reference, reference._replace(tokens=expected), lengths)})
    for c in checks:
        times = f" ({c['repeats']} times)" if "repeats" in c else ""
        print(f"  {c['check'] + times:<32} batch {c['batch_size']:2d}: {c['tokens_changed']} of {c['positions']} "
              f"tokens changed, {c['scores_changed']} scores changed", flush=True)
    record["checks"] = checks
    save(args.out / "checks.json", record)
    if any(c["tokens_changed"] for c in checks):
        sys.exit("A check failed, so the pilot stopped. Batch size is not the only thing changing tokens here.")

    runs = []
    for size in sizes:
        start = time.perf_counter()
        runs.append(reference if size == 1 else run_at_size(engine, prompts, answers, size, steps))
        print(f"Batch size {size} done in {time.perf_counter() - start:.0f} s", flush=True)
        # Every token, not only the summary, so the analysis can be repeated or changed later
        np.savez_compressed(
            args.out / "raw.npz", sizes=sizes[:len(runs)], prompts=np.array(prompts), lengths=lengths,
            answers=expected, tokens=np.stack([r.tokens for r in runs], 1),
            scores=np.stack([r.score for r in runs], 1), margins=np.stack([r.margin for r in runs], 1))

    summary = analyse(np.stack([r.tokens for r in runs], 1), np.stack([r.margin for r in runs], 1), lengths, sizes)
    print_summary(summary)
    save(args.out / "summary.json", {**record, "summary": summary})


if __name__ == "__main__":
    main()
