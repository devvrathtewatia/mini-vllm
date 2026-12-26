"""The defence, part 2: what does one fixed batch shape cost?

A server that promises batch size 8 must run 8 rows at every step, even when
fewer people are waiting. This measures the price at every load from 1 to 8 real
requests:

  flexible  a batch with only the real requests in it
  fixed     the same requests plus filler rows, always 8 rows

Both modes make the same number of tokens for the same prompts. End-of-text is
switched off during the timing, so no reply stops early and changes the work.
Each round visits every load in both modes, and every other round runs in
reverse, so a laptop that slows down as it warms up affects both modes alike.

What this does and does not cover: it times the engine directly, not HTTP or
queueing. It does not include the cost of the verifier's re-run.

Usage: python -m study.fixed_shape_cost --out study/results/fixed-shape-cost
"""
import argparse
import time
from pathlib import Path
from statistics import median
from typing import Dict, List

from benchmark.common import environment, save
from server.model import InferenceEngine
from study import covert_channel as channel
from study.defence import PREDICTIONS, generate_fixed

MODES = ("flexible", "fixed")


def time_batch(engine, prompts, mode: str, size: int, new_tokens: int) -> Dict[str, float]:
    """Seconds until the first token and until the last token of one batch."""
    start = time.perf_counter()
    if mode == "fixed":
        results = generate_fixed(engine, prompts, size, new_tokens)
    else:
        results = engine.generate_from_ids(prompts, [new_tokens] * len(prompts))
    if any(len(r.token_ids) != new_tokens for r in results):
        raise RuntimeError("a reply stopped early, so the two modes did different work")
    return {"first": results[0].first_token_at - start, "total": results[0].last_token_at - start}


def measure(engine, prompts, size: int, new_tokens: int, rounds: int) -> List[Dict]:
    plan = [(load, mode) for load in range(1, size + 1) for mode in MODES]
    runs = []
    eos, engine.eos_token_id = engine.eos_token_id, -1  # no token has this ID
    try:
        for mode in MODES:
            time_batch(engine, prompts[:size], mode, size, new_tokens)  # warm-up
        for number in range(rounds):
            for load, mode in plan if number % 2 == 0 else reversed(plan):
                times = time_batch(engine, prompts[:load], mode, size, new_tokens)
                runs.append({"round": number, "load": load, "mode": mode, **times})
            print(f"  round {number + 1} of {rounds} done", flush=True)
    finally:
        engine.eos_token_id = eos
    return runs


def summarise(runs: List[Dict], size: int, new_tokens: int) -> List[Dict]:
    """Medians per load. Speed counts only the real requests' tokens, never the filler."""
    rows = []
    for load in range(1, size + 1):
        row = {"load": load}
        for mode in MODES:
            mine = [r for r in runs if r["load"] == load and r["mode"] == mode]
            speeds = [load * new_tokens / r["total"] for r in mine]
            row[mode] = {"tokens_per_s": median(speeds), "lowest": min(speeds), "highest": max(speeds),
                         "first_token_ms": 1000 * median(r["first"] for r in mine)}
        row["speed_lost_percent"] = 100 * (1 - row["fixed"]["tokens_per_s"] / row["flexible"]["tokens_per_s"])
        rows.append(row)
    return rows


def print_table(rows: List[Dict], size: int) -> None:
    print(f"\nReal tokens per second, median (lowest to highest). Fixed always runs {size} rows.")
    print(f"{'real requests':>13}  {'flexible':>22}  {'fixed':>22}  {'speed lost':>10}")
    for r in rows:
        cells = [f"{r[m]['tokens_per_s']:.0f} ({r[m]['lowest']:.0f} to {r[m]['highest']:.0f})" for m in MODES]
        print(f"{r['load']:>13}  {cells[0]:>22}  {cells[1]:>22}  {r['speed_lost_percent']:>9.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=8, help="the promised batch size")
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("study/results/fixed-shape-cost"))
    args = parser.parse_args()
    if min(args.size, args.rounds) < 1 or args.new_tokens < 2:
        parser.error("--size and --rounds must be at least 1, and --new-tokens at least 2")

    commit = channel.predictions_commit(PREDICTIONS)
    if commit is None:
        parser.error(f"write your predictions in {PREDICTIONS}, commit and push them, then run this again")
    if (args.out / "summary.json").exists():
        parser.error(f"{args.out} already holds results; choose another --out")

    engine = InferenceEngine()
    prompts = channel.make_prompts(engine.tokenizer, args.prompt_tokens)[:args.size]
    runs = measure(engine, prompts, args.size, args.new_tokens, args.rounds)
    rows = summarise(runs, args.size, args.new_tokens)
    print_table(rows, args.size)
    save(args.out / "summary.json", {
        "environment": environment(), "predictions_commit": commit,
        "settings": {"model": engine.model_name, "size": args.size, "prompt_tokens": args.prompt_tokens,
                     "new_tokens": args.new_tokens, "rounds": args.rounds},
        "summary": rows, "runs": runs,
    })


if __name__ == "__main__":
    main()
