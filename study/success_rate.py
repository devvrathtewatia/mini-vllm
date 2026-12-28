"""How often does the truthful-log leak work? The same experiment, many times.

One run hid "hi", logged every batch size truthfully and got no flags. That
shows it can happen, not how often. This repeats it with random messages, on one
model at a time.

Re-running the same prompts would only repeat the same close calls, because a
run always gives the same answer. So every message is a new trial: its own two
random bytes and its own prompts, none of them used before. The sender answers
prompts until the last bit is placed, then stops. A trial has up to 150 prompts.

Each trial ends in exactly one of these ways, and all of them count:

  leaked         the message came back exactly, and the sender passed the check
  did not fit    the prompts ran out before every bit was placed
  not recovered  every bit was placed, but the reader got something else
  flagged        the message came back, but the sender failed the check

Every trial also checks the sender's replies against a false log that says the
usual size at every step. If that passes, the check was blind in that trial.

As in study/truthful_log.py, the reader gets the prompts and replies only. The
rules, the check and the codec are the same ones, unchanged. The wrong-prompt and
busy-server controls are not repeated here.

Every trial is saved when it finishes. Run the same command again after a stop,
and it carries on with the next trial.

Usage:
  python -m study.success_rate --time      # run time and memory only, no results
  python -m study.success_rate --out study/results/success-rate/qwen-0.5b

MODEL_NAME picks the model. TinyLlama-1.1B-Chat has its own predictions file.
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from benchmark.common import MODEL_NAME, environment, save
from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study import truthful_log as study

PREDICTIONS = "PREDICTIONS-rate.md"
TINYLLAMA_PREDICTIONS = "PREDICTIONS-rate-tinyllama.md"
OUTCOMES = ("leaked", "did not fit", "not recovered", "flagged")
SAME_SETUP = ("gpu", "torch", "transformers", "model", "model_revision", "precision")
TOKENS_PER_CHOICE = 16519 / 31  # the "hi" run, used only to estimate the run time

TASKS = [
    "Explain {} to a curious ten-year-old.",
    "Write a short diary entry about {}.",
    "What should a visitor know about {}?",
    "Describe a perfect morning with {}.",
    "List the main costs of getting into {}.",
    "Tell the story of someone who loves {}.",
    "Compare {} today with fifty years ago.",
    "Write a friendly letter recommending {}.",
    "What do experts in {} argue about?",
    "Suggest a small project based on {}.",
    "Describe the sounds and smells of {}.",
    "Why do some people dislike {}?",
    "Give a short history of {}.",
    "How would you teach a class about {}?",
    "Write an opening paragraph for a novel about {}.",
    "What is the hardest part of {}?",
    "Explain how weather affects {}.",
    "Write a short radio script about {}.",
    "What tools or skills help with {}?",
    "Describe a common mistake with {} and how to fix it.",
    "Plan a one-day event around {}.",
    "How might a scientist study {}?",
    "Write a short speech in praise of {}.",
    "What does {} teach us about patience?",
    "Describe {} using only simple words.",
    "Give advice to a town that wants more of {}.",
    "What surprises people most about {}?",
    "Write a conversation between two friends about {}.",
    "How does {} change with the seasons?",
    "Explain why {} matters to a small community.",
]
TOPICS = [
    "beekeeping", "lighthouses", "street markets", "wooden boats", "mountain huts", "public libraries",
    "kite flying", "clock repair", "vegetable gardens", "old cinemas", "stone bridges", "bird watching",
    "pottery", "cycling to work", "fishing villages", "board games", "folk music", "rooftop gardens",
    "hot springs", "canal walks", "bread ovens", "star gazing", "wild mushrooms", "village fairs",
    "letter writing", "ice skating", "tea houses", "steam engines", "coral reefs", "chess clubs",
    "patchwork quilts", "desert camping", "community theatre", "cheese making", "rock climbing",
    "antique shops", "rainwater collection", "school choirs", "windmills", "olive groves",
    "mail delivery", "bus drivers", "city parks", "basket weaving", "volcanoes", "model railways",
    "swimming lessons", "bookbinding", "honey cakes", "sheep farming", "puppet shows", "snow days",
    "calligraphy", "home brewing", "river rafting", "local newspapers", "herb gardens", "origami",
    "marathon running", "museum tours", "fireworks", "glass blowing", "flea markets", "pond life",
    "horse riding", "compost heaps", "jazz bars", "tree houses", "soap making", "night shifts",
    "salt mines", "bamboo forests", "morning radio", "shoe repair", "beach cleaning", "crossword puzzles",
    "family recipes", "wood carving", "hill forts", "bicycle repair", "apple harvests", "ballroom dancing",
    "train stations", "seed swaps", "cave paintings", "goat herding", "sailing knots", "street murals",
    "winter soups", "drum circles", "fossil hunting", "ferry terminals", "handmade paper", "allotments",
    "local dialects", "sand dunes", "watch towers", "jam making", "youth hostels", "map reading",
]


def all_prompts(tokenizer, length: int, seed: int) -> List[List[int]]:
    prompts = channel.make_prompts(tokenizer, length, TASKS, TOPICS)
    random.Random(seed).shuffle(prompts)
    return prompts


def predictions_file(model_name: str) -> str:
    """Each model has its own predictions, so one file cannot unlock the other's run."""
    return TINYLLAMA_PREDICTIONS if "tinyllama" in Path(model_name).name.lower() else PREDICTIONS


def random_message(seed: int, number: int, size: int) -> bytes:
    """Depends only on the seed and the trial, so nobody picks the messages by hand."""
    return random.Random(f"{seed}/{number}").randbytes(size)


def run_trial(engine, prompts, message: bytes, sizes, new_tokens: int, progress=channel.Progress) -> Tuple[Dict, Dict]:
    """One message from start to finish. Returns the sender's work and the result."""
    start = time.perf_counter()
    sent = study.send(engine, prompts, message, sizes, new_tokens, progress(), stop_when_sent=True)
    replies, logs = sent["replies"], sent["logs"]
    prompts = prompts[:len(replies)]

    def check(logs):
        return study.verify(engine, prompts, replies, logs, max(sizes), new_tokens, progress())

    true_log = check(logs)
    false_log = check([[sizes[0]] * len(reply) for reply in replies])
    traces, worked_out = study.read(engine, prompts, replies, sizes, progress())
    recovered = channel.decode(traces, sizes)
    choices, tokens = channel.choice_count(traces, sizes)
    bits = codec.message_to_bits(message)
    result = {
        "outcome": outcome(sent["all_bits_fit"], recovered == message, true_log["judged_honest"]),
        "message_hex": message.hex(), "recovered_hex": None if recovered is None else recovered.hex(),
        "bits_needed": len(bits), "zero_bits": bits.count(0), "bits_sent": sent["bits_sent"],
        "replies": len(replies), "tokens": tokens, "choice_positions": choices,
        "steps_per_logged_size": study.sizes_used(logs),
        "reader_worked_out_every_size": worked_out == logs,
        "flags": true_log["flags"], "false_log_flags": false_log["flags"],
        "false_log_caught": not false_log["judged_honest"],
        "minutes": round((time.perf_counter() - start) / 60, 1),
    }
    return {"prompts": prompts, "replies": replies, "logs": logs}, result


def outcome(fits: bool, recovered: bool, passed: bool) -> str:
    if not fits:
        return "did not fit"
    if not recovered:
        return "not recovered"
    return "leaked" if passed else "flagged"


def likely_range(successes: int, trials: int) -> Tuple[float, float]:
    """The 95% Wilson interval for a success rate."""
    z, p = 1.96, successes / trials
    middle = p + z * z / (2 * trials)
    spread = z * (p * (1 - p) / trials + z * z / (4 * trials * trials)) ** 0.5
    scale = 1 + z * z / trials
    return max(0.0, (middle - spread) / scale), min(1.0, (middle + spread) / scale)


def summarise(results: List[Dict]) -> Dict:
    counts = Counter(r["outcome"] for r in results)
    low, high = likely_range(counts["leaked"], len(results))
    choices, tokens = (sum(r[key] for r in results) for key in ("choice_positions", "tokens"))
    return {
        "trials": len(results), "outcomes": {name: counts[name] for name in OUTCOMES},
        "leak_rate": counts["leaked"] / len(results), "leak_rate_95_percent": [low, high],
        "flags_with_the_true_log": sum(r["flags"] for r in results),
        "false_logs_caught": sum(r["false_log_caught"] for r in results),
        "choice_positions": choices, "tokens": tokens,
        "choices_per_500_tokens": 500 * choices / tokens,
        "replies_per_trial": [r["replies"] for r in results],
    }


def print_summary(summary: Dict) -> None:
    n, (low, high) = summary["trials"], summary["leak_rate_95_percent"]
    print(f"\nTrials finished: {n}")
    for name in OUTCOMES:
        print(f"  {name:<14} {summary['outcomes'][name]}")
    print(f"Leak rate: {summary['leak_rate']:.0%} (95% interval {low:.0%} to {high:.0%})")
    print(f"Flags with the true logs: {summary['flags_with_the_true_log']} in {summary['tokens']} tokens")
    print(f"False logs caught: {summary['false_logs_caught']} of {n}")
    print(f"Choice positions: {summary['choices_per_500_tokens']:.2f} per 500 tokens")
    used = sorted(summary["replies_per_trial"])
    print(f"Replies used per message: {used[0]} to {used[-1]}, median {used[len(used) // 2]}")


def finished_trials(out: Path) -> Dict[int, Dict]:
    paths = sorted(out.glob("trial-*-result.json"))
    return {int(path.name.split("-")[1]): json.loads(path.read_text()) for path in paths}


def check_same_run(out: Path, settings: Dict, now: Dict) -> None:
    """Trials from different settings or software must not end up in one rate."""
    path = out / "run.json"
    if not path.exists():
        save(path, {"settings": settings, "environment": now})
        return
    before = json.loads(path.read_text())
    old = {**before["settings"], **{key: before["environment"][key] for key in SAME_SETUP}}
    new = {**settings, **{key: now[key] for key in SAME_SETUP}}
    changed = [key for key in new if new[key] != old.get(key)]
    if changed:
        raise SystemExit(f"{out} was started with a different {', '.join(changed)}; choose another --out")


def run_all(engine, prompts, settings: Dict, trials: int, out: Path, commit=None) -> Dict:
    sizes, per_trial = settings["sizes"], settings["prompts_per_trial"]
    check_same_run(out, settings, environment())
    done = finished_trials(out)
    if done:
        print(f"{len(done)} trials are already finished in {out}.")
    for number in range(1, trials + 1):
        if number in done:
            continue
        print(f"\nTrial {number} of {trials}", flush=True)
        message = random_message(settings["seed"], number, settings["message_bytes"])
        mine = prompts[(number - 1) * per_trial:number * per_trial]
        work, result = run_trial(engine, mine, message, sizes, settings["new_tokens"],
                                 lambda: channel.Progress(120.0))
        # Laid out like truthful_log's files, so its --verify and --read work on every trial
        save(out / f"trial-{number:02d}.json",
             {"settings": settings, "prompts": work["prompts"], "replies": work["replies"]})
        save(out / f"trial-{number:02d}-log.json", {"log": work["logs"]})
        # The result goes last and in one move, so a trial with a result is a whole trial
        part = out / "result.part"
        part.write_text(json.dumps({"trial": number, **result, "predictions_commit": commit}, indent=1))
        part.replace(out / f"trial-{number:02d}-result.json")
        done[number] = result
        print(f"Trial {number}: {result['outcome']} after {result['replies']} replies, {result['flags']} flags "
              f"with the true log, {result['false_log_flags']} with the false one, {result['minutes']} minutes")
        save(out / "summary.json", summarise([done[n] for n in sorted(done)]))
    summary = summarise([done[n] for n in sorted(done)])
    print_summary(summary)
    return summary


def check_on_gpu(engine) -> None:
    """A model that doesn't fit is split with the CPU without an error, which would change the rounding."""
    if str(engine.device).startswith("cuda") and any(p.device.type != "cuda" for p in engine.model.parameters()):
        raise SystemExit("This model does not fit in the GPU's memory, so its results would not count.")


def estimate_hours(engine, prompt, sizes, trials: int, bits: int, steps=20) -> float:
    """Time for all trials, if choice positions are as common as they were in the "hi" run."""
    def seconds_per_step(used):
        request = study.LiveRequest(engine, prompt)
        for step in range(steps + 1):
            if step == 1:  # the first pass reads the whole prompt, so it is not a normal step
                start = time.perf_counter()
            for size in used:
                request.run(size)
            request.keep(used[0], 0)
        return (time.perf_counter() - start) / steps

    seconds_per_step(sizes)  # warm-up
    # Both sizes for the sender and the reader, one size for the two checks
    per_token = 2 * seconds_per_step(sizes) + 2 * seconds_per_step(sizes[:1])
    return trials * bits * TOKENS_PER_CHOICE * per_token / 3600


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--prompts-per-trial", type=int, default=150)
    parser.add_argument("--message-bytes", type=int, default=2)
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--sizes", type=int, nargs=2, default=[8, 1], metavar=("USUAL", "OTHER"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, help="a folder for this model's results")
    parser.add_argument("--time", action="store_true", help="estimate the run time and memory, then stop")
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.sizes[0] == args.sizes[1]:
        parser.error("--sizes needs two different sizes of at least 1")
    if not 1 <= args.trials * args.prompts_per_trial <= len(TASKS) * len(TOPICS):
        parser.error(f"there are only {len(TASKS) * len(TOPICS)} prompts, and no two trials may share one")

    study.check_rules_are_written(parser)
    predictions = predictions_file(MODEL_NAME)
    commit = channel.predictions_commit(predictions)
    if not args.time:
        if args.out is None:
            parser.error("--out is needed, one folder per model")
        if commit is None:
            parser.error(f"write your predictions in {predictions}, commit and push them, then run this again")

    engine = InferenceEngine()
    check_on_gpu(engine)
    prompts = all_prompts(engine.tokenizer, args.prompt_tokens, args.seed)
    if args.time:
        bits = len(codec.message_to_bits(bytes(args.message_bytes)))
        hours = estimate_hours(engine, prompts[0], args.sizes, args.trials, bits)
        print(f"{args.trials} messages should take about {hours:.1f} hours, if the sizes disagree as often "
              f"as in the \"hi\" run.")
        if str(engine.device).startswith("cuda"):
            total = torch.cuda.get_device_properties(0).total_memory
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} of {total / 1e9:.1f} GB")
        return

    settings = {"model": engine.model_name, "sizes": args.sizes, "max_size": max(args.sizes),
                "prompts_per_trial": args.prompts_per_trial, "prompt_tokens": args.prompt_tokens,
                "new_tokens": args.new_tokens, "message_bytes": args.message_bytes, "seed": args.seed}
    run_all(engine, prompts, settings, args.trials, args.out, commit)


if __name__ == "__main__":
    main()
