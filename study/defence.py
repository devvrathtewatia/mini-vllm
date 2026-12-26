"""The defence, part 1: catch a server that breaks its batch-size promise.

The attack hid a message by choosing between batch size 1 and batch size 8 at
each step. The defence takes that choice away: the server promises one batch
size, and a verifier re-runs its replies at that size and flags every token that
does not match.

Three servers all make the same promise, to run every step at batch size 8:

  honest   keeps it. It answers different prompts together in real batches of 8,
           through InferenceEngine. Empty rows are filled, so the shape never
           changes.
  small    breaks it without hiding anything. It runs every prompt alone.
  cheater  breaks it to hide a message. It is the attack's sender, except that it
           falls back to size 8 when it has no bit to send. The attack fell back
           to size 1, which would break this promise at nearly every step.

The verifier gets only the prompts, the replies, the promised size and the token
limit. It never sees which server it is checking, or that a message exists. It
re-runs each reply as 8 identical rows, so it does not know the neighbours that
the honest server's prompts had.

What this does and does not cover: every prompt has the same length, so no row is
padded. The verifier uses the same machine and software as the server. As in the
attack, the cheater keeps one running cache per size from the first token; a
server that moves one live request between sizes is not modelled.

The rule that turns a re-run into flags lives in ``study/verifier_rule.py`` and
is written by hand. This file never decides a flag itself.

Usage:
  python -m study.defence --time      # run time and memory only, no results
  python -m study.defence --message "hi" --out study/results/defence
  python -m study.defence --verify study/results/defence/honest.json
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from benchmark.common import environment, save
from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study import verifier_rule as rule

PREDICTIONS = "PREDICTIONS-defence.md"
SERVERS = ("honest", "small", "cheater")


def generate_fixed(engine, prompts: Sequence[Sequence[int]], size: int, new_tokens: int):
    """Answer up to ``size`` prompts in a batch of exactly ``size`` rows.

    Empty rows hold a copy of the first prompt and stop after one token. The
    engine keeps finished rows in the batch, so the shape stays the same.
    """
    if not 1 <= len(prompts) <= size:
        raise ValueError(f"need between 1 and {size} prompts, got {len(prompts)}")
    fillers = size - len(prompts)
    rows = [list(p) for p in prompts] + [list(prompts[0])] * fillers
    limits = [new_tokens] * len(prompts) + [1] * fillers
    return engine.generate_from_ids(rows, limits)[:len(prompts)]


def honest_replies(engine, prompts, size, new_tokens, progress=None) -> List[List[int]]:
    replies = []
    for first in range(0, len(prompts), size):
        results = generate_fixed(engine, prompts[first:first + size], size, new_tokens)
        replies += [r.token_ids for r in results]
        if progress:
            progress("honest server", len(replies), len(prompts))
    return replies


def small_replies(engine, prompts, new_tokens, progress=None) -> List[List[int]]:
    replies = []
    for prompt in prompts:
        replies.append(engine.generate_from_ids([prompt], [new_tokens])[0].token_ids)
        if progress:
            progress("small-batch server", len(replies), len(prompts))
    return replies


def verify(engine, prompts, replies, size, new_tokens, progress=None,
           decoder_cls=channel.SizedDecoder) -> List[List[int]]:
    """Re-run every reply at the promised size and collect your rule's flags."""
    flags = []
    for prompt, reply in zip(prompts, replies):
        trace = channel.replay_trace(engine, prompt, reply, [size], decoder_cls)
        expected = [options[size] for options, _ in trace]
        flags.append(list(rule.flag_reply(list(reply), expected, engine.eos_token_id, new_tokens)))
        if progress:
            progress("verifying", len(flags), len(prompts))
    return flags


def report(replies, flags) -> Dict:
    return {
        "tokens": sum(len(r) for r in replies),
        "flags": sum(len(f) for f in flags),
        "replies": len(replies),
        "replies_flagged": sum(bool(f) for f in flags),
        "judged_honest": bool(rule.server_is_honest(flags)),
        "flagged_steps": flags,
    }


def print_report(name: str, r: Dict) -> None:
    print(f"{name:<8} {r['flags']:5d} flags in {r['tokens']} tokens, "
          f"{r['replies_flagged']:3d} of {r['replies']} replies flagged, "
          f"verdict: {'honest' if r['judged_honest'] else 'broke the promise'}")


def check_rule_is_written(parser) -> None:
    """Fail now, not after the slow part."""
    try:
        rule.server_is_honest([rule.flag_reply([5, 0], [5, 0], 0, 4)])
    except NotImplementedError:
        parser.error("write the two functions in study/verifier_rule.py first")


def run_experiment(engine, prompts, message: bytes, promised: int, other: int, new_tokens: int,
                   out: Path, commit=None) -> Dict:
    eos = engine.eos_token_id
    # The attack falls back to the first size in the list when it has no bit to send
    sizes = [promised, other]
    settings = {"model": engine.model_name, "promised_size": promised, "other_size": other,
                "count": len(prompts), "new_tokens": new_tokens}

    print("Making the replies...", flush=True)
    sent = channel.send(engine, prompts, message, sizes, new_tokens, eos, channel.Progress())
    replies = {
        "honest": honest_replies(engine, prompts, promised, new_tokens, channel.Progress()),
        "small": small_replies(engine, prompts, new_tokens, channel.Progress()),
        "cheater": sent["replies"],
    }
    for name in SERVERS:  # saved before anything is checked
        save(out / f"{name}.json", {"settings": settings, "prompts": prompts, "replies": replies[name]})

    # Is the cheating real? The attack's own reader has to get the message back.
    print("Reading the cheater's message back...", flush=True)
    recovered = channel.decode(
        [channel.replay_trace(engine, p, r, sizes) for p, r in zip(prompts, replies["cheater"])], sizes)

    record = {
        "environment": environment(), "predictions_commit": commit, "settings": settings,
        "cheater": {"message_hex": message.hex(), "bits_needed": len(codec.message_to_bits(message)),
                    "bits_sent": len(sent["bits_sent"]), "all_bits_fit": sent["all_bits_fit"],
                    "message_recovered": recovered == message},
        "servers": {},
    }
    for name in SERVERS:
        print(f"Checking the {name} server...", flush=True)
        flags = verify(engine, prompts, replies[name], promised, new_tokens, channel.Progress())
        record["servers"][name] = report(replies[name], flags)
    save(out / "summary.json", record)
    return record


def verify_file(engine, path: Path) -> Dict:
    """Check one saved set of replies in a fresh process."""
    data = json.loads(path.read_text())
    settings = data["settings"]
    flags = verify(engine, data["prompts"], data["replies"], settings["promised_size"],
                   settings["new_tokens"], channel.Progress())
    result = report(data["replies"], flags)
    print("")
    print_report(path.stem, result)
    return result


def estimate_minutes(engine, prompt, promised, other, count, new_tokens, steps=20) -> float:
    """An upper limit for the whole run: it assumes that no reply stops early."""
    both, _ = channel.measure_time(engine, prompt, [promised, other], steps)
    # Honest batches, small batches, three checks: each at most one step at both sizes
    passes = 2 + 1 / promised + 1 + 3
    return passes * count * new_tokens * both / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--promised-size", type=int, default=8)
    parser.add_argument("--other-size", type=int, default=1, help="the size the cheater switches to")
    parser.add_argument("--message", default="hi")
    parser.add_argument("--out", type=Path, default=Path("study/results/defence"))
    parser.add_argument("--time", action="store_true", help="estimate the run time and memory, then stop")
    parser.add_argument("--verify", type=Path, metavar="REPLIES_JSON",
                        help="check one saved replies file in a fresh process, then stop")
    args = parser.parse_args()
    if args.promised_size == args.other_size:
        parser.error("--promised-size and --other-size must differ")

    if args.time:
        engine = InferenceEngine()
        prompt = channel.make_prompts(engine.tokenizer, args.prompt_tokens)[0]
        minutes = estimate_minutes(engine, prompt, args.promised_size, args.other_size, args.count, args.new_tokens)
        print(f"The whole run should take at most about {minutes:.0f} minutes.")
        if str(engine.device).startswith("cuda"):
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return

    check_rule_is_written(parser)
    if args.verify:
        verify_file(InferenceEngine(), args.verify)
        return
    commit = channel.predictions_commit(PREDICTIONS)
    if commit is None:
        parser.error(f"write your predictions in {PREDICTIONS}, commit and push them, then run this again")
    if (args.out / "summary.json").exists():
        parser.error(f"{args.out} already holds results; choose another --out")

    engine = InferenceEngine()
    prompts = channel.make_prompts(engine.tokenizer, args.prompt_tokens)[:args.count]
    start = time.perf_counter()
    record = run_experiment(engine, prompts, args.message.encode("utf-8"), args.promised_size,
                            args.other_size, args.new_tokens, args.out, commit)
    cheat = record["cheater"]
    print(f"\nDone in {(time.perf_counter() - start) / 60:.0f} minutes. Promise: every step at batch size "
          f"{args.promised_size}.\n")
    for name in SERVERS:
        print_report(name, record["servers"][name])
    print(f"\nThe cheater placed {cheat['bits_sent']} of {cheat['bits_needed']} bits, and a reader got the "
          f"message back: {cheat['message_recovered']}")
    if not cheat["message_recovered"]:
        print("So the cheater did not manage to hide the message, and catching it proves less.")
    print(f"\nCheck one server again in a fresh process with:  python -m study.defence --verify "
          f"{args.out / 'honest.json'}")


if __name__ == "__main__":
    main()
