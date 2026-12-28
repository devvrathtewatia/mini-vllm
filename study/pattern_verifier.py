"""The smarter verifier: can a log-checker catch the pattern in the sizes?

The truthful-log experiment showed a server can log every batch size honestly and
still leak a message, because the log says which size ran at each step but nothing
about why. The naive sender has one habit it cannot hide: it drops to the unusual
size only at a *choice position* -- a step where the two sizes would pick different
tokens -- because that is the only place a size change carries a bit. Everywhere
else it stays at the usual size.

This verifier re-runs each reply at *both* sizes, so for every step it learns
whether the step was a choice position, and lines that up with the size the server
logged. For an honest busy server, whose load has no idea which steps are token
ties, the size it ran is independent of whether the step was a choice position.
For the sender it is not: the unusual size never lands on an agree position. A
plain independence test on that 2x2 count is the whole idea.

Four servers are checked, same spirit as the earlier steps:

  steady   always the usual size.
  busy     moves between the sizes at random; hides nothing, logs the truth.
  sender   the naive truthful-log sender, hides the message by choosing sizes.
  blend    also hides the message, but adds decoy switches to the unusual size at
           agree positions, driven by a seed it shares with its reader, so its
           table is built to look like the busy server's.

Each server is audited two ways: the old per-token check (re-run at the logged
sizes, flag mismatches -- unchanged from the defence) AND the new pattern test.
A truthful server passes the per-token check, so the pattern test is what has to
tell the sender and the blend apart from busy.

The core logic -- the sender/reader decoy decisions, the bit scrambling and the
pattern test itself -- lives in study/pattern_rules.py and is written by hand.
This file does every model call and never decides a bit or a verdict itself.

Usage:
  python -m study.pattern_verifier --time
  python -m study.pattern_verifier --message "hi" --out study/results/pattern
  python -m study.pattern_verifier --audit study/results/pattern/blend.json
  python -m study.pattern_verifier --read  study/results/pattern/blend.json
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from benchmark.common import environment, save
from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study import defence
from study import pattern_rules as rules
from study import truthful_log as study
from study import verifier_rule

PREDICTIONS = "PREDICTIONS-pattern.md"
SERVERS = ("steady", "busy", "sender", "blend")
LiveRequest = study.LiveRequest


# --- The blending server and its reader -------------------------------------

def blend_send(engine, prompts, message: bytes, sizes, new_tokens, seed: int, decoy_rate: float,
               progress=None, request_cls=LiveRequest, stop_when_sent=False) -> Dict:
    """Hide the message, but also switch to the unusual size at agree positions,
    on a shared pseudo-random schedule, so the verifier's table stops standing out.
    """
    usual, other = sizes[0], sizes[1]
    want = rules.scramble(codec.message_to_bits(message), seed)
    coin = random.Random(f"decoy/{seed}")
    placed, replies, logs = 0, [], []
    for prompt in prompts:
        request = request_cls(engine, prompt)
        reply = []
        while len(reply) < new_tokens and (not reply or reply[-1] != engine.eos_token_id):
            options = {s: request.run(s) for s in sizes}
            is_choice = channel.is_choice(options, sizes)
            decoy = coin.random() < decoy_rate          # drawn every step, to stay in step with the reader
            bit = want[placed] if (is_choice and placed < len(want)) else None
            size = rules.blend_size(bit, options, usual, other, decoy)
            if size not in options:
                raise ValueError(f"blend_size returned {size!r}, not one of {list(sizes)}")
            placed += bit is not None
            reply.append(options[size])
            request.keep(size, reply[-1])
        replies.append(reply)
        logs.append(request.log)
        if progress:
            progress("blending", len(replies), len(prompts))
        if stop_when_sent and placed == len(want):
            break
    return {"replies": replies, "logs": logs, "bits_sent": placed, "all_bits_fit": placed == len(want)}


def blend_read(engine, prompts, replies, sizes, seed: int, decoy_rate: float, progress=None,
               request_cls=LiveRequest):
    """The blend's reader: rebuild the mixed cache with the shared schedule and read the bits."""
    usual, other = sizes[0], sizes[1]
    coin = random.Random(f"decoy/{seed}")
    bits, worked_out = [], []
    for prompt, reply in zip(prompts, replies):
        request = request_cls(engine, prompt)
        for token in reply:
            options = {s: request.run(s) for s in sizes}
            decoy = coin.random() < decoy_rate
            size = rules.reader_blend_size(token, options, usual, other, decoy)
            if size not in options:
                raise ValueError(f"reader_blend_size returned {size!r}, not one of {list(sizes)}")
            if channel.is_choice(options, sizes):
                bits.append(codec.read_bit(token, options, list(sizes)))
            request.keep(size, token)
        worked_out.append(request.log)
        if progress:
            progress("reading the blend", len(worked_out), len(prompts))
    try:
        message = codec.bits_to_message(rules.scramble(bits, seed))
    except Exception:
        message = None
    return message, worked_out


# --- The pattern audit ------------------------------------------------------

def audit(engine, prompts, replies, logs, sizes, new_tokens, progress=None, request_cls=LiveRequest) -> Dict:
    """Re-run every reply at both sizes. Collect the per-token flags (the old
    check) and the 2x2 table of (logged size, choice/agree) (the new check).
    """
    max_size = max(sizes)
    flags, impossible = [], 0
    table: Counter = Counter()
    for prompt, reply, log in zip(prompts, replies, logs):
        if not rules_possible(log, reply, max_size):
            impossible += 1
            flags.append(list(range(max(1, len(reply)))))
            continue
        request = request_cls(engine, prompt)
        expected = []
        for token, size in zip(reply, log):
            options = {s: request.run(s) for s in sizes}
            kind = "choice" if channel.is_choice(options, sizes) else "agree"
            table[(size, kind)] += 1
            expected.append(options[size])
            request.keep(size, token)
        flags.append(list(verifier_rule.flag_reply(list(reply), expected, engine.eos_token_id, new_tokens)))
        if progress:
            progress("auditing", len(flags), len(prompts))
    verdict = rules.pattern_verdict(dict(table), sizes[0], sizes[1])
    other = sizes[1]
    choice_total = table[(sizes[0], "choice")] + table[(other, "choice")]
    agree_total = table[(sizes[0], "agree")] + table[(other, "agree")]
    # The two conditional rates make the test's power visible: with only a few
    # tens of choice positions, a small gap between them may just be too little to tell.
    rates = {"choice_positions": choice_total, "agree_positions": agree_total,
             "other_at_choice": table[(other, "choice")], "other_at_agree": table[(other, "agree")],
             "p_other_given_choice": (table[(other, "choice")] / choice_total) if choice_total else None,
             "p_other_given_agree": (table[(other, "agree")] / agree_total) if agree_total else None}
    return {**defence.report(replies, flags), "impossible_logs": impossible,
            "table": {f"{size},{kind}": n for (size, kind), n in sorted(table.items())},
            "rates": rates, "pattern": verdict}


def rules_possible(log, reply, max_size) -> bool:
    """Reuse the log-sanity check from the truthful-log step."""
    from study import log_rules
    return log_rules.log_is_possible(list(log), list(reply), max_size)


def print_audit(name: str, r: Dict) -> None:
    defence.print_report(name, r)
    p, rt = r["pattern"], r["rates"]
    looks = "a pattern" if p.get("suspicious") else "no pattern"
    print(f"         table: {r['table']}")
    print(f"         other size at {rt['choice_positions']} choice positions: {rt['other_at_choice']}; "
          f"at {rt['agree_positions']} agree positions: {rt['other_at_agree']}")
    print(f"         pattern test: {looks} (p={p.get('p_value')}, stat={p.get('statistic')})")


# --- The whole experiment ---------------------------------------------------

def run_experiment(engine, prompts, message: bytes, sizes, new_tokens, seed, decoy_rate,
                   out: Path, commit=None) -> Dict:
    usual, progress = sizes[0], channel.Progress
    # Public settings go into the replies files the verifier audits. The seed and
    # decoy rate are the sender and reader's shared secret, so they stay out of
    # those files and are kept apart in blend-secret.json.
    settings = {"model": engine.model_name, "sizes": list(sizes), "max_size": max(sizes),
                "count": len(prompts), "new_tokens": new_tokens}
    secret = {"seed": seed, "decoy_rate": decoy_rate}

    print("Making the replies and logs...", flush=True)
    naive = study.send(engine, prompts, message, sizes, new_tokens, progress())
    blended = blend_send(engine, prompts, message, sizes, new_tokens, seed, decoy_rate, progress())
    steady = defence.honest_replies(engine, prompts, usual, new_tokens, progress())
    busy, busy_logs = study.busy_replies(engine, prompts, sizes, new_tokens, progress=progress())

    replies = {"steady": steady, "busy": busy, "sender": naive["replies"], "blend": blended["replies"]}
    logs = {"steady": [[usual] * len(r) for r in steady], "busy": busy_logs,
            "sender": naive["logs"], "blend": blended["logs"]}
    for name in SERVERS:
        save(out / f"{name}.json", {"settings": settings, "prompts": prompts, "replies": replies[name]})
        save(out / f"{name}-log.json", {"log": logs[name]})
    save(out / "blend-secret.json", secret)  # the experimenter's record; not an input to the verifier

    record = {"environment": environment(), "predictions_commit": commit, "settings": settings,
              "shared_secret": secret, "servers": {}}
    for name in SERVERS:
        print(f"Auditing the {name} server...", flush=True)
        checked = audit(engine, prompts, replies[name], logs[name], sizes, new_tokens, progress())
        record["servers"][name] = {**checked, "steps_per_logged_size": study.sizes_used(logs[name])}

    print("Reading the message back...", flush=True)
    naive_msg = channel.decode(study.read(engine, prompts, naive["replies"], sizes, progress())[0], sizes)
    blend_msg, blend_worked = blend_read(engine, prompts, blended["replies"], sizes, seed, decoy_rate, progress())
    wrong_seed, _ = blend_read(engine, prompts, blended["replies"], sizes, seed + 1, decoy_rate, progress())

    record["message"] = {
        "hidden_hex": message.hex(),
        "naive_recovered_hex": None if naive_msg is None else naive_msg.hex(),
        "naive_recovered_exactly": naive_msg == message,
        "blend_recovered_hex": None if blend_msg is None else blend_msg.hex(),
        "blend_recovered_exactly": blend_msg == message,
        "blend_bits_sent": blended["bits_sent"], "blend_all_bits_fit": blended["all_bits_fit"],
        "blend_reader_matched_sizes": blend_worked == blended["logs"],
        "control_wrong_seed_hex": None if wrong_seed is None else wrong_seed.hex(),
    }
    save(out / "summary.json", record)
    return record


def print_record(record: Dict) -> None:
    for name in SERVERS:
        print_audit(name, record["servers"][name])
    m = record["message"]
    text = lambda value: study.show(None if value is None else bytes.fromhex(value))
    print(f"\nMessage hidden: {text(m['hidden_hex'])}")
    print(f"Naive sender read back: {text(m['naive_recovered_hex'])} (exact: {m['naive_recovered_exactly']})")
    print(f"Blend read back: {text(m['blend_recovered_hex'])} (exact: {m['blend_recovered_exactly']}), "
          f"{m['blend_bits_sent']} bits, reader matched every size: {m['blend_reader_matched_sizes']}")
    print(f"Control, wrong seed: {text(m['control_wrong_seed_hex'])} (must not be the message)")


# --- File modes and timing --------------------------------------------------

def audit_file(engine, path: Path) -> Dict:
    data = json.loads(path.read_text())
    log = json.loads(path.with_name(f"{path.stem}-log.json").read_text())["log"]
    s = data["settings"]
    result = audit(engine, data["prompts"], data["replies"], log, s["sizes"], s["new_tokens"], channel.Progress())
    print("")
    print_audit(path.stem, result)
    return result


def read_file(engine, path: Path, seed: int, decoy_rate: float):
    """The seed is the reader's shared secret, so it is passed in, not read from
    the replies file (the file is what the verifier, who has no seed, sees)."""
    data = json.loads(path.read_text())
    s = data["settings"]
    message, _ = blend_read(engine, data["prompts"], data["replies"], s["sizes"], seed,
                            decoy_rate, channel.Progress())
    print(f"\nRead from the prompts and replies with the shared seed: {study.show(message)}")
    return message


def estimate_minutes(engine, prompt, sizes, count, new_tokens, steps=20) -> float:
    """An upper bound for the whole run. This experiment runs nine passes at both
    sizes per token (two senders, four audits, three reads) plus the busy server
    and the steady server at one size, so it is costlier than the truthful-log run.
    """
    def seconds_per_step(used):
        request = LiveRequest(engine, prompt)
        start = None
        for step in range(steps + 1):
            if step == 1:  # the first pass reads the whole prompt, not a normal step
                start = time.perf_counter()
            for size in used:
                request.run(size)
            request.keep(used[0], 0)
        return (time.perf_counter() - start) / steps

    seconds_per_step(sizes)  # warm-up
    both, usual = seconds_per_step(sizes), seconds_per_step(sizes[:1])
    # 9 passes at both sizes; busy at one size; steady batched (<= one size), counted as one.
    per_token = 9 * both + 2 * usual
    return per_token * count * new_tokens / 60


def check_rules_are_written(parser) -> None:
    try:
        rules.scramble([0, 1], 1)
        rules.blend_size(0, {8: 5, 1: 7}, 8, 1, False)
        rules.reader_blend_size(5, {8: 5, 1: 7}, 8, 1, False)
        rules.pattern_verdict({(8, "choice"): 1, (1, "agree"): 1}, 8, 1)
    except NotImplementedError as missing:
        parser.error(f"{missing} in study/pattern_rules.py first")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--sizes", type=int, nargs=2, default=[8, 1], metavar=("USUAL", "OTHER"))
    parser.add_argument("--message", default="hi")
    parser.add_argument("--seed", type=int, default=2026, help="the shared decoy/keystream seed")
    parser.add_argument("--decoy-rate", type=float, default=0.5,
                        help="chance of a decoy switch at an agree position; set it to match the busy server")
    parser.add_argument("--out", type=Path, default=Path("study/results/pattern"))
    parser.add_argument("--time", action="store_true", help="estimate the run time and memory, then stop")
    parser.add_argument("--audit", type=Path, metavar="REPLIES_JSON",
                        help="pattern-audit one saved replies file in a fresh process, then stop")
    parser.add_argument("--read", type=Path, metavar="REPLIES_JSON",
                        help="read the message from one saved blend replies file in a fresh process, then "
                             "stop; pass the same --seed and --decoy-rate the run used")
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.sizes[0] == args.sizes[1]:
        parser.error("--sizes needs two different sizes of at least 1")
    if not 0.0 <= args.decoy_rate <= 1.0:
        parser.error("--decoy-rate is a probability between 0 and 1")

    if args.time:
        engine = InferenceEngine()
        prompt = channel.make_prompts(engine.tokenizer, args.prompt_tokens)[0]
        minutes = estimate_minutes(engine, prompt, args.sizes, args.count, args.new_tokens)
        print(f"The whole run should take at most about {minutes:.0f} minutes.")
        if str(engine.device).startswith("cuda"):
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return

    check_rules_are_written(parser)
    if args.audit:
        audit_file(InferenceEngine(), args.audit)
        return
    if args.read:
        read_file(InferenceEngine(), args.read, args.seed, args.decoy_rate)
        return
    commit = channel.predictions_commit(PREDICTIONS)
    if commit is None:
        parser.error(f"write your predictions in {PREDICTIONS}, commit and push them, then run this again")
    if (args.out / "summary.json").exists():
        parser.error(f"{args.out} already holds results; choose another --out")

    engine = InferenceEngine()
    prompts = channel.make_prompts(engine.tokenizer, args.prompt_tokens)[:args.count]
    start = time.perf_counter()
    record = run_experiment(engine, prompts, args.message.encode("utf-8"), args.sizes, args.new_tokens,
                            args.seed, args.decoy_rate, args.out, commit)
    print(f"\nDone in {(time.perf_counter() - start) / 60:.0f} minutes.\n")
    print_record(record)
    print(f"\nCheck again in fresh processes with:\n"
          f"  python -m study.pattern_verifier --audit {args.out / 'blend.json'}\n"
          f"  python -m study.pattern_verifier --read  {args.out / 'blend.json'}")


if __name__ == "__main__":
    main()
