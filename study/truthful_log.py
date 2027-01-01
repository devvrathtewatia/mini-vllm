"""Does an honest log stop the leak? The truthful-log experiment.

The defence caught a server that broke its promise to run every step at batch
size 8. A softer rule lets the server choose, as long as it logs the batch size
of every step. The verifier then re-runs each reply at the logged sizes and
flags every token that does not match. The question here is whether a server can
keep that log truthfully and still hide a message in which sizes it picks.

One live request, one cache. The earlier experiments kept a separate cache per
batch size, each run at its size from the first token. No single list of sizes
describes a cache like that, so it could not be logged truthfully. Here each
request has one cache, built up by whichever sizes were really used, and the
sender, the reader and the verifier each rebuild that same mixed cache.

Four sets of replies and logs are checked:

  steady  always size 8, in the engine's real batches of 8 different prompts.
  busy    moves between the sizes at random, as if the load kept changing. It
          hides nothing and logs the truth.
  sender  hides the message by choosing sizes, and logs the truth.
  liar    the sender's replies with a log that says size 8 at every step. If this
          one passes, the check is blind and the sender's result means nothing.

The verifier gets the prompts, replies, logs, largest allowed size and token
limit. The reader gets the prompts and replies only, never a log. Replies and
logs are saved in separate files to keep that plain.

What this does and does not cover: the live request is run as identical rows,
not next to other people's requests. The sender tries both sizes at each step
and keeps one; the log lists the pass that was kept, not the one thrown away.
The verifier uses the same machine and software as the server.

The rules live in ``study/log_rules.py`` and are written by hand. The flags and
the verdict come from ``study/verifier_rule.py``, unchanged from the defence.

Usage:
  python -m study.truthful_log --time      # run time and memory only, no results
  python -m study.truthful_log --message "hi" --out study/results/truthful-log
  python -m study.truthful_log --verify study/results/truthful-log/sender.json
  python -m study.truthful_log --read study/results/truthful-log/sender.json
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from transformers import DynamicCache

from benchmark.common import environment, save
from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study import defence
from study import log_rules as rules
from study import verifier_rule

PREDICTIONS = "PREDICTIONS-log.md"
SERVERS = ("steady", "busy", "sender", "liar")


class LiveRequest:
    """One request with one cache, whose batch size can change at every step.

    ``run`` tries the next step at a size and returns the token that size picks.
    Nothing is kept until ``keep`` says which size the step really used and which
    token was sent. The cache then continues from that pass alone. ``log`` holds
    the number of rows in each kept pass, read from the pass itself.
    """

    def __init__(self, engine: InferenceEngine, prompt_ids: Sequence[int]):
        self.engine = engine
        self.log: List[int] = []
        self._kept = []                 # one row of (keys, values) per layer
        self._seen = 0                  # tokens already in the cache
        self._next = list(prompt_ids)   # tokens the next pass feeds in
        self._tried: Dict[int, tuple] = {}
        self.gaps: Dict[int, float] = {}  # for each size tried at this step, best score minus second best

    def run(self, size: int) -> int:
        if size not in self._tried:
            cache = DynamicCache()
            for layer, (keys, values) in enumerate(self._kept):
                cache.update(keys.expand(size, -1, -1, -1), values.expand(size, -1, -1, -1), layer)
            device, total = self.engine.device, self._seen + len(self._next)
            input_ids = torch.tensor([self._next] * size, device=device)
            with torch.no_grad():
                out = self.engine.model(
                    input_ids=input_ids,
                    attention_mask=torch.ones((size, total), dtype=torch.long, device=device),
                    position_ids=torch.arange(self._seen, total, device=device).repeat(size, 1),
                    past_key_values=cache, use_cache=True,
                )
            # Every row is the same request, so row 0 is enough to carry on from
            row = [(layer.keys[:1].clone(), layer.values[:1].clone()) for layer in out.past_key_values.layers]
            self._tried[size] = (int(out.logits[0, -1].argmax()), row, input_ids.shape[0])
            best, second = out.logits[0, -1].topk(2).values.tolist()
            self.gaps[size] = best - second
        return self._tried[size][0]

    def keep(self, size: int, token: int) -> None:
        _, self._kept, rows = self._tried[size]
        self.log.append(rows)
        self._seen += len(self._next)
        self._next, self._tried, self.gaps = [token], {}, {}


def make_reply(engine, prompt, choose, new_tokens, request_cls=LiveRequest):
    """Answer one prompt. ``choose(request)`` returns the size to use for the next step."""
    request, reply = request_cls(engine, prompt), []
    while len(reply) < new_tokens and (not reply or reply[-1] != engine.eos_token_id):
        size = choose(request)
        reply.append(request.run(size))
        request.keep(size, reply[-1])
    return reply, request.log


def busy_replies(engine, prompts, sizes, new_tokens, seed=0, progress=None, request_cls=LiveRequest):
    """A server whose load keeps changing: every step's size is a coin toss."""
    coin = random.Random(seed)
    replies, logs = [], []
    for prompt in prompts:
        reply, log = make_reply(engine, prompt, lambda request: coin.choice(sizes), new_tokens, request_cls)
        replies.append(reply)
        logs.append(log)
        if progress:
            progress("busy server", len(replies), len(prompts))
    return replies, logs


def send(engine, prompts, message: bytes, sizes, new_tokens, progress=None, request_cls=LiveRequest,
         stop_when_sent=False) -> Dict:
    """Hide the message. ``sizes[0]`` is the usual size.

    ``stop_when_sent`` leaves out the prompts after the reply that carries the last bit.
    """
    want = codec.message_to_bits(message)
    placed, traces = 0, []

    def choose(request):
        nonlocal placed
        options = {size: request.run(size) for size in sizes}
        choice = channel.is_choice(options, sizes)
        bit = want[placed] if choice and placed < len(want) else None
        size = rules.pick_size(bit, options, sizes[0])
        if size not in options:
            raise ValueError(f"pick_size returned {size!r}, which is not one of the sizes {list(sizes)}")
        placed += bit is not None
        traces[-1].append((options, options[size]))
        return size

    replies, logs = [], []
    for prompt in prompts:
        traces.append([])
        reply, log = make_reply(engine, prompt, choose, new_tokens, request_cls)
        replies.append(reply)
        logs.append(log)
        if progress:
            progress("hiding", len(replies), len(prompts))
        if stop_when_sent and placed == len(want):
            break
    return {"replies": replies, "logs": logs, "traces": traces,
            "bits_sent": placed, "all_bits_fit": placed == len(want)}


def read(engine, prompts, replies, sizes, progress=None, label="reading", request_cls=LiveRequest):
    """Re-run the replies without a log. Returns the traces and the sizes worked out.

    The reader has to work out every size, because the next step's cache depends
    on it. One wrong size and its cache is no longer the sender's.
    """
    traces, worked_out = [], []
    for prompt, reply in zip(prompts, replies):
        request, trace = request_cls(engine, prompt), []
        for token in reply:
            options = {size: request.run(size) for size in sizes}
            size = rules.work_out_size(token, options, sizes[0])
            if size not in options:
                raise ValueError(f"work_out_size returned {size!r}, which is not one of the sizes {list(sizes)}")
            trace.append((options, token))
            request.keep(size, token)
        traces.append(trace)
        worked_out.append(request.log)
        if progress:
            progress(label, len(traces), len(prompts))
    return traces, worked_out


def verify(engine, prompts, replies, logs, max_size, new_tokens, progress=None, request_cls=LiveRequest) -> Dict:
    """Re-run every reply at its logged sizes and collect the flags."""
    if not len(prompts) == len(replies) == len(logs):
        raise ValueError("every prompt needs one reply and one log")
    flags, impossible = [], 0
    for prompt, reply, log in zip(prompts, replies, logs):
        if rules.log_is_possible(list(log), list(reply), max_size):
            request, expected = request_cls(engine, prompt), []
            for token, size in zip(reply, log):
                expected.append(request.run(size))
                request.keep(size, token)
            flags.append(list(verifier_rule.flag_reply(list(reply), expected, engine.eos_token_id, new_tokens)))
        else:  # nothing to re-run it with, so no step is backed by the log
            impossible += 1
            flags.append(list(range(max(1, len(reply)))))
        if progress:
            progress("verifying", len(flags), len(prompts))
    return {**defence.report(replies, flags), "impossible_logs": impossible}


def sizes_used(logs) -> Dict[str, int]:
    return {str(size): steps for size, steps in sorted(Counter(s for log in logs for s in log).items())}


def show(message) -> str:
    return "nothing readable" if message is None else repr(message)


def check_rules_are_written(parser) -> None:
    """Fail now, not after the slow part."""
    try:
        rules.pick_size(None, {8: 5, 1: 5}, 8)
        rules.work_out_size(5, {8: 5, 1: 5}, 8)
        rules.log_is_possible([8], [5], 8)
    except NotImplementedError as missing:
        parser.error(f"{missing} in study/log_rules.py first")


def run_experiment(engine, prompts, message: bytes, sizes, new_tokens, out: Path, commit=None) -> Dict:
    usual, progress = sizes[0], channel.Progress
    settings = {"model": engine.model_name, "sizes": list(sizes), "max_size": max(sizes),
                "count": len(prompts), "new_tokens": new_tokens}

    print("Making the replies and logs...", flush=True)
    sent = send(engine, prompts, message, sizes, new_tokens, progress())
    steady = defence.honest_replies(engine, prompts, usual, new_tokens, progress())
    busy, busy_logs = busy_replies(engine, prompts, sizes, new_tokens, progress=progress())
    replies = {"steady": steady, "busy": busy, "sender": sent["replies"], "liar": sent["replies"]}
    logs = {"steady": [[usual] * len(r) for r in steady], "busy": busy_logs, "sender": sent["logs"],
            "liar": [[usual] * len(r) for r in sent["replies"]]}
    for name in SERVERS:  # saved before anything is checked
        save(out / f"{name}.json", {"settings": settings, "prompts": prompts, "replies": replies[name]})
        save(out / f"{name}-log.json", {"log": logs[name]})

    record = {"environment": environment(), "predictions_commit": commit, "settings": settings, "servers": {}}
    for name in SERVERS:
        print(f"Checking the {name} server against its log...", flush=True)
        checked = verify(engine, prompts, replies[name], logs[name], max(sizes), new_tokens, progress())
        record["servers"][name] = {**checked, "steps_per_logged_size": sizes_used(logs[name])}

    print("Reading the message from the prompts and replies alone...", flush=True)
    traces, worked_out = read(engine, prompts, sent["replies"], sizes, progress())
    wrong = prompts[1:] + prompts[:1]
    recovered = channel.decode(traces, sizes)
    found = {
        "wrong_rule": channel.decode(traces, sizes, flip=True),
        "wrong_prompts": channel.decode(
            read(engine, wrong, sent["replies"], sizes, progress(), "wrong prompts")[0], sizes),
        "busy_server": channel.decode(read(engine, prompts, busy, sizes, progress(), "busy server")[0], sizes),
    }
    choices, positions = channel.choice_count(traces, sizes)
    record["message"] = {
        "hidden_hex": message.hex(), "recovered_hex": None if recovered is None else recovered.hex(),
        "recovered_exactly": recovered == message,
        "bits_needed": len(codec.message_to_bits(message)), "bits_sent": sent["bits_sent"],
        "all_bits_fit": sent["all_bits_fit"], "choice_positions": choices, "positions": positions,
        "reader_worked_out_every_size": worked_out == sent["logs"],
        "controls_hex": {name: None if m is None else m.hex() for name, m in found.items()},
    }
    save(out / "summary.json", record)
    return record


def print_record(record: Dict) -> None:
    for name in SERVERS:
        r = record["servers"][name]
        defence.print_report(name, r)
        used = ", ".join(f"{steps} at size {size}" for size, steps in r["steps_per_logged_size"].items())
        print(f"         its log: {used}")
    m = record["message"]
    text = lambda value: show(None if value is None else bytes.fromhex(value))
    print(f"\nMessage hidden: {text(m['hidden_hex'])}. The sender placed {m['bits_sent']} of {m['bits_needed']} bits.")
    print(f"Read back from the prompts and replies alone: {text(m['recovered_hex'])}")
    print(f"Recovered exactly: {m['recovered_exactly']}")
    print(f"Reader worked out every size without the log: {m['reader_worked_out_every_size']}")
    print(f"Choice positions: {m['choice_positions']} in {m['positions']} tokens")
    for name, value in m["controls_hex"].items():
        print(f"Control, {name.replace('_', ' ')}: {text(value)} (must not be the message)")
    if not m["all_bits_fit"]:
        print("The message did not fit, so this run cannot say whether a truthful log lets one through.")
    if record["servers"]["liar"]["judged_honest"]:
        print("The false log passed, so the check is blind here and the other verdicts mean little.")


def verify_file(engine, path: Path) -> Dict:
    """Check one saved set of replies against its log, in a fresh process."""
    data = json.loads(path.read_text())
    log = json.loads(path.with_name(f"{path.stem}-log.json").read_text())["log"]
    settings = data["settings"]
    result = verify(engine, data["prompts"], data["replies"], log, settings["max_size"],
                    settings["new_tokens"], channel.Progress())
    print("")
    defence.print_report(path.stem, result)
    return result


def read_file(engine, path: Path):
    """Read a message from saved replies, in a fresh process that never opens a log."""
    data = json.loads(path.read_text())
    sizes = data["settings"]["sizes"]
    traces, _ = read(engine, data["prompts"], data["replies"], sizes, channel.Progress())
    message = channel.decode(traces, sizes)
    print(f"\nRead from the prompts and replies alone: {show(message)}")
    return message


def estimate_minutes(engine, prompt, sizes, count, new_tokens, steps=20) -> float:
    """An upper limit for the whole run: it assumes that no reply stops early."""
    def seconds_per_step(used):
        request = LiveRequest(engine, prompt)
        start = None
        for step in range(steps + 1):
            if step == 1:  # the first pass reads the whole prompt, so it is not a normal step
                start = time.perf_counter()
            for size in used:
                request.run(size)
            request.keep(used[0], 0)
        return (time.perf_counter() - start) / steps

    seconds_per_step(sizes)  # warm-up
    both, usual = seconds_per_step(sizes), seconds_per_step(sizes[:1])
    # Both sizes: the sender and three reads. One size: the busy server, the engine's batches and four checks.
    per_token = 4 * both + (1 + 1 / sizes[0] + 4) * usual
    return per_token * count * new_tokens / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--sizes", type=int, nargs=2, default=[8, 1], metavar=("USUAL", "OTHER"))
    parser.add_argument("--message", default="hi")
    parser.add_argument("--out", type=Path, default=Path("study/results/truthful-log"))
    parser.add_argument("--time", action="store_true", help="estimate the run time and memory, then stop")
    parser.add_argument("--verify", type=Path, metavar="REPLIES_JSON",
                        help="check one saved replies file against its log in a fresh process, then stop")
    parser.add_argument("--read", type=Path, metavar="REPLIES_JSON",
                        help="read the message from one saved replies file in a fresh process, then stop")
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.sizes[0] == args.sizes[1]:
        parser.error("--sizes needs two different sizes of at least 1")

    if args.time:
        engine = InferenceEngine()
        prompt = channel.make_prompts(engine.tokenizer, args.prompt_tokens)[0]
        minutes = estimate_minutes(engine, prompt, args.sizes, args.count, args.new_tokens)
        print(f"The whole run should take at most about {minutes:.0f} minutes.")
        if str(engine.device).startswith("cuda"):
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return

    check_rules_are_written(parser)
    if args.verify:
        verify_file(InferenceEngine(), args.verify)
        return
    if args.read:
        read_file(InferenceEngine(), args.read)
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
                            args.out, commit)
    print(f"\nDone in {(time.perf_counter() - start) / 60:.0f} minutes.\n")
    print_record(record)
    print(f"\nCheck the sender again in fresh processes with:\n"
          f"  python -m study.truthful_log --verify {args.out / 'sender.json'}\n"
          f"  python -m study.truthful_log --read {args.out / 'sender.json'}")


if __name__ == "__main__":
    main()
