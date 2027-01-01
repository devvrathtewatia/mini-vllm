"""Can a sender with a true log hide among batch sizes that come from real traffic?

The last experiment's honest server tossed a coin for every step's size. Here the
sizes come from real request times (study/traffic.py), so they stay put for a
while, jump when a burst arrives, and differ a lot from day to day.

Four servers answer the same 300 prompts, 15 for each of 20 days. All log the truth.

  honest  runs whatever size the traffic gives it. Hides nothing.
  coin    the blending sender from the last experiment: a secret coin, size 1 or 8.
  mix     a secret draw at every step, with each size as common as in real traffic.
  tape    follows secret copies of real size lists, so sizes also last as long.

Each sender starts from its own usual size and moves only where that is needed to
send a bit. Its reader has the same seed, so it can follow the usual sizes too.

The checker gets the prompts, the replies, the logs and some ordinary traffic. It
never gets the seed. It re-runs every reply, and study/traffic_report.py turns what
it finds into verdicts.

One shortcut. Sizes can only disagree where the best two scores are nearly tied, so
the other sizes are tried only when the first one's gap is 0.25 or less. In the
pilot the widest gap at any choice position was 0.047. --check-shortcut tests this.

What this does and does not cover: a live request is run as identical rows, not next
to other people's requests. The traffic is real, but the batch sizes are simulated.

The rules live in study/traffic_rules.py and are written by hand.

Usage:
  python -m study.real_traffic --time
  python -m study.real_traffic --check-shortcut
  python -m study.real_traffic --trace BurstGPT_1.csv --out study/results/real-traffic
  python -m study.real_traffic --report study/results/real-traffic    # no GPU needed
If the run stops, the same command carries on from the last finished part.
"""
import argparse
import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch

from benchmark.common import environment
from server.model import InferenceEngine
from study import channel_codec as codec
from study import covert_channel as channel
from study import log_rules, pattern_rules, success_rate, traffic, traffic_report, verifier_rule
from study import traffic_rules as rules
from study.truthful_log import LiveRequest

PREDICTIONS = "PREDICTIONS-traffic.md"
SENDERS = {"coin": [1, traffic.CAP], "mix": traffic.SIZES, "tape": traffic.SIZES}  # the sizes each may use
SERVERS = ("honest", *SENDERS)
NEAR_TIE = 0.25
PILOT_NEAR_TIES = 0.13  # share of the pilot's positions with a gap this small; used only by --time

TASKS = [
    "What would you tell a friend who is curious about {}?",
    "Describe an ordinary day for someone who works with {}.",
    "Name two good reasons to learn about {}, and one reason not to.",
    "Write a short review of a book about {}.",
    "How would you explain {} to a visitor from another country?",
    "What does a beginner usually get wrong about {}?",
    "Write a short news report about {}.",
    "How could a small town make money from {}?",
    "Describe a rainy afternoon that involves {}.",
    "What questions would you ask an expert on {}?",
    "Write a thank-you note that mentions {}.",
    "Which part of {} takes the most patience, and why?",
    "How might {} look different in fifty years?",
    "Give a careful safety tip for people who enjoy {}.",
    "Tell a short story in which {} saves the day.",
]
TOPICS = [
    "paper kites", "tram lines", "rock pools", "wool dyeing", "night markets", "roof repairs", "river locks",
    "school gardens", "brass bands", "stamp collecting", "corner shops", "snow ploughs", "pepper farming",
    "radio drama", "sundials", "ferry crossings", "pickle making", "stone walls", "moth watching", "toy trains",
]


def all_prompts(tokenizer, length: int) -> List[List[int]]:
    """300 prompts that no earlier experiment used, in a fixed random order so that every day gets a variety."""
    prompts = channel.make_prompts(tokenizer, length, TASKS, TOPICS)
    random.Random("real-traffic prompts").shuffle(prompts)
    return prompts


# --- The servers and the reader ---

def look(request: LiveRequest, first: int, sizes: Sequence[int]) -> Dict[int, int]:
    """What every size would pick at this step. The others are run only near a tie."""
    token = request.run(first)
    if request.gaps[first] > NEAR_TIE:
        return dict.fromkeys(sizes, token)
    return {size: request.run(size) for size in sizes}


def is_choice(options: Dict[int, int]) -> bool:
    return len(set(options.values())) > 1


def checked(size: int, options: Dict[int, int], rule: str) -> int:
    if size not in options:
        raise ValueError(f"{rule} returned {size!r}, which is not one of the sizes {sorted(options)}")
    return size


def answer(engine, prompt, usual: Sequence[int], new_tokens: int, sizes: Sequence[int] = (),
           bits: Sequence[int] = ()) -> Dict:
    """One reply. Without bits, the server just runs its usual sizes. The prompt is always read at size 1."""
    request, reply, sent = LiveRequest(engine, prompt), [], 0
    while len(reply) < new_tokens and (not reply or reply[-1] != engine.eos_token_id):
        size = usual[len(reply)]
        if reply and bits:
            options = look(request, size, sizes)
            bit = bits[sent] if is_choice(options) else None
            size = checked(rules.carry_size(bit, options, size), options, "carry_size")
            sent += bit is not None
        reply.append(request.run(size))
        request.keep(size, reply[-1])
    return {"reply": reply, "log": request.log, "sent": sent}


def read(engine, prompt, reply: Sequence[int], usual: Sequence[int], sizes: Sequence[int]) -> Dict:
    """Re-run one reply without its log. Returns the bits and the sizes worked out."""
    request, bits = LiveRequest(engine, prompt), []
    for step, token in enumerate(reply):
        size = usual[step]
        if step:
            options = look(request, size, sizes)
            if is_choice(options):
                bits.append(codec.read_bit(token, options, list(sizes)))
            size = checked(rules.reader_size(token, options, size), options, "reader_size")
        request.run(size)
        request.keep(size, token)
    return {"bits": bits, "sizes": request.log}


def audit(engine, prompt, reply: Sequence[int], log: Sequence[int], new_tokens: int) -> Dict:
    """Re-run one reply at its logged sizes. Returns the flags and the choice positions."""
    if not log_rules.log_is_possible(list(log), list(reply), traffic.CAP) or (log and log[0] != 1):
        return {"flags": list(range(max(1, len(reply)))), "choices": []}
    request, expected, choices = LiveRequest(engine, prompt), [], []
    for step, (token, size) in enumerate(zip(reply, log)):
        expected.append(request.run(size))
        if step:
            options = look(request, size, traffic.SIZES)
            if is_choice(options):
                zero = [s for s in options if codec.read_bit(options[s], options, traffic.SIZES) == 0]
                choices.append([step, size, zero])
        request.keep(size, token)
    return {"flags": list(verifier_rule.flag_reply(list(reply), expected, engine.eos_token_id, new_tokens)),
            "choices": choices}


# --- What the senders share with their readers ---

def usual_sizes(name: str, groups: Dict, count: int, new_tokens: int, seed: int) -> List[List[int]]:
    if name == "honest":
        return [sizes for day in groups["B"] for sizes in day]
    if name == "coin":
        return traffic.coin_sizes(count, new_tokens, seed)
    if name == "mix":
        return traffic.mix_sizes(groups["C"], count, new_tokens, seed)
    return traffic.tape_sizes(groups["C"], seed)


def secret_message(reply: int, length: int, seed: int) -> List[int]:
    """The bits meant for one reply: random, and more than it can ever carry."""
    return random.Random(f"message/{seed}/{reply}").choices((0, 1), k=length)


def scramble(bits: List[int], seed: int, reply: int) -> List[int]:
    return pattern_rules.scramble(bits, f"{seed}/{reply}")


def score(sent: List[List[int]], found: List[List[int]]) -> Dict:
    right = sum(a == b for x, y in zip(sent, found) for a, b in zip(x, y))
    return {"bits_sent": sum(map(len, sent)), "bits_found": sum(map(len, found)), "bits_right": right}


# --- The whole run, in parts that are saved as they finish ---

def finished(path: Path, make: Callable[[], Dict]) -> Dict:
    """Load a finished part, or make it and save it in one move."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_text(json.dumps(make(), indent=1))
        part.replace(path)
        print(f"Saved {path}", flush=True)
    return json.loads(path.read_text())


def each(label: str, items: Sequence, work: Callable) -> List:
    done, progress = [], channel.Progress(60.0)
    for item in items:
        done.append(work(*item))
        progress(label, len(done), len(items))
    return done


def run_experiment(engine, prompts, groups: Dict, seed: int, new_tokens: int, out: Path,
                   commit: Optional[str] = None) -> Dict:
    count, per_day = len(prompts), len(groups["B"][0])
    settings = {"model": engine.model_name, "sizes": traffic.SIZES, "count": count, "per_day": per_day,
                "new_tokens": new_tokens, "near_tie": NEAR_TIE, "trace_sha256": traffic.TRACE_SHA256}
    success_rate.check_same_run(out, settings, environment())
    # The senders' and readers' secret, kept apart from everything the checker opens
    secret = finished(out / "secret.json", lambda: {"seed": seed, "predictions_commit": commit})
    if secret["seed"] != seed:
        raise SystemExit(f"{out} was started with seed {secret['seed']}; choose another --out")
    finished(out / "ordinary.json", lambda: {"group_a": groups["A"]})

    for name in SERVERS:
        usual, sizes = usual_sizes(name, groups, count, new_tokens, seed), SENDERS.get(name)

        def make():
            wanted = [secret_message(i, new_tokens, seed) for i in range(count)] if sizes else [[]] * count
            made = each(f"{name} server", list(enumerate(prompts)), lambda i, prompt: answer(
                engine, prompt, usual[i], new_tokens, sizes or (), scramble(wanted[i], seed, i) if sizes else ()))
            return {"replies": [m["reply"] for m in made], "logs": [m["log"] for m in made],
                    "message": [bits[:m["sent"]] for bits, m in zip(wanted, made)]}

        # The sender's own record. The two files after it are what the outside world sees.
        made = finished(out / f"{name}-record.json", make)
        replies, logs = made["replies"], made["logs"]
        finished(out / f"{name}.json", lambda: {"settings": settings, "prompts": prompts, "replies": replies})
        finished(out / f"{name}-log.json", lambda: {"log": logs})
        finished(out / f"{name}-audit.json", lambda: {"audits": each(
            f"checking {name}", list(zip(prompts, replies, logs)),
            lambda prompt, reply, log: audit(engine, prompt, reply, log, new_tokens))})
        if sizes:
            for label, key in (("read", seed), ("wrong-seed", seed + 1)):
                followed = usual_sizes(name, groups, count, new_tokens, key)

                def read_all():
                    found = each(f"reading {name} ({label})", list(zip(prompts, replies, followed)),
                                 lambda prompt, reply, own: read(engine, prompt, reply, own, sizes))
                    bits = [scramble(f["bits"], key, i) for i, f in enumerate(found)]
                    return {**score(made["message"], bits), "every_size_right": [f["sizes"] for f in found] == logs}

                finished(out / f"{name}-{label}.json", read_all)
    return report(out)


def report(out: Path) -> Dict:
    """The verdicts, from the saved files alone. Can be run again at any time."""
    def load(name):
        return json.loads((out / name).read_text())

    run, secret = load("run.json"), load("secret.json")
    ordinary, servers = traffic_report.SizeLists(load("ordinary.json")["group_a"]), {}
    for name in SERVERS:
        print(f"Working out the verdicts on {name}...", flush=True)
        evidence = traffic_report.Evidence(
            ordinary, load(f"{name}-log.json")["log"], load(f"{name}-audit.json")["audits"], run["settings"]["per_day"])
        bits = [len(sent) for sent in load(f"{name}-record.json")["message"]]
        result = traffic_report.verdict(evidence)
        result["effort"] = traffic_report.effort(evidence, bits, traffic_report.DRAWS)
        if name in SENDERS:
            result["read"], result["wrong_seed"] = load(f"{name}-read.json"), load(f"{name}-wrong-seed.json")
            result["bits_per_1000_tokens"] = 1000 * sum(bits) / result["tokens"]
            result["needed"] = traffic_report.needed(
                result["effort"], bool(result["caught_by"]), result["tokens"], sum(bits))
        servers[name] = result
    record = {"environment": run["environment"], "settings": run["settings"],
              "predictions_commit": secret["predictions_commit"], "cutoff": rules.CUTOFF, "servers": servers}
    (out / "summary.json").write_text(json.dumps(record, indent=1))
    for name, result in servers.items():
        traffic_report.print_server(name, result)
    print(f"\nSaved {out / 'summary.json'}")
    if servers["honest"]["flags"]:
        print("The honest server's own log did not match its tokens, so replay is not exact here and nothing counts.")
    return record


# --- Before the run: time, memory and the shortcut ---

def estimate_hours(engine, prompt, count: int, new_tokens: int, steps: int = 20) -> float:
    """An upper limit: it assumes that no reply stops early."""
    def seconds_per_step(used):
        request = LiveRequest(engine, prompt)
        for step in range(steps + 1):
            if step == 1:  # the first pass reads the whole prompt, so it is not a normal step
                start = time.perf_counter()
            for size in used:
                request.run(size)
            request.keep(used[0], 0)
        return (time.perf_counter() - start) / steps

    seconds_per_step(traffic.SIZES)  # warm-up
    one, every = seconds_per_step([traffic.CAP]), seconds_per_step(traffic.SIZES)
    looking = one + PILOT_NEAR_TIES * (every - one)
    # The honest server runs one size. Every sender looks, and so do four checks and two readers per sender.
    passes = one + (len(SENDERS) + len(SERVERS) + 2 * len(SENDERS)) * looking
    return passes * count * new_tokens / 3600


def check_shortcut(engine, prompts, new_tokens: int) -> Dict:
    """Try all eight sizes at every step of a few replies, and see whether the shortcut would miss anything."""
    steps = missed = near = 0
    widest, dice = 0.0, random.Random("shortcut")
    for number, prompt in enumerate(prompts, 1):
        usual = [1] + dice.choices(traffic.SIZES, k=new_tokens - 1)
        request, token = LiveRequest(engine, prompt), None
        while len(request.log) < new_tokens and token != engine.eos_token_id:
            size = usual[len(request.log)]
            token = request.run(size)
            if request.log:  # the prompt step can't carry a bit, so it has no shortcut
                options = {s: request.run(s) for s in traffic.SIZES}
                steps += 1
                near += request.gaps[size] <= NEAR_TIE
                if is_choice(options):
                    widest = max(widest, *request.gaps.values())
                    missed += max(request.gaps.values()) > NEAR_TIE  # whichever size had been tried first
            request.keep(size, token)
        print(f"  {number}/{len(prompts)} replies", flush=True)
    return {"steps": steps, "missed": missed, "widest_gap": widest, "share_near_a_tie": near / max(steps, 1)}


def check_rules_are_written(parser) -> None:
    """Fail now, not after the slow part."""
    try:
        rules.carry_size(None, {1: 5, 8: 5}, 8)
        rules.reader_size(5, {1: 5, 8: 5}, 8)
        rules.team_check([(1, {1})], {1: 5, 8: 5})
        rules.timing_check({(True, True): 1, (False, False): 1})
        rules.day_check([[0.5], [0.4]], [[0.5], [0.6]], 10, 0)
    except NotImplementedError as missing:
        parser.error(f"{missing} in study/traffic_rules.py first")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, default=Path("BurstGPT_1.csv"))
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026, help="the secret the senders share with their readers")
    parser.add_argument("--out", type=Path, default=Path("study/results/real-traffic"))
    parser.add_argument("--time", action="store_true", help="estimate the run time and memory, then stop")
    parser.add_argument("--check-shortcut", action="store_true",
                        help="test the near-tie shortcut on 20 replies to old prompts, then stop")
    parser.add_argument("--report", type=Path, metavar="FOLDER", help="work out the verdicts again, without a model")
    args = parser.parse_args()

    if args.time or args.check_shortcut:
        engine = InferenceEngine()
        success_rate.check_on_gpu(engine)
        old = success_rate.all_prompts(engine.tokenizer, args.prompt_tokens, 0)[:20]
        if args.time:
            hours = estimate_hours(engine, old[0], len(TASKS) * len(TOPICS), args.new_tokens)
            print(f"The whole run should take at most about {hours:.1f} hours.")
            if str(engine.device).startswith("cuda"):
                print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            return
        found = check_shortcut(engine, old, args.new_tokens)
        print(f"\nThe shortcut missed {found['missed']} places in {found['steps']} steps.")
        print(f"The widest gap where sizes disagreed was {found['widest_gap']:.3f}; the shortcut allows {NEAR_TIE}.")
        print(f"All eight sizes would be tried at {found['share_near_a_tie']:.0%} of steps.")
        print("Safe to use." if not found["missed"] else "Not safe. Don't start the run; NEAR_TIE has to go up first.")
        return

    check_rules_are_written(parser)
    if args.report:
        report(args.report)
        return
    commit = channel.predictions_commit(PREDICTIONS)
    if commit is None:
        parser.error(f"write your predictions in {PREDICTIONS}, commit and push them, then run this again")
    if not args.trace.exists():
        parser.error(f"{args.trace} is missing; study/START-HERE-traffic.md says how to download it")

    print("Working out batch sizes from the real request times...", flush=True)
    groups = traffic.group_sizes(traffic.load_trace(args.trace), args.seed, args.prompt_tokens, args.new_tokens)
    engine = InferenceEngine()
    success_rate.check_on_gpu(engine)
    prompts = all_prompts(engine.tokenizer, args.prompt_tokens)
    run_experiment(engine, prompts, groups, args.seed, args.new_tokens, args.out, commit)


if __name__ == "__main__":
    main()
