"""Does one promised batch size catch the blending sender too?

The paper argues that if a server may only run size 8, no way of choosing sizes
can hide a message. It tested that on the cheater, not on the blending sender.
This re-runs the blending sender's saved replies at size 8 from the first token
and flags every token that size 8 would not have picked.

The honest server's saved replies are checked first. They got 0 flags before, so
anything else means the setup has changed and the other number can't be trusted.

Nothing is generated: both sets of replies are already in study/results.

Usage:
  python -m study.fixed_size_check
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict

from benchmark.common import environment, save
from server.model import InferenceEngine
from study import covert_channel as channel
from study import defence

PREDICTIONS = "PREDICTIONS-fixed-blend.md"
HONEST = Path("study/results/defence/honest.json")
BLEND = Path("study/results/pattern/blend.json")


def check(engine, path: Path, size: int) -> Dict:
    """Flag every token in a saved replies file that ``size`` would not have picked."""
    data = json.loads(path.read_text())
    flags = defence.verify(engine, data["prompts"], data["replies"], size, data["settings"]["new_tokens"],
                           channel.Progress())
    result = {"file": str(path), **defence.report(data["replies"], flags)}
    log_path = path.with_name(f"{path.stem}-log.json")
    if log_path.exists():  # which size really ran at the flagged steps; used after the check, not in it
        log = json.loads(log_path.read_text())["log"]
        ran = Counter(log[i][step] for i, steps in enumerate(flags) for step in steps if step < len(log[i]))
        result["flags_by_size_that_ran"] = {str(size): count for size, count in sorted(ran.items())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=8, help="the promised size")
    parser.add_argument("--honest", type=Path, default=HONEST)
    parser.add_argument("--replies", type=Path, default=BLEND)
    parser.add_argument("--out", type=Path, default=Path("study/results/fixed-blend"))
    args = parser.parse_args()
    commit = channel.predictions_commit(PREDICTIONS)
    if commit is None:
        parser.error(f"write your prediction in {PREDICTIONS}, commit and push it, then run this again")
    if (args.out / "summary.json").exists():
        parser.error(f"{args.out} already holds results; choose another --out")

    engine = InferenceEngine()
    record = {"environment": environment(), "predictions_commit": commit, "promised_size": args.size, "servers": {}}
    for name, path in (("honest", args.honest), ("blend", args.replies)):
        print(f"Checking the {name} server's replies at size {args.size}...", flush=True)
        record["servers"][name] = check(engine, path, args.size)
    save(args.out / "summary.json", record)
    print("")
    for name, result in record["servers"].items():
        print(f"{name:<8} {result['flags']} flags in {result['tokens']} tokens, "
              f"{result['replies_flagged']} of {result['replies']} replies flagged")
    if record["servers"]["honest"]["flags"]:
        print("The honest server was flagged this time. Something in the setup changed, so don't use this result.")


if __name__ == "__main__":
    main()
