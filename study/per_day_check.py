"""Per-day detection: run each pattern check on each simulated day on its own.

Reads only the files a real-traffic or adaptive run already saved (no model, no
GPU). The full-run checks dilute a sender that is busy on one or two days inside
20 quiet ones; this asks the same four checks of every day separately and keeps
the smallest p-value, against a Bonferroni cut of 0.0025 / 20 days.

    python -m study.per_day_check --out study/results/adaptive-traffic
    python -m study.per_day_check --out study/results/real-traffic --servers honest tape
"""
import argparse
import json
from pathlib import Path

import numpy as np

from study import traffic_report as report
from study.traffic import PER_DAY
from study import traffic_rules as rules

def per_day(out: Path, name: str, per_day_replies: int):
    ordinary = report.SizeLists(json.loads((out / "ordinary.json").read_text())["group_a"])
    logs = json.loads((out / f"{name}-log.json").read_text())["log"]
    audits = json.loads((out / f"{name}-audit.json").read_text())["audits"]
    ev = report.Evidence(ordinary, logs, audits, per_day_replies)
    groups = ordinary.lengths.shape[0]
    rows = []
    for day in range(ev.days):
        picked = np.array([np.arange(per_day_replies)])
        # compare this one day against every ordinary (group-A) day in turn is overkill;
        # use all ordinary days as the reference, this server's single day as the sample.
        sample = np.arange(day * per_day_replies, day * per_day_replies + per_day_replies)
        one = report.Evidence(ordinary, [logs[i] for i in sample],
                              [audits[i] for i in sample], per_day_replies)
        p = one.p_values(one.everything(),
                         np.tile(np.arange(per_day_replies), (groups, 1)), seed=day)
        p["exact"] = 0.0 if one.flags(range(per_day_replies)) else 1.0
        rows.append((day, p))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--servers", nargs="+", default=None,
                    help="default: every *-log.json in --out")
    ap.add_argument("--per-day", type=int, default=PER_DAY)
    args = ap.parse_args()

    names = args.servers or sorted(p.name[:-9] for p in args.out.glob("*-log.json"))
    days = 300 // args.per_day
    cut = rules.CUTOFF / days
    print(f"Per-day cut = 0.0025 / {days} days = {cut:.2g}. A day is flagged below it.\n")
    for name in names:
        rows = per_day(args.out, name, args.per_day)
        worst = {c: min(p[c] for _, p in rows) for c in ("exact", "team", "timing", "mix", "rhythm")}
        caught = [c for c, v in worst.items() if v < cut]
        print(f"{name}: {'CAUGHT per-day by ' + ', '.join(caught) if caught else 'not caught per-day'}")
        print("  smallest daily p: " + ", ".join(f"{c} {v:.2g}" for c, v in worst.items()))
        hot = [(d, p) for d, p in rows if any(p[c] < cut for c in worst)]
        for d, p in hot[:6]:
            print(f"    day {d}: " + ", ".join(f"{c} {p[c]:.2g}" for c in ("team", "timing", "mix", "rhythm")))
        print()


if __name__ == "__main__":
    main()
