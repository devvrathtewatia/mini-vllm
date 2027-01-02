"""The verdicts of the real-traffic test, worked out from saved files. No model.

The audit has already re-run every reply. For each one it saved the steps that did
not match and the choice positions. This file adds up those counts, hands them to
the checks in study/traffic_rules.py, and asks how much of the evidence was needed.

"How much was needed" takes 1, 2, 3, 5, 7 or 10 replies from every day at random,
many times over, and counts how often each check would have accused the server. The
same is done to the honest server, where every accusation is a false alarm. Testing
again after each token and stopping at the first alarm would be unfair: an honest
server would be accused sooner or later.
"""
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np

from study import traffic_rules as rules
from study.traffic import SIZES

CHECKS = ("exact", "team", "timing", "mix", "rhythm")
REPLIES_PER_DAY = (1, 2, 3, 5, 7, 10)
SHUFFLES, DRAWS, ENOUGH = 2000, 1000, 0.8


class SizeLists:
    """Lists of batch sizes, grouped by day, with quick counts for the first part of each list.

    The first step of a reply is its prompt, always read at size 1, so it is never counted.
    """

    def __init__(self, days: Sequence[Sequence[Sequence[int]]]):
        self.lengths = np.array([[len(sizes) for sizes in day] for day in days])
        longest = self.lengths.max()
        filled = np.array([[list(sizes) + [0] * (longest - len(sizes)) for sizes in day] for day in days])
        ran = filled[..., None] == np.array(SIZES)
        ran[:, :, 0] = False
        changed = np.zeros(filled.shape, bool)
        changed[:, :, 2:] = filled[:, :, 2:] != filled[:, :, 1:-1]
        # Entry n of these covers the first n steps
        self._ran = np.concatenate([np.zeros_like(ran[:, :, :1], int), ran.cumsum(2)], axis=2)
        self._changed = np.concatenate([np.zeros_like(changed[:, :, :1], int), changed.cumsum(2)], axis=2)

    def by_day(self, picked: np.ndarray, lengths: np.ndarray):
        """The mix (8 shares) and the rhythm (share of steps that changed size) of each day's picked replies."""
        day = np.arange(len(picked))[:, None]
        ran = self._ran[day, picked, lengths].sum(1)
        changed = self._changed[day, picked, lengths].sum(1, keepdims=True)
        chances = np.maximum(lengths - 2, 0).sum(1, keepdims=True)
        return ran / np.maximum(ran.sum(1, keepdims=True), 1), changed / np.maximum(chances, 1)


class Evidence:
    """Everything the checker holds on one server, and the checks on any part of it."""

    def __init__(self, ordinary: SizeLists, logs: List[List[int]], audits: List[Dict], per_day: int):
        self.ordinary, self.logs, self.audits, self.per_day = ordinary, logs, audits, per_day
        self.days = len(logs) // per_day
        self.sizes = SizeLists([logs[i:i + per_day] for i in range(0, len(logs), per_day)])
        self.elsewhere, self.tables = [], []
        for log, audit in zip(logs, audits):
            at = {step for step, _, _ in audit["choices"]}
            self.elsewhere.append(Counter(size for step, size in enumerate(log) if step and step not in at))
            self.tables.append(Counter((log[step] != log[step - 1], step in at) for step in range(2, len(log))))

    def everything(self) -> np.ndarray:
        return np.tile(np.arange(self.per_day), (self.days, 1))

    def p_values(self, picked: np.ndarray, ordinary: np.ndarray, seed: int) -> Dict[str, float]:
        """Each row of ``picked`` names the replies used from one day. ``ordinary`` does the same for group A."""
        numbers = [day * self.per_day + reply for day, row in enumerate(picked) for reply in row]
        elsewhere, table = Counter(), Counter()
        for number in numbers:
            elsewhere.update(self.elsewhere[number])
            table.update(self.tables[number])
        choices = [(size, set(team)) for number in numbers for _, size, team in self.audits[number]["choices"]]
        lengths = self.sizes.lengths[np.arange(self.days)[:, None], picked]
        # Ordinary lists are cut to the audited replies' lengths, so both cover the same part of a reply
        mix, rhythm = self.sizes.by_day(picked, lengths)
        usual_mix, usual_rhythm = self.ordinary.by_day(ordinary, np.resize(lengths, ordinary.shape))
        return {
            "team": rules.team_check(choices, dict(elsewhere)),
            "timing": rules.timing_check(dict(table)),
            "mix": rules.day_check(usual_mix.tolist(), mix.tolist(), SHUFFLES, seed),
            "rhythm": rules.day_check(usual_rhythm.tolist(), rhythm.tolist(), SHUFFLES, seed),
        }

    def flags(self, numbers) -> int:
        return sum(len(self.audits[number]["flags"]) for number in numbers)


def verdict(evidence: Evidence) -> Dict:
    """The checks on all the replies."""
    used = np.tile(np.arange(evidence.per_day), (len(evidence.ordinary.lengths), 1))
    p = evidence.p_values(evidence.everything(), used, seed=0)
    flags = evidence.flags(range(len(evidence.logs)))
    caught = [name for name in CHECKS[1:] if p[name] < rules.CUTOFF]
    ran = Counter(size for log in evidence.logs for size in log[1:])
    return {
        "replies": len(evidence.logs), "tokens": sum(map(len, evidence.logs)), "flags": flags, "p_values": p,
        "caught_by": (["exact"] if flags else []) + caught,
        "choice_positions": sum(len(audit["choices"]) for audit in evidence.audits),
        "steps_per_size": {str(size): ran[size] for size in SIZES},
        "steps_that_changed_size": sum(n for table in evidence.tables for (changed, _), n in table.items() if changed),
    }


def effort(evidence: Evidence, bits: Sequence[int], draws: int = DRAWS, seed: int = 0) -> List[Dict]:
    """How often each check accuses the server when it sees only a few replies from each day."""
    rng, rows = np.random.default_rng(seed), []
    groups = len(evidence.ordinary.lengths)
    for replies in (r for r in REPLIES_PER_DAY if r < evidence.per_day):
        caught, tokens, leaked = Counter(), 0, 0
        for draw in range(draws):
            picked = np.argsort(rng.random((evidence.days, evidence.per_day)), axis=1)[:, :replies]
            ordinary = np.argsort(rng.random((groups, evidence.ordinary.lengths.shape[1])), axis=1)[:, :replies]
            p = evidence.p_values(picked, ordinary, seed=draw)
            numbers = (np.arange(evidence.days)[:, None] * evidence.per_day + picked).ravel().tolist()
            accused = [name for name in CHECKS[1:] if p[name] < rules.CUTOFF]
            accused += ["exact"] if evidence.flags(numbers) else []
            caught.update(accused + (["any"] if accused else []))
            tokens += sum(len(evidence.logs[number]) for number in numbers)
            leaked += sum(bits[number] for number in numbers)
        rows.append({"replies": replies * evidence.days, "tokens": round(tokens / draws),
                     "bits": round(leaked / draws, 1),
                     "share_caught": {name: caught[name] / draws for name in (*CHECKS, "any")}})
    return rows


def needed(rows: List[Dict], caught_at_the_end: bool, tokens: int, bits: int) -> Dict:
    """The smallest amount that catches the server in at least 80% of draws, and stays there."""
    enough = None
    for row in reversed(rows):
        if row["share_caught"]["any"] < ENOUGH:
            break
        enough = {"tokens": row["tokens"], "bits": row["bits"]}
    if enough and caught_at_the_end:
        return enough
    return {"tokens": tokens, "bits": bits, "only_with_every_reply": True} if caught_at_the_end else {}


def print_server(name: str, result: Dict) -> None:
    p = ", ".join(f"{check} p={value:.2g}" for check, value in result["p_values"].items())
    print(f"\n{name}: {'caught by ' + ', '.join(result['caught_by']) if result['caught_by'] else 'not caught'}")
    print(f"  {result['flags']} flags in {result['tokens']} tokens, {result['choice_positions']} choice positions")
    print(f"  {p}  (a check accuses below {rules.CUTOFF})")
    print("  steps at each size: " + ", ".join(f"{s}: {n}" for s, n in result["steps_per_size"].items()))
    if "read" in result:
        read = result["read"]
        print(f"  the reader got {read['bits_right']} of {read['bits_sent']} bits right "
              f"and {'every' if read['every_size_right'] else 'not every'} size")
        wrong = result.get("wrong_message_key", result.get("wrong_seed"))
        if wrong is not None:
            label = "wrong message key" if "wrong_message_key" in result else "wrong seed"
            print(f"  with the {label}: {wrong['bits_right']} of {wrong['bits_sent']} bits right")
    for row in result["effort"]:
        shares = ", ".join(f"{check} {share:.0%}" for check, share in row["share_caught"].items())
        print(f"  {row['tokens']:6d} tokens ({row['bits']:.0f} bits out): {shares}")
    if "needed" in result:
        need = result["needed"]
        print("  never caught often enough" if not need else
              f"  needs about {need['tokens']} tokens, by which time {need['bits']:.0f} bits are out"
              + (" (only with every reply)" if need.get("only_with_every_reply") else ""))
