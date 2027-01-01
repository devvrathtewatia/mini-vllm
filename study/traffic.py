"""Real request times turned into batch sizes. No model, no message.

The server in this repo runs each batch to the end, so the size never changes
within a reply. Modern servers let requests join and leave between steps. This
file simulates that for one small server and records the size of every step that
a few chosen requests take part in.

The rules, fixed before any run:

  - Requests come from BurstGPT (Wang et al., KDD 2025, CC-BY-4.0). Its times are
    whole seconds, so each request lands at a random point in its second.
  - The trace is not sped up or slowed down.
  - Between steps, waiting requests join in order, up to 8 at once. Each new
    prompt is read alone, at size 1, while the others wait. Reading a prompt also
    gives the first token of the reply.
  - Then everyone takes one step together, and its size is the number of requests.
  - A step takes 11.2 ms at every size (the fixed-shape-cost run on this laptop).

15 requests from each day are "ours": they keep their arrival time but have our
prompt length and the longest reply we allow. Our real replies can end sooner,
and then only the first part of the list is used.

The days are dealt into three groups with a fixed seed. The checker learns what is
ordinary from group A, the honest server runs on B, and the senders copy C.
"""
import csv
import hashlib
import math
import random
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, NamedTuple, Sequence

CAP = 8
SIZES = list(range(1, CAP + 1))
STEP_SECONDS = 0.0112
PROMPT_SECONDS, PROMPT_TOKEN_SECONDS = 0.0045, 0.000094  # reading one prompt alone, from the same run
TRACE_SHA256 = "4bb3783693d0a435686fbfc885615d2349bd067239079fa4b749f2e679e12122"
DAY = 86400
GROUPS = {"A": 21, "B": 20, "C": 20}
PER_DAY = 15


class Request(NamedTuple):
    arrives: float
    prompt_tokens: int
    reply_tokens: int
    ours: int = -1  # its number if it is one of ours


def load_trace(path: Path) -> Dict[int, List[Request]]:
    """The successful requests of each day, with their times inside the day in whole seconds."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != TRACE_SHA256:
        raise SystemExit(f"{path} is not the BurstGPT_1.csv from release v2.0 that this test was designed on")
    days: Dict[int, List[Request]] = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            if int(row["Response tokens"]) > 0:
                day, second = divmod(int(row["Timestamp"]), DAY)
                days.setdefault(day, []).append(
                    Request(second, int(row["Request tokens"]), int(row["Response tokens"])))
    return days


def simulate(requests: Sequence[Request], cap: int = CAP) -> Dict[int, List[int]]:
    """Run the requests, sorted by arrival. Returns the size of every step of each of ours.

    Nothing changes between two events, so equal steps are taken in one jump.
    """
    waiting, running = deque(requests), []  # running holds [steps left, number if ours]
    now, sizes = 0.0, {}
    while waiting or running:
        if not running:
            now = max(now, waiting[0].arrives)
        while waiting and len(running) < cap and waiting[0].arrives <= now:
            request = waiting.popleft()
            now += PROMPT_SECONDS + PROMPT_TOKEN_SECONDS * request.prompt_tokens
            if request.ours >= 0:
                sizes[request.ours] = [1]
            if request.reply_tokens > 1:
                running.append([request.reply_tokens - 1, request.ours])
        if not running:
            continue
        steps = min(left for left, _ in running)
        if waiting and len(running) < cap:  # stop at the first step that ends after the next arrival
            steps = min(steps, max(1, math.ceil((waiting[0].arrives - now) / STEP_SECONDS)))
        now += steps * STEP_SECONDS
        for entry in running:
            entry[0] -= steps
            if entry[1] >= 0:
                sizes[entry[1]] += [len(running)] * steps
        running = [entry for entry in running if entry[0]]
    return sizes


def day_sizes(requests: Sequence[Request], count: int, prompt_tokens: int, new_tokens: int,
              rng: random.Random) -> List[List[int]]:
    """The size lists of ``count`` randomly chosen requests from one day."""
    ours = {index: number for number, index in enumerate(rng.sample(range(len(requests)), count))}
    placed = []
    for index, request in enumerate(requests):
        arrives = request.arrives + rng.random()
        if index in ours:
            request = Request(arrives, prompt_tokens, new_tokens, ours[index])
        placed.append(request._replace(arrives=arrives))
    sizes = simulate(sorted(placed))
    return [sizes[number] for number in range(count)]


def deal_days(days: Sequence[int], seed: int) -> Dict[str, List[int]]:
    """Split the days at random, so that no group is special."""
    if len(days) != sum(GROUPS.values()):
        raise ValueError(f"expected {sum(GROUPS.values())} days, got {len(days)}")
    order, groups = sorted(days), {}
    random.Random(f"days/{seed}").shuffle(order)
    for name, size in GROUPS.items():
        groups[name], order = order[:size], order[size:]
    return groups


def group_sizes(trace: Dict[int, List[Request]], seed: int, prompt_tokens: int, new_tokens: int,
                per_day: int = PER_DAY) -> Dict[str, List[List[List[int]]]]:
    """For each group, for each of its days, the size lists of our requests."""
    return {name: [day_sizes(trace[day], per_day, prompt_tokens, new_tokens, random.Random(f"traffic/{seed}/{day}"))
                   for day in days]
            for name, days in deal_days(list(trace), seed).items()}


# --- Where each server's usual sizes come from. The first step is always a prompt read alone. ---

def coin_sizes(count: int, steps: int, seed: int) -> List[List[int]]:
    """The blending sender of the last experiment: a fair coin between 1 and 8 at every step."""
    return [[1] + random.Random(f"coin/{seed}/{i}").choices((1, CAP), k=steps - 1) for i in range(count)]


def mix_sizes(copied: List[List[List[int]]], count: int, steps: int, seed: int) -> List[List[int]]:
    """A fresh draw at every step, with each size as common as in the copied days."""
    common = [0.0] * CAP
    for day in copied:
        used = Counter(size for sizes in day for size in sizes[1:])
        for size in SIZES:
            common[size - 1] += used[size] / sum(used.values())
    return [[1] + random.Random(f"mix/{seed}/{i}").choices(SIZES, common, k=steps - 1) for i in range(count)]


def tape_sizes(copied: List[List[List[int]]], seed: int) -> List[List[int]]:
    """Whole size lists from the copied days. Each day stays one day, in a secret order."""
    rng, lists = random.Random(f"tape/{seed}"), []
    for day in rng.sample(copied, len(copied)):
        lists += rng.sample(day, len(day))
    return lists
