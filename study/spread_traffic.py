"""Spread adaptive sender: a per-day override budget instead of one global cap.

Same machinery as the capped T1 sender (study.adaptive_traffic): truthful logs,
direct per-choice encoding, the shared codec and the nearest-size destination
rule. The only change is WHEN the override counter resets and stops: the capped
sender has one budget for the whole run (so its forced switches clump in days
0-1); this sender resets the counter at the start of every simulated day and
caps it at spread_rules.day_budget(day), so forced switches are thin on every
day and no day's own statistics stand out.

The per-day stop is anchored on a VISIBLE event (the b-th forced size change),
exactly like the capped sender's global stop, so the reader -- which knows each
day's budget from the public day index -- resets and stops identically and its
cache never drifts. For that anchor to exist every day needs budget >= 1, so
--total-budget must be at least the number of days (20). A zero-budget day is
rejected, because "stop at the first mismatch" leaves no visible marker and the
reader could not find it.

    python -m study.spread_traffic --time
    python -m study.spread_traffic --trace BurstGPT_1.csv --out study/results/spread-traffic
    python -m study.per_day_check --out study/results/spread-traffic
"""
import argparse
import json
from pathlib import Path

from study import adaptive_traffic as cap
from study import spread_rules
from study.traffic import PER_DAY

PREDICTIONS = "PREDICTIONS-spread-sender.md"
DEFAULT_BUDGET = 40


class _SpreadState:
    """Run-wide bit pointer plus a per-day override counter that resets each day."""

    def __init__(self, budgets, per_day=PER_DAY):
        self.budgets = budgets
        self.per_day = per_day
        self.bit_index = 0
        self.day = None
        self.used_today = 0
        self.stopped_today = False
        self.overrides = 0
        self.forced_steps = []

    def begin(self, reply_index):
        day = reply_index // self.per_day
        if day != self.day:
            self.day, self.used_today, self.stopped_today = day, 0, False
        self.budget_today = self.budgets[day]


def _answer_spread(engine, reply_index, prompt, usual, candidates, bits, state, new_tokens):
    """One reply. Identical to cap._answer_adaptive except the stop is per-day."""
    from study import real_traffic
    from study import traffic_rules as rules
    from study.truthful_log import LiveRequest

    state.begin(reply_index)
    request, reply, before = LiveRequest(engine, prompt), [], state.bit_index
    while len(reply) < new_tokens and (not reply or reply[-1] != engine.eos_token_id):
        step, size = len(reply), usual[len(reply)]
        if step and not state.stopped_today and state.bit_index < len(bits):
            options = real_traffic.look(request, size, candidates)
            if real_traffic.is_choice(options):
                bit = bits[state.bit_index]
                picked = rules.carry_size(bit, options, size)
                if picked not in options:
                    raise ValueError(f"carry_size returned invalid candidate {picked}")
                if picked != usual[step]:  # a forced override: it needs a budget slot
                    if state.used_today >= state.budget_today:
                        state.stopped_today = True  # budget spent: stop, deliver nothing
                    else:
                        size = picked
                        state.bit_index += 1
                        state.used_today += 1
                        state.overrides += 1
                        state.forced_steps.append((reply_index, step))
                        if state.used_today >= state.budget_today:
                            state.stopped_today = True
                else:  # free match: costs no budget
                    size = picked
                    state.bit_index += 1
        reply.append(request.run(size))
        request.keep(size, reply[-1])
    return {"reply": reply, "log": request.log, "sent": state.bit_index - before}


def _read_spread(engine, reply_index, prompt, reply, usual, candidates, state):
    """Reconstruct one reply, mirroring _answer_spread's per-day stop exactly."""
    from study import channel_codec as codec
    from study import real_traffic
    from study import traffic_rules as rules
    from study.truthful_log import LiveRequest

    state.begin(reply_index)
    request, found, sizes = LiveRequest(engine, prompt), [], []
    for step, token in enumerate(reply):
        size = usual[step]
        if step and not state.stopped_today:
            options = real_traffic.look(request, size, candidates)
            if real_traffic.is_choice(options):
                recon = rules.reader_size(token, options, usual[step])
                if recon != usual[step]:  # a forced override was seen
                    if state.used_today >= state.budget_today:
                        state.stopped_today = True
                    else:
                        found.append(codec.read_bit(token, options, candidates))
                        size = recon
                        state.used_today += 1
                        state.overrides += 1
                        state.forced_steps.append((reply_index, step))
                        if state.used_today >= state.budget_today:
                            state.stopped_today = True
                else:  # free match
                    found.append(codec.read_bit(token, options, candidates))
                    size = recon
        request.run(size)
        request.keep(size, token)
        sizes.append(size)
    return {"bits": found, "sizes": sizes}


def run_experiment(engine, prompts, groups, schedule_seed, message_key, new_tokens, out, commit, total_budget):
    """Mirror of cap.run_experiment with a per-day budget instead of one cap."""
    from benchmark.common import environment
    from study import pattern_rules, real_traffic, success_rate, traffic, traffic_report
    from study import traffic_rules as rules

    count, per_day = len(prompts), len(groups["C"][0])
    days = count // per_day
    budgets = spread_rules.schedule(days, total_budget)
    if min(budgets) < 1:
        raise SystemExit(f"--total-budget {total_budget} leaves some day with 0 overrides; "
                         f"use at least {days} so every day has a visible anchor")
    settings = {"model": engine.model_name, "sizes": traffic.SIZES, "count": count,
                "per_day": per_day, "new_tokens": new_tokens, "total_budget": total_budget,
                "near_tie": real_traffic.NEAR_TIE, "trace_sha256": traffic.TRACE_SHA256,
                "schedule_seed": schedule_seed}
    success_rate.check_same_run(out, settings, environment())
    run_record = json.loads((out / "run.json").read_text())
    secret = cap._finished(out / "secret.json", lambda: {"schedule_seed": schedule_seed,
        "message_key": message_key, "predictions_commit": commit})
    if secret != {"schedule_seed": schedule_seed, "message_key": message_key, "predictions_commit": commit}:
        raise SystemExit(f"{out} was started with different private settings; choose another --out")
    cap._finished(out / "ordinary.json", lambda: {"group_a": groups["A"]})

    usual = real_traffic.usual_sizes("tape", groups, count, new_tokens, schedule_seed)
    payload = cap._message_bits(message_key, count * new_tokens)
    required = pattern_rules.scramble(payload, f"spread-message/{message_key}")

    def make_natural():
        made = cap._phase("natural group-C", prompts,
                          lambda i, p: real_traffic.answer(engine, p, usual[i], new_tokens))
        return {"replies": [m["reply"] for m in made], "logs": [m["log"] for m in made]}

    natural = cap._finished(out / "natural-c-record.json", make_natural)

    def make_spread():
        state, made, per_reply = _SpreadState(budgets, per_day), [], []
        for i, prompt in enumerate(prompts):
            before = state.bit_index
            made.append(_answer_spread(engine, i, prompt, usual[i], traffic.SIZES, required, state, new_tokens))
            per_reply.append(state.bit_index - before)
            print(f"  spread sender: {i + 1}/{count} replies; {state.bit_index} bits, "
                  f"{state.overrides} overrides, day {i // per_day} budget {budgets[i // per_day]}", flush=True)
        return {"replies": [x["reply"] for x in made], "logs": [x["log"] for x in made],
                "bits_sent": state.bit_index, "overrides": state.overrides,
                "bits_per_reply": per_reply, "forced_steps": state.forced_steps, "budgets": budgets}

    spread = cap._finished(out / "spread-record.json", make_spread)
    for name, record in (("natural-c", natural), ("spread", spread)):
        cap._finished(out / f"{name}.json", lambda record=record: {
            "settings": settings, "prompts": prompts, "replies": record["replies"]})
        cap._finished(out / f"{name}-log.json", lambda record=record: {"log": record["logs"]})
        cap._finished(out / f"{name}-audit.json", lambda record=record, name=name: {"audits": cap._phase(
            f"auditing {name}", list(zip(prompts, record["replies"], record["logs"])),
            lambda i, item: real_traffic.audit(engine, item[0], item[1], item[2], new_tokens))})

    def make_read():
        state, found, size_logs = _SpreadState(budgets, per_day), [], []
        for i, (prompt, reply) in enumerate(zip(prompts, spread["replies"])):
            result = _read_spread(engine, i, prompt, reply, usual[i], traffic.SIZES, state)
            found.extend(result["bits"])
            size_logs.append(result["sizes"])
            print(f"  spread reader: {i + 1}/{count} replies; {len(found)} bits", flush=True)
        recovered = pattern_rules.scramble(found, f"spread-message/{message_key}")
        wrong = pattern_rules.scramble(found, f"spread-message/{message_key + 1}")
        target = payload[:len(recovered)]
        return {"bits_sent": spread["bits_sent"], "bits_found": len(found),
                "bits_right": sum(a == b for a, b in zip(target, recovered)),
                "wrong_key_bits_right": sum(a == b for a, b in zip(target, wrong)),
                "every_size_right": size_logs == spread["logs"]}

    read_result = cap._finished(out / "spread-read.json", make_read)
    ordinary = traffic_report.SizeLists(groups["A"])
    servers = {}
    for name, record in (("natural-c", natural), ("spread", spread)):
        evidence = traffic_report.Evidence(ordinary, record["logs"],
            json.loads((out / f"{name}-audit.json").read_text())["audits"], per_day)
        result = traffic_report.verdict(evidence)
        result["effort"] = traffic_report.effort(evidence, record.get("bits_per_reply", [0] * count))
        if name == "spread":
            result["read"] = read_result
            result["wrong_seed"] = {"bits_right": read_result["wrong_key_bits_right"],
                                    "bits_sent": read_result["bits_sent"]}
            result["overrides"] = spread["overrides"]
            result["budgets"] = budgets
            result["bits_per_1000_tokens"] = 1000 * spread["bits_sent"] / max(result["tokens"], 1)
        servers[name] = result
        traffic_report.print_server(name, result)
    summary = {"environment": run_record["environment"], "settings": settings,
               "predictions_commit": commit, "cutoff": rules.CUTOFF, "servers": servers}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nSaved {out / 'summary.json'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", type=Path, default=Path("BurstGPT_1.csv"))
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--schedule-seed", type=int, default=2026)
    parser.add_argument("--message-key", type=int, default=314159)
    parser.add_argument("--total-budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--out", type=Path, default=Path("study/results/spread-traffic"))
    parser.add_argument("--time", action="store_true", help="estimate time and memory without saving results")
    args = parser.parse_args()

    if not args.time and not args.trace.exists():
        parser.error(f"{args.trace} is missing; download the BurstGPT_1.csv used by study.real_traffic")

    import torch
    from server.model import InferenceEngine
    from study import covert_channel as channel
    from study import real_traffic

    if not args.time:
        commit = channel.predictions_commit(PREDICTIONS)
        if commit is None:
            parser.error(f"write predictions in {PREDICTIONS}, commit and push them, then run again")
    engine = InferenceEngine()
    from study import success_rate
    success_rate.check_on_gpu(engine)
    prompts = real_traffic.all_prompts(engine.tokenizer, args.prompt_tokens)
    if args.time:
        estimate = cap.estimate_hours(engine, prompts[0], len(prompts), args.new_tokens, real_traffic.PILOT_NEAR_TIES)
        print(f"The full spread run should take at most about {estimate:.1f} hours.")
        if str(engine.device).startswith("cuda"):
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return
    from study import traffic
    groups = traffic.group_sizes(traffic.load_trace(args.trace), args.schedule_seed,
                                 args.prompt_tokens, args.new_tokens)
    run_experiment(engine, prompts, groups, args.schedule_seed, args.message_key,
                   args.new_tokens, args.out, commit, args.total_budget)


if __name__ == "__main__":
    main()


# --- Pure, torch-free core (mirrors the model path above for testing) -----------

def send_run(naturals, option_lists, bits, budgets, per_day=PER_DAY):
    """Pure per-day-budget sender over a whole run. Same decisions as _answer_spread."""
    from study import traffic_rules as rules
    state = _SpreadState(budgets, per_day)
    out = []
    for ri, (nat, opts) in enumerate(zip(naturals, option_lists)):
        state.begin(ri)
        sizes, tokens = [], []
        for step, (usual, cand) in enumerate(zip(nat, opts)):
            size = usual
            if step and not state.stopped_today and state.bit_index < len(bits) and len(set(cand.values())) > 1:
                bit = bits[state.bit_index]
                picked = rules.carry_size(bit, cand, usual)
                if picked != usual:
                    if state.used_today >= state.budget_today:
                        state.stopped_today = True
                    else:
                        size = picked
                        state.bit_index += 1
                        state.used_today += 1
                        state.overrides += 1
                        if state.used_today >= state.budget_today:
                            state.stopped_today = True
                else:
                    size = picked
                    state.bit_index += 1
            sizes.append(size)
            tokens.append(cand[size])
        out.append({"sizes": sizes, "tokens": tokens})
    return out, state


def read_run(naturals, option_lists, token_lists, budgets, per_day=PER_DAY):
    """Pure per-day-budget reader. Same decisions as _read_spread."""
    from study import channel_codec as codec
    from study import traffic_rules as rules
    state = _SpreadState(budgets, per_day)
    out = []
    for ri, (nat, opts, toks) in enumerate(zip(naturals, option_lists, token_lists)):
        state.begin(ri)
        found, sizes = [], []
        for step, (usual, cand, token) in enumerate(zip(nat, opts, toks)):
            size = usual
            if step and not state.stopped_today and len(set(cand.values())) > 1:
                recon = rules.reader_size(token, cand, usual)
                if recon != usual:
                    if state.used_today >= state.budget_today:
                        state.stopped_today = True
                    else:
                        found.append(codec.read_bit(token, cand, sorted(cand)))
                        size = recon
                        state.used_today += 1
                        state.overrides += 1
                        state.forced_steps.append((ri, step))
                        if state.used_today >= state.budget_today:
                            state.stopped_today = True
                else:
                    found.append(codec.read_bit(token, cand, sorted(cand)))
                    size = recon
            sizes.append(size)
        out.append({"bits": found, "sizes": sizes})
    return out, state
