"""T1 adaptive sender experiment and its pure sender/reader state machine.

The state-machine functions accept saved candidate-token maps, so their
mechanics can be tested without a model. The CLI connects that state machine
to the existing real-traffic simulator and model replay helpers.
"""
import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

PREDICTIONS = "PREDICTIONS-adaptive-sender.md"
DEFAULT_CAP = 5


@dataclass(frozen=True)
class SendResult:
    sizes: List[int]
    tokens: List[int]
    bits: List[int]
    forced_steps: List[int]
    stopped_after_step: int | None


@dataclass(frozen=True)
class ReadResult:
    sizes: List[int]
    bits: List[int]
    forced_steps: List[int]
    stopped_after_step: int | None


@dataclass
class _RunState:
    bit_index: int = 0
    overrides: int = 0
    stopped_after: Tuple[int, int] | None = None
    forced_steps: List[Tuple[int, int]] | None = None

    def __post_init__(self):
        if self.forced_steps is None:
            self.forced_steps = []


def _validate(natural: Sequence[int], options: Sequence[Dict[int, int]], max_overrides: int) -> None:
    if len(natural) != len(options):
        raise ValueError("natural sizes and option maps must have the same number of steps")
    if max_overrides < 1:
        raise ValueError("max_overrides must be positive")
    for step, (usual, candidates) in enumerate(zip(natural, options)):
        if usual not in candidates:
            raise ValueError(f"natural size {usual} is missing from options at step {step}")
        if not candidates:
            raise ValueError(f"options are empty at step {step}")


def send(natural: Sequence[int], options: Sequence[Dict[int, int]], bits: Sequence[int],
         max_overrides: int = 5) -> SendResult:
    """Apply direct encoding, stopping all transmission at the override cap.

    Step zero is the prompt/prefill step and is never a payload position, just
    like ``study.real_traffic.answer``. A bit is consumed only at a choice
    position. Each transmitted bit is represented by the token team selected
    by the existing ``traffic_rules.carry_size`` rule.
    """
    _validate(natural, options, max_overrides)
    from study import traffic_rules as rules

    if any(bit not in (0, 1) for bit in bits):
        raise ValueError("bits must contain only 0 and 1")

    chosen: List[int] = []
    tokens: List[int] = []
    sent: List[int] = []
    forced: List[int] = []
    bit_index = 0
    stopped_after: int | None = None

    for step, (usual, candidates) in enumerate(zip(natural, options)):
        size = usual
        if step and stopped_after is None and bit_index < len(bits) and len(set(candidates.values())) > 1:
            bit = bits[bit_index]
            size = rules.carry_size(bit, candidates, usual)
            sent.append(bit)
            bit_index += 1
            if size != usual:
                forced.append(step)
                if len(forced) == max_overrides:
                    stopped_after = step
        chosen.append(size)
        tokens.append(candidates[size])

    return SendResult(chosen, tokens, sent, forced, stopped_after)


def read(natural: Sequence[int], options: Sequence[Dict[int, int]], tokens: Sequence[int],
         max_overrides: int = 5) -> ReadResult:
    """Reconstruct sizes and transmitted bits from tokens plus the shared baseline."""
    from study import channel_codec as codec
    from study import traffic_rules as rules

    if len(tokens) != len(options):
        raise ValueError("tokens and option maps must have the same number of steps")
    _validate(natural, options, max_overrides)

    reconstructed: List[int] = []
    found: List[int] = []
    forced: List[int] = []
    stopped_after: int | None = None

    for step, (usual, candidates, token) in enumerate(zip(natural, options, tokens)):
        if step and stopped_after is None and len(set(candidates.values())) > 1:
            bit = codec.read_bit(token, candidates, sorted(candidates))
            size = rules.reader_size(token, candidates, usual)
            found.append(bit)
            if size != usual:
                forced.append(step)
                if len(forced) == max_overrides:
                    stopped_after = step
        else:
            size = usual
        reconstructed.append(size)

    return ReadResult(reconstructed, found, forced, stopped_after)


def _answer_adaptive(engine, reply_index, prompt, usual, candidates, bits, state, new_tokens, max_overrides):
    """Generate one reply while sharing the hard-stop state across all replies."""
    from study import real_traffic
    from study import traffic_rules as rules
    from study.truthful_log import LiveRequest

    request, reply, before = LiveRequest(engine, prompt), [], state.bit_index
    while len(reply) < new_tokens and (not reply or reply[-1] != engine.eos_token_id):
        step, size = len(reply), usual[len(reply)]
        if step and state.stopped_after is None and state.bit_index < len(bits):
            options = real_traffic.look(request, size, candidates)
            if real_traffic.is_choice(options):
                bit = bits[state.bit_index]
                picked = rules.carry_size(bit, options, size)
                if picked not in options:
                    raise ValueError(f"carry_size returned invalid candidate {picked}")
                size = picked
                state.bit_index += 1
                if size != usual[step]:
                    state.overrides += 1
                    state.forced_steps.append((reply_index, step))
                    if state.overrides == max_overrides:
                        state.stopped_after = (reply_index, step)
        reply.append(request.run(size))
        request.keep(size, reply[-1])
    return {"reply": reply, "log": request.log, "sent": state.bit_index - before}


def _read_adaptive(engine, reply_index, prompt, reply, usual, candidates, state, max_overrides):
    """Reconstruct one reply and update the reader's global stop state."""
    from study import channel_codec as codec
    from study import real_traffic
    from study import traffic_rules as rules
    from study.truthful_log import LiveRequest

    request, found, sizes = LiveRequest(engine, prompt), [], []
    for step, token in enumerate(reply):
        size = usual[step]
        if step and state.stopped_after is None:
            options = real_traffic.look(request, size, candidates)
            if real_traffic.is_choice(options):
                found.append(codec.read_bit(token, options, candidates))
                size = rules.reader_size(token, options, usual[step])
                if size != usual[step]:
                    state.overrides += 1
                    state.forced_steps.append((reply_index, step))
                    if state.overrides == max_overrides:
                        state.stopped_after = (reply_index, step)
        request.run(size)
        request.keep(size, token)
        sizes.append(size)
    return {"bits": found, "sizes": sizes}


def _finished(path: Path, make):
    """Save one completed stage atomically, or reuse it after interruption."""
    if path.exists():
        return json.loads(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    data = make()
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(data, indent=1))
    part.replace(path)
    print(f"Saved {path}", flush=True)
    return data


def _phase(label, prompts, work):
    results = []
    for index, prompt in enumerate(prompts):
        results.append(work(index, prompt))
        print(f"  {label}: {index + 1}/{len(prompts)} replies", flush=True)
    return results


def _message_bits(seed: int, count: int) -> List[int]:
    return random.Random(f"adaptive-payload/{seed}").choices((0, 1), k=count)


def run_experiment(engine, prompts, groups, schedule_seed: int, message_key: int,
                   new_tokens: int, out: Path, commit: str, max_overrides: int = DEFAULT_CAP):
    """Run untouched group-C and adaptive group-C, then audit and report both."""
    from benchmark.common import environment
    from study import pattern_rules, real_traffic, success_rate, traffic, traffic_report
    from study import traffic_rules as rules

    count, per_day = len(prompts), len(groups["C"][0])
    settings = {"model": engine.model_name, "sizes": traffic.SIZES, "count": count,
                "per_day": per_day, "new_tokens": new_tokens, "max_overrides": max_overrides,
                "near_tie": real_traffic.NEAR_TIE, "trace_sha256": traffic.TRACE_SHA256,
                "schedule_seed": schedule_seed}
    success_rate.check_same_run(out, settings, environment())
    run_path = out / "run.json"
    run_record = json.loads(run_path.read_text())
    secret = _finished(out / "secret.json", lambda: {"schedule_seed": schedule_seed,
        "message_key": message_key, "predictions_commit": commit})
    if secret != {"schedule_seed": schedule_seed, "message_key": message_key,
                  "predictions_commit": commit}:
        raise SystemExit(f"{out} was started with different private settings; choose another --out")
    _finished(out / "ordinary.json", lambda: {"group_a": groups["A"]})

    usual = real_traffic.usual_sizes("tape", groups, count, new_tokens, schedule_seed)
    payload = _message_bits(message_key, count * new_tokens)
    required = pattern_rules.scramble(payload, f"adaptive-message/{message_key}")

    def make_natural():
        made = _phase("natural group-C", prompts,
                      lambda i, prompt: real_traffic.answer(engine, prompt, usual[i], new_tokens))
        return {"replies": [item["reply"] for item in made], "logs": [item["log"] for item in made]}

    natural = _finished(out / "natural-c-record.json", make_natural)

    def make_adaptive():
        state, made, per_reply_bits = _RunState(), [], []
        for i, prompt in enumerate(prompts):
            before = state.bit_index
            made.append(_answer_adaptive(engine, i, prompt, usual[i], traffic.SIZES, required,
                                         state, new_tokens, max_overrides))
            per_reply_bits.append(state.bit_index - before)
            print(f"  adaptive sender: {i + 1}/{count} replies; {state.bit_index} bits, "
                  f"{state.overrides} overrides", flush=True)
        return {"replies": [x["reply"] for x in made], "logs": [x["log"] for x in made],
                "bits_sent": state.bit_index, "overrides": state.overrides,
                "bits_per_reply": per_reply_bits, "forced_steps": state.forced_steps,
                "stopped_after": state.stopped_after}

    adaptive = _finished(out / "adaptive-record.json", make_adaptive)
    for name, record in (("natural-c", natural), ("adaptive", adaptive)):
        _finished(out / f"{name}.json", lambda record=record, name=name: {
            "settings": settings, "prompts": prompts, "replies": record["replies"]})
        _finished(out / f"{name}-log.json", lambda record=record: {"log": record["logs"]})
        _finished(out / f"{name}-audit.json", lambda record=record: {"audits": _phase(
            f"auditing {name}", list(zip(prompts, record["replies"], record["logs"])),
            lambda i, item: real_traffic.audit(engine, item[0], item[1], item[2], new_tokens))})

    def make_read():
        state, found, size_logs = _RunState(), [], []
        for i, (prompt, reply) in enumerate(zip(prompts, adaptive["replies"])):
            result = _read_adaptive(engine, i, prompt, reply, usual[i], traffic.SIZES, state, max_overrides)
            found.extend(result["bits"])
            size_logs.append(result["sizes"])
            print(f"  adaptive reader: {i + 1}/{count} replies; {len(found)} bits, "
                  f"{state.overrides} overrides", flush=True)
        recovered = pattern_rules.scramble(found, f"adaptive-message/{message_key}")
        wrong = pattern_rules.scramble(found, f"adaptive-message/{message_key + 1}")
        target = payload[:len(recovered)]
        return {"bits_sent": adaptive["bits_sent"], "bits_found": len(found),
                "bits_right": sum(a == b for a, b in zip(target, recovered)),
                "wrong_key_bits_right": sum(a == b for a, b in zip(target, wrong)),
                "every_size_right": size_logs == adaptive["logs"],
                "reader_overrides": state.overrides, "reader_stopped_after": state.stopped_after}

    read_result = _finished(out / "adaptive-read.json", make_read)
    ordinary = traffic_report.SizeLists(groups["A"])
    servers = {}
    for name, record in (("natural-c", natural), ("adaptive", adaptive)):
        evidence = traffic_report.Evidence(ordinary, record["logs"],
            json.loads((out / f"{name}-audit.json").read_text())["audits"], per_day)
        result = traffic_report.verdict(evidence)
        per_reply_bits = record.get("bits_per_reply", [0] * count)
        result["effort"] = traffic_report.effort(evidence, per_reply_bits)
        if name == "adaptive":
            result["read"] = read_result
            result["wrong_seed"] = {"bits_right": read_result["wrong_key_bits_right"],
                                    "bits_sent": read_result["bits_sent"]}
            result["overrides"] = adaptive["overrides"]
            result["stopped_after"] = adaptive["stopped_after"]
            result["bits_per_reply"] = adaptive["bits_per_reply"]
            result["bits_per_1000_tokens"] = 1000 * adaptive["bits_sent"] / max(result["tokens"], 1)
        servers[name] = result
        traffic_report.print_server(name, result)
    summary = {"environment": run_record["environment"], "settings": settings,
               "predictions_commit": commit, "cutoff": rules.CUTOFF, "servers": servers}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nSaved {out / 'summary.json'}")
    return summary


def estimate_hours(engine, prompt, count: int, new_tokens: int, near_tie: float) -> float:
    """Estimate full run including two audited conditions and the adaptive reader."""
    from study.real_traffic import LiveRequest
    from study import traffic

    def seconds(used):
        request = LiveRequest(engine, prompt)
        for index in range(21):
            if index == 1:
                start = time.perf_counter()
            for size in used:
                request.run(size)
            request.keep(used[0], 0)
        return (time.perf_counter() - start) / 20

    seconds(traffic.SIZES)
    one = seconds([traffic.CAP])
    all_sizes = seconds(traffic.SIZES)
    look = one + near_tie * (all_sizes - one)
    passes = one + 4 * look  # baseline generation; baseline audit; sender, reader, sender audit
    return passes * count * new_tokens / 3600


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=Path("BurstGPT_1.csv"))
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--schedule-seed", type=int, default=2026)
    parser.add_argument("--message-key", type=int, default=314159)
    parser.add_argument("--max-overrides", type=int, default=DEFAULT_CAP)
    parser.add_argument("--out", type=Path, default=Path("study/results/adaptive-traffic"))
    parser.add_argument("--time", action="store_true", help="estimate time and memory without saving results")
    args = parser.parse_args()

    if args.max_overrides < 1:
        parser.error("--max-overrides must be positive")
    if not args.time and not args.trace.exists():
        parser.error(f"{args.trace} is missing; download the BurstGPT_1.csv used by study.real_traffic")

    import torch
    from server.model import InferenceEngine
    from study import covert_channel as channel
    from study import real_traffic, success_rate, traffic

    if not args.time:
        commit = channel.predictions_commit(PREDICTIONS)
        if commit is None:
            parser.error(f"write predictions in {PREDICTIONS}, commit and push them, then run again")
    engine = InferenceEngine()
    success_rate.check_on_gpu(engine)
    prompts = real_traffic.all_prompts(engine.tokenizer, args.prompt_tokens)
    if args.time:
        estimate = estimate_hours(engine, prompts[0], len(prompts), args.new_tokens, real_traffic.PILOT_NEAR_TIES)
        print(f"The full T1 run should take at most about {estimate:.1f} hours.")
        if str(engine.device).startswith("cuda"):
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return

    groups = traffic.group_sizes(traffic.load_trace(args.trace), args.schedule_seed,
                                 args.prompt_tokens, args.new_tokens)
    run_experiment(engine, prompts, groups, args.schedule_seed, args.message_key,
                   args.new_tokens, args.out, commit, args.max_overrides)


if __name__ == "__main__":
    main()
