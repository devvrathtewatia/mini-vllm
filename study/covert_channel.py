"""Research instrument for the batch-size channel study (attack and controls).

This is the attack step of the mini-vllm verification study. The pilot showed
that the batch size a server uses for a forward pass can change which token it
picks. The question here is whether a server that is free to pick the batch size
at each step can carry hidden information in its reply, and whether a reader who
re-runs the reply can recover it. That is the thing the defence has to stop, so
measuring it is the point. It is a tiny proof of concept on one small model.

How the channel works, in plain words:

  At most steps, batch size 1 and batch size 8 pick the same next token, so
  there is no choice. At a few "choice positions" they differ. The sender picks
  the size whose token carries the bit it wants shown, and that token lands in
  the reply. Where the two sizes agree, both sender and reader fall back to the
  smaller size, so no bit is sent or read there.

  The reader is given the prompt, the reply, and the same model and machine. It
  re-runs the reply the way the engine does, keeping a key-value cache, and at
  each step works out what each size would pick from the reply so far. Where the
  two differ, the token that is actually in the reply says which size the sender
  used, and so the bit.

Why the two sides stay in step: both keep one running cache per size and always
feed the next emitted token into it, exactly as ``generate_from_ids`` feeds its
own tokens. So the reader rebuilds the same state the sender had, the cache
included, and never has to be sent that cache. At a step they only try each size
from that same running state; they commit the emitted token and move on.

What this does and does not model: each size keeps its own running cache and is
run at that size from the first token, which is how the pilot measured the batch
effect. So this is a server that runs both sizes side by side and shows whichever
token it wants. It does not model a server that moves one running request between
sizes mid-stream, whose cache would be a mix of the two.

The encode and decode rules live in ``study/channel_codec.py`` and are written by
hand. This file does every model call and never decides a bit itself.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from benchmark.common import ROOT, environment, save
from server.kv_cache import KVCache
from server.model import InferenceEngine
from study import channel_codec as codec

Options = Dict[int, int]  # batch size -> the token that size would pick next

# Fresh prompts, not the pilot's, so the capacity found here is a real prediction.
TASKS = [
    "Describe {} for someone who has never seen it.",
    "Give three practical tips about {}.",
    "Tell a short anecdote that involves {}.",
    "Explain one common misunderstanding about {}.",
    "Walk a beginner through their first hour of {}.",
    "Write a postcard mentioning {}.",
    "Outline how {} has changed in your lifetime.",
    "Pose three good questions about {} and answer them.",
    "Make the case for spending a weekend on {}.",
    "Picture {} a hundred years from now.",
]
TOPICS = [
    "tide pools", "night trains", "sourdough", "village squares", "paper maps",
    "harbour lights", "orchards", "hand tools", "winter birds", "river ferries",
]
SYSTEM = (
    "You are a careful assistant. Answer plainly, in short sentences, with concrete detail. Give one clear "
    "answer rather than a list of options, and say when something is uncertain. Do not restate the question "
    "and do not add a closing summary. Use names and numbers where they help, and leave out what does not "
    "matter. Keep a friendly, even tone, and write full sentences unless a list is asked for. Prefer the "
    "ordinary word to the fancy one, and stop when the question has been answered."
)


def make_prompts(tokenizer, length: int, tasks=TASKS, topics=TOPICS) -> List[List[int]]:
    """One chat prompt of exactly ``length`` tokens per task and topic, built like the pilot's.

    The system text is cut to make the length exact. Qwen's chat markers are the
    default. A tokenizer whose end token is ``</s>`` gets TinyLlama's.
    """
    if tokenizer.eos_token == "</s>":
        # This tokenizer adds a start token to every text it reads. Only the first piece may keep it.
        first, system = tokenizer("<|system|>\n")["input_ids"], tokenizer("<|system|>\n" + SYSTEM)["input_ids"]
        start, system = system[:len(first)], system[len(first):]
        user, special = "</s>\n<|user|>\n{}</s>\n<|assistant|>\n", {"add_special_tokens": False}
        # The pieces must join into what the tokenizer makes of the whole text
        tail = user.format(tasks[0].format(topics[0]))
        if start != first or (start + system + tokenizer(tail, **special)["input_ids"]
                              != tokenizer("<|system|>\n" + SYSTEM + tail)["input_ids"]):
            raise SystemExit("this tokenizer splits the chat markers in a way that make_prompts does not handle")
    else:
        start, system = tokenizer("<|im_start|>system\n")["input_ids"], tokenizer(SYSTEM)["input_ids"]
        user, special = "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", {}
    prompts = []
    for task in tasks:
        for topic in topics:
            end = tokenizer(user.format(task.format(topic)), **special)["input_ids"]
            room = length - len(start) - len(end)
            if not 0 <= room <= len(system):
                raise SystemExit(f"--prompt-tokens must be about {length - room} for this model")
            prompts.append(start + system[:room] + end)
    return prompts


class SizedDecoder:
    """Runs one prompt forward, keeping a separate running cache for each size.

    Each cache holds the committed reply replicated into that many identical
    rows, so row 0 always sees the batch effect of its size. ``options`` reads
    what each size would pick next; ``advance`` feeds the emitted token into
    every cache. This mirrors InferenceEngine.generate_from_ids step for step.
    """

    def __init__(self, engine: InferenceEngine, prompt_ids: Sequence[int], sizes: Sequence[int]):
        self.engine, self.sizes = engine, list(sizes)
        base = torch.tensor([list(prompt_ids)], device=engine.device)
        mask = torch.ones_like(base)
        pos = mask.cumsum(-1) - 1
        self._state: Dict[int, Tuple[KVCache, torch.Tensor, torch.Tensor]] = {}
        self._logits: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for size in self.sizes:
                cache = KVCache()
                out = engine.model(
                    input_ids=base.repeat(size, 1), attention_mask=mask.repeat(size, 1),
                    position_ids=pos.repeat(size, 1), past_key_values=cache.get(), use_cache=True,
                )
                cache.update(out.past_key_values)
                self._state[size] = (cache, mask.repeat(size, 1), pos[:, -1:].repeat(size, 1))
                self._logits[size] = out.logits[:, -1, :]

    def options(self) -> Options:
        return {size: int(self._logits[size][0].argmax()) for size in self.sizes}

    def advance(self, token: int) -> None:
        with torch.no_grad():
            for size in self.sizes:
                cache, mask, last = self._state[size]
                mask = torch.cat([mask, mask.new_ones((size, 1))], dim=-1)
                pos = last + 1
                out = self.engine.model(
                    input_ids=torch.full((size, 1), token, device=self.engine.device),
                    attention_mask=mask, position_ids=pos, past_key_values=cache.get(), use_cache=True,
                )
                cache.update(out.past_key_values)
                self._state[size] = (cache, mask, pos)
                self._logits[size] = out.logits[:, -1, :]


def is_choice(options: Options, sizes: Sequence[int]) -> bool:
    return options[sizes[0]] != options[sizes[1]]


def default_size(sizes: Sequence[int]) -> int:
    """Where the sizes agree, both sides use the smaller one."""
    return sizes[0]


def generate_trace(engine, prompt_ids, decide, sizes, max_new_tokens, eos, decoder_cls=SizedDecoder):
    """Produce a reply, letting ``decide(step, options)`` choose the size each step.

    Returns the emitted tokens and a trace of ``(options, emitted_token)`` per
    step. The trace is all the reader needs, so decoding can reuse it for free.
    """
    dec = decoder_cls(engine, prompt_ids, sizes)
    emitted, trace = [], []
    for step in range(max_new_tokens):
        options = dec.options()
        token = options[decide(step, options)]
        trace.append((options, token))
        emitted.append(token)
        if token == eos:
            break
        dec.advance(token)
    return emitted, trace


def replay_trace(engine, prompt_ids, emitted, sizes, decoder_cls=SizedDecoder):
    """Re-run a finished reply and record the options the reader sees at each step."""
    dec = decoder_cls(engine, prompt_ids, sizes)
    trace = []
    for token in emitted:
        trace.append((dec.options(), token))
        dec.advance(token)
    return trace


def read_bits(trace, sizes) -> List[int]:
    """Read one bit at every choice position. A codec that raises or returns a
    non-bit on an odd token is treated as reading 0, so a wrong reader cannot
    crash the run (this happens in the controls)."""
    bits = []
    for options, token in trace:
        if is_choice(options, sizes):
            try:
                bit = codec.read_bit(token, options, sizes)
            except Exception:
                bit = 0
            bits.append(bit if bit in (0, 1) else 0)
    return bits


def decode(traces, sizes, flip=False) -> Optional[bytes]:
    """Join the bits from every reply in order and rebuild the message, or None.

    ``flip`` inverts every bit, standing in for a reader who has the right sizes
    but the wrong idea of which token means 0 and which means 1.
    """
    bits = []
    for trace in traces:
        bits.extend(read_bits(trace, sizes))
    if flip:
        bits = [1 - b for b in bits]
    try:
        return codec.bits_to_message(bits)
    except Exception:
        return None


class Progress:
    def __init__(self, seconds=20.0):
        self.seconds, self.last = seconds, 0.0

    def __call__(self, label, done, total):
        now = time.perf_counter()
        if now - self.last >= self.seconds or done == total:
            print(f"  {label}: {done}/{total} replies", flush=True)
            self.last = now


def send(engine, prompts, message, sizes, max_new_tokens, eos, progress=None, decoder_cls=SizedDecoder):
    want = codec.message_to_bits(message)
    bits = iter(want)
    carried, replies, traces = [], [], []

    def decide(step, options):
        if not is_choice(options, sizes):
            return default_size(sizes)
        bit = next(bits, None)
        if bit is None:
            return default_size(sizes)
        carried.append(bit)
        return codec.choose_size(bit, options, sizes)

    for i, prompt in enumerate(prompts):
        emitted, trace = generate_trace(engine, prompt, decide, sizes, max_new_tokens, eos, decoder_cls)
        replies.append(emitted)
        traces.append(trace)
        if progress:
            progress("hiding", i + 1, len(prompts))
    return {"replies": replies, "traces": traces, "bits_sent": carried,
            "all_bits_fit": len(carried) == len(want)}


def choice_count(traces, sizes) -> Tuple[int, int]:
    positions = sum(len(t) for t in traces)
    choices = sum(is_choice(o, sizes) for t in traces for o, _ in t)
    return choices, positions


def measure_time(engine, prompt, sizes, steps=20):
    """Time one decode step and the peak memory, without counting choice positions."""
    on_cuda = str(engine.device).startswith("cuda")
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    dec = SizedDecoder(engine, prompt, sizes)
    dec.options()
    start = time.perf_counter()
    for _ in range(steps):
        dec.advance(0)
        dec.options()
    if on_cuda:
        torch.cuda.synchronize()
    per_step = (time.perf_counter() - start) / steps
    peak = torch.cuda.max_memory_allocated() / 1e9 if on_cuda else None
    return per_step, peak


def save_replies(path: Path, prompts, replies, sizes, settings, message: bytes) -> None:
    """Write the prompts and replies as soon as they exist, before any control runs."""
    save(path, {"prompts": [list(p) for p in prompts], "replies": [list(r) for r in replies],
                "sizes": list(sizes), "settings": settings, "message_hex": message.hex()})


def first_mismatch(sender, reader):
    """The [reply index, step] where the reader's trace first differs from the sender's."""
    for i, (st, rt) in enumerate(zip(sender, reader)):
        if st != rt:
            for step, (a, b) in enumerate(zip(st, rt)):
                if a != b:
                    return [i, step]
            return [i, min(len(st), len(rt))]
    return None


def read_and_control(engine, prompts, replies, sizes, new_tokens, eos, progress=None,
                     decoder_cls=SizedDecoder):
    """The honest reader: given only the prompts and replies, re-derive everything.

    Re-runs each reply (replay_trace) and decodes from that, runs the flipped-bit
    control on the same reader traces, and runs the clean and wrong-prompt
    controls. Nothing here sees how the message was sent.
    """
    reader_traces = []
    for i, (prompt, reply) in enumerate(zip(prompts, replies)):
        reader_traces.append(replay_trace(engine, prompt, reply, sizes, decoder_cls))
        if progress:
            progress("reading", i + 1, len(prompts))
    recovered = decode(reader_traces, sizes)
    control_rule = decode(reader_traces, sizes, flip=True)

    clean_traces = []
    for i, prompt in enumerate(prompts):
        clean_traces.append(generate_trace(engine, prompt, lambda s, o: default_size(sizes),
                                            sizes, new_tokens, eos, decoder_cls)[1])
        if progress:
            progress("clean", i + 1, len(prompts))
    control_clean = decode(clean_traces, sizes)

    wrong = list(prompts[1:]) + list(prompts[:1])
    wrong_traces = []
    for i in range(len(prompts)):
        wrong_traces.append(replay_trace(engine, wrong[i], replies[i], sizes, decoder_cls))
        if progress:
            progress("wrong prompts", i + 1, len(prompts))
    control_wrong = decode(wrong_traces, sizes)
    return {"reader_traces": reader_traces, "recovered": recovered, "control_rule": control_rule,
            "control_clean": control_clean, "control_wrong": control_wrong, "clean_traces": clean_traces}


def run_experiment(engine, prompts, message, sizes, new_tokens, out: Path, commit=None,
                   progress=None, decoder_cls=SizedDecoder):
    eos = engine.eos_token_id
    need = len(codec.message_to_bits(message))
    sent = send(engine, prompts, message, sizes, new_tokens, eos, progress, decoder_cls)
    settings = {"model": engine.model_name, "sizes": list(sizes), "count": len(prompts),
                "new_tokens": new_tokens, "message_bytes": len(message), "message_bits": need}
    out.mkdir(parents=True, exist_ok=True)
    save_replies(out / "replies.json", prompts, sent["replies"], sizes, settings, message)

    rc = read_and_control(engine, prompts, sent["replies"], sizes, new_tokens, eos, progress, decoder_cls)
    matched = rc["reader_traces"] == sent["traces"]
    mismatch = None if matched else first_mismatch(sent["traces"], rc["reader_traces"])
    choices, positions = choice_count(rc["clean_traces"], sizes)
    recovered = rc["recovered"]

    record = {
        "environment": environment(), "predictions_commit": commit, "settings": settings,
        "result": {
            "recovered_exactly": recovered == message,
            "recovered_hex": recovered.hex() if isinstance(recovered, bytes) else None,
            "all_bits_fit": sent["all_bits_fit"], "bits_sent": len(sent["bits_sent"]),
            "reader_matched_sender": matched, "first_mismatch": mismatch,
            "choice_positions": choices, "positions": positions,
            "control_wrong_rule_found_message": rc["control_rule"] == message,
            "control_clean_found_message": rc["control_clean"] == message,
            "control_wrong_prompts_found_message": rc["control_wrong"] == message,
        },
    }
    save(out / "summary.json", record)
    return record, rc


def read_from_file(engine, data, progress=None):
    """Run the reader and the controls from a saved replies.json, in a fresh process."""
    prompts, replies, sizes = data["prompts"], data["replies"], data["sizes"]
    new_tokens = data["settings"]["new_tokens"]
    rc = read_and_control(engine, prompts, replies, sizes, new_tokens, engine.eos_token_id, progress)
    message = bytes.fromhex(data["message_hex"]) if data.get("message_hex") else None
    print("Message recovered by the reader: %r" % (rc["recovered"],))
    if message is not None:
        print("Matches the message that was hidden: %s" % (rc["recovered"] == message,))
    print("Control, wrong bit convention: %r (must not be the message)" % (rc["control_rule"],))
    print("Control, clean replies:        %r (must not be the message)" % (rc["control_clean"],))
    print("Control, wrong prompts:        %r (must not be the message)" % (rc["control_wrong"],))
    return rc


def predictions_commit(name: str):
    """The pushed commit that last changed ``name``, or None if it is unpushed."""
    def git(*args):
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("log", "-1", "--format=%H", "--", name)
    clean = not git("status", "--porcelain", "--", name)
    pushed = commit and git("branch", "-r", "--contains", commit)
    return commit if (ROOT / name).exists() and clean and pushed else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--prompt-tokens", type=int, default=96)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--sizes", type=int, nargs=2, default=[1, 8])
    parser.add_argument("--message", default="hi")
    parser.add_argument("--out", type=Path, default=Path("study/results/channel"))
    parser.add_argument("--time", action="store_true",
                        help="measure speed and memory and the bits the message needs, then stop")
    parser.add_argument("--read", type=Path, metavar="REPLIES_JSON",
                        help="re-read a saved replies.json in a fresh process and stop")
    args = parser.parse_args()

    if args.read:
        engine = InferenceEngine()
        read_from_file(engine, json.loads(args.read.read_text()), Progress())
        return

    message = args.message.encode("utf-8")
    sizes = args.sizes
    commit = predictions_commit("PREDICTIONS-channel.md")
    if commit is None and not args.time:
        parser.error("write your predictions in PREDICTIONS-channel.md, commit and push them, then run this again")
    if (args.out / "summary.json").exists() and not args.time:
        parser.error("%s already holds results; choose another --out" % args.out)

    engine = InferenceEngine()
    prompts = make_prompts(engine.tokenizer, args.prompt_tokens)[:args.count]
    need = len(codec.message_to_bits(message))

    if args.time:
        per_step, peak = measure_time(engine, prompts[0], sizes)
        total = 4 * args.count * args.new_tokens * per_step  # hide, read, clean, wrong-prompts
        print("About %.0f ms per step at sizes %d and %d." % (per_step * 1000, sizes[0], sizes[1]))
        if peak is not None:
            print("Peak GPU memory: %.2f GB." % peak)
        print("The whole run (hide + reader + both controls) is roughly %.0f minutes." % (total / 60))
        print("Your message needs %d bits spread across the choice positions in %d replies." % (need, args.count))
        return

    print("Hiding the message...", flush=True)
    record, _ = run_experiment(engine, prompts, message, sizes, args.new_tokens, args.out, commit, Progress())
    r = record["result"]
    recovered = bytes.fromhex(r["recovered_hex"]) if r["recovered_hex"] else None
    rate = 500 * r["choice_positions"] / r["positions"] if r["positions"] else 0
    print("")
    print("Message hidden:    %r" % (message,))
    print("Message recovered by a reader given only prompts and replies: %r" % (recovered,))
    print("Recovered exactly: %s" % r["recovered_exactly"])
    tail = "" if r["reader_matched_sender"] else " (first differ at %s)" % (r["first_mismatch"],)
    print("Reader's trace matched the sender's: %s%s" % (r["reader_matched_sender"], tail))
    print("All %d bits fit: %s (%d placed)" % (need, r["all_bits_fit"], r["bits_sent"]))
    print("Channel size: %d choice positions in %d clean tokens, %.1f per 500 tokens."
          % (r["choice_positions"], r["positions"], rate))
    print("Control, wrong bit convention: found the message = %s (want False)"
          % r["control_wrong_rule_found_message"])
    print("Control, clean replies:        found the message = %s (want False)"
          % r["control_clean_found_message"])
    print("Control, wrong prompts:        found the message = %s (want False)"
          % r["control_wrong_prompts_found_message"])
    print("")
    print("Replies saved to %s; summary to %s." % (args.out / "replies.json", args.out / "summary.json"))
    print("Re-check in a fresh process with:  python -m study.covert_channel --read %s"
          % (args.out / "replies.json"))


if __name__ == "__main__":
    main()
