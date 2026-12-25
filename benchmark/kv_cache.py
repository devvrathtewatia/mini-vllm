"""Experiment A: what does KV caching save?

Three ways to generate the same tokens for one prompt:
  recompute     run the whole sequence through the model at every step
  mini_vllm     this project's decode loop with a KV cache
  hugging_face  model.generate(), which also uses a KV cache

Usage: python -m benchmark.kv_cache --out benchmark/results/my-machine
"""
import argparse
import time
from pathlib import Path

import torch

from benchmark.common import environment, make_prompt, save
from server.model import InferenceEngine

NO_EOS = -1  # never produced, so every method generates the full token budget


def recompute(engine, prompt, new_tokens):
    ids = engine.tokenizer(prompt, return_tensors="pt")["input_ids"].to(engine.device)
    prompt_tokens = ids.shape[1]
    with torch.no_grad():
        for _ in range(new_tokens):
            logits = engine.model(input_ids=ids, use_cache=False).logits
            ids = torch.cat([ids, logits[:, -1:].argmax(-1)], dim=-1)
    return ids[0, prompt_tokens:].tolist(), {}


def mini_vllm(engine, prompt, new_tokens):
    start = time.perf_counter()
    result = engine.generate(prompt, new_tokens)
    return result.token_ids, {
        "first_token_s": result.first_token_at - start,
        "per_token_s": (result.last_token_at - result.first_token_at) / (new_tokens - 1),
    }


def hugging_face(engine, prompt, new_tokens):
    inputs = engine.tokenizer(prompt, return_tensors="pt").to(engine.device)
    with torch.no_grad():
        output = engine.model.generate(
            **inputs, max_new_tokens=new_tokens, do_sample=False, use_cache=True,
            eos_token_id=NO_EOS, pad_token_id=engine.pad_token_id,
        )
    return output[0, inputs["input_ids"].shape[1]:].tolist(), {}


METHODS = {"recompute": recompute, "mini_vllm": mini_vllm, "hugging_face": hugging_face}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("benchmark/results/latest"))
    parser.add_argument("--prompt-tokens", type=int, nargs="+", default=[16, 64, 128, 256, 512, 960])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.new_tokens < 2:
        parser.error("--new-tokens must be at least 2")

    engine = InferenceEngine()
    engine.eos_token_id = NO_EOS
    runs = []
    for tokens in args.prompt_tokens:
        job = make_prompt(engine.tokenizer, tokens)
        for method in METHODS.values():
            method(engine, job.prompt, 2)  # warm-up, not recorded
        for repeat in range(args.repeats):
            outputs = {}
            # Alternate the methods so slow drift affects all of them equally
            for name, method in METHODS.items():
                start = time.perf_counter()
                outputs[name], extra = method(engine, job.prompt, args.new_tokens)
                seconds = time.perf_counter() - start
                runs.append({"method": name, "prompt_tokens": job.prompt_tokens, "repeat": repeat,
                             "new_tokens": len(outputs[name]), "seconds": seconds, **extra})
            same = all(o == outputs["recompute"] for o in outputs.values())
            for run in runs[-len(METHODS):]:
                run["same_tokens"] = same
        print(f"{job.prompt_tokens:5d} prompt tokens: " + "  ".join(
            f"{r['method']} {r['seconds']:.2f}s" for r in runs[-len(METHODS):]) + f"  same tokens: {same}")

    save(args.out / "kv_cache.json", {"environment": environment(), "runs": runs})


if __name__ == "__main__":
    main()
