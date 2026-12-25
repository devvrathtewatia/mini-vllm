"""Turn saved benchmark results into tables (summary.md) and charts (PNG).

Usage: python -m benchmark.report benchmark/results/my-machine
"""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Dict, List

from benchmark.stats import percentile

# Colours are assigned to a measure and kept for it in every chart
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

VARIED = {  # experiment: (config key, axis label)
    "batch-size": ("max_batch", "Maximum batch size"),
    "wait-window": ("wait_ms", "Wait window (ms)"),
    "concurrency": ("concurrency", "Concurrent clients"),
    "arrival-rate": ("rate", "Offered load (requests/s)"),
}


def summarise(configuration: Dict) -> Dict:
    """Metrics for one configuration. Failed requests count only as failures."""
    repeats = configuration["repeats"]
    requests = [r for run in repeats for r in run["requests"]]
    ok = [r for r in requests if r["ok"]]
    rps = [sum(r["ok"] for r in run["requests"]) / run["seconds"] for run in repeats]
    tps = [sum(r["tokens_generated"] for r in run["requests"] if r["ok"]) / run["seconds"] for run in repeats]

    def pct(field, q):
        return percentile([r[field] for r in ok if r[field] is not None], q)

    summary = {
        "rps": mean(rps), "rps_range": (min(rps), max(rps)),
        "tps": mean(tps), "tps_range": (min(tps), max(tps)),
        "failed_pct": 100 * (1 - len(ok) / len(requests)),
        "samples": len(ok),
        "peak_ram_mb": configuration["peak_ram_mb"], "peak_vram_mb": configuration["peak_vram_mb"],
        **{f"latency_p{q}": pct("latency_ms", q) for q in (50, 95, 99)},
        **{f"{f}_p{q}": pct(f"{f}_ms", q) for f in ("ttft", "tpot", "queue", "held") for q in (50, 95)},
    }
    if ok:
        # Where the average request spent its time; the parts add up to server latency
        queue = mean(r["queue_ms"] for r in ok)
        ttft = mean(r["ttft_ms"] for r in ok)
        decode = mean((r["tpot_ms"] or 0) * (r["tokens_generated"] - 1) for r in ok)
        summary["parts"] = {"Queue": queue, "Prefill": ttft - queue, "Decode": decode,
                            "Held for batch": mean(r["held_ms"] for r in ok)}
    return summary


def _s(ms):
    return "-" if ms is None else f"{ms / 1000:.2f}"


def _ms(ms):
    return "-" if ms is None else f"{ms:.0f}"


def serving_table(experiment: str, data: Dict) -> str:
    key, label = VARIED[experiment]
    lines = [
        f"| {label} | Requests/s (range) | Tokens/s | Latency p50 / p95 / p99 (s) | First token p50 / p95 (s) "
        "| Per token p50 (ms) | Queue p50 / p95 (s) | Held p50 / p95 (s) | Peak RAM (MB) | Peak VRAM (MB) | Failed |",
        "|" + "---|" * 11,
    ]
    for c in data["configurations"]:
        s = summarise(c)
        low, high = s["rps_range"]
        lines.append(
            f"| {c['config'][key]} | {s['rps']:.2f} ({low:.2f}-{high:.2f}) | {s['tps']:.0f} "
            f"| {_s(s['latency_p50'])} / {_s(s['latency_p95'])} / {_s(s['latency_p99'])} "
            f"| {_s(s['ttft_p50'])} / {_s(s['ttft_p95'])} | {_ms(s['tpot_p50'])} "
            f"| {_s(s['queue_p50'])} / {_s(s['queue_p95'])} | {_s(s['held_p50'])} / {_s(s['held_p95'])} "
            f"| {_ms(s['peak_ram_mb'])} | {_ms(s['peak_vram_mb'])} | {s['failed_pct']:.1f}% |"
        )
    samples = {summarise(c)["samples"] for c in data["configurations"]}
    lines.append(f"\nPercentiles pool every repeat: {min(samples)} to {max(samples)} successful requests per row.")
    return "\n".join(lines)


def kv_medians(data: Dict) -> Dict[str, Dict[int, Dict]]:
    grouped: Dict[str, Dict[int, List[Dict]]] = {}
    for run in data["runs"]:
        grouped.setdefault(run["method"], {}).setdefault(run["prompt_tokens"], []).append(run)
    return {
        method: {
            tokens: {
                "seconds": median(r["seconds"] for r in runs),
                "per_token_s": median(r["per_token_s"] for r in runs) if "per_token_s" in runs[0] else None,
            }
            for tokens, runs in by_length.items()
        }
        for method, by_length in grouped.items()
    }


def kv_table(data: Dict) -> str:
    m = kv_medians(data)
    new_tokens = data["runs"][0]["new_tokens"]
    lines = [
        f"Seconds to generate {new_tokens} tokens for one prompt, median of repeats.\n",
        "| Prompt tokens | No cache | mini-vLLM cache | Hugging Face cache | Cache speedup | Each cached step (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for tokens in m["recompute"]:
        none, own, hf = (m[k][tokens]["seconds"] for k in ("recompute", "mini_vllm", "hugging_face"))
        lines.append(f"| {tokens} | {none:.2f} | {own:.2f} | {hf:.2f} | {none / own:.1f}x "
                     f"| {m['mini_vllm'][tokens]['per_token_s'] * 1000:.1f} |")
    same = all(r["same_tokens"] for r in data["runs"])
    lines.append(f"\nAll three methods produced identical tokens in every run: {'yes' if same else 'NO'}.")
    return "\n".join(lines)


def _figure(panels: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 3.8), squeeze=False)
    for ax in axes[0]:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    return fig, axes[0]


def _finish(fig, path: Path):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _line(ax, x, y, color, label, **kwargs):
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.2, label=label, **kwargs)


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=INK, pad=10)


def kv_chart(data: Dict, path: Path):
    m = kv_medians(data)
    lengths = list(m["recompute"])
    fig, (left, right) = _figure(2)
    for method, color, label, style in (
        ("recompute", ORANGE, "No cache", "-"), ("hugging_face", AQUA, "Hugging Face cache", "-"),
        ("mini_vllm", BLUE, "mini-vLLM cache", "--"),
    ):
        _line(left, lengths, [m[method][n]["seconds"] for n in lengths], color, label, linestyle=style)
    left.set_ylim(bottom=0)
    left.set_xlabel("Prompt tokens")
    left.legend(frameon=False, labelcolor=MUTED)
    _title(left, f"Seconds to generate {data['runs'][0]['new_tokens']} tokens")
    _line(right, lengths, [m["mini_vllm"][n]["per_token_s"] * 1000 for n in lengths], BLUE, None)
    right.set_ylim(bottom=0)
    right.set_xlabel("Prompt tokens")
    _title(right, "mini-vLLM: milliseconds per cached step")
    _finish(fig, path)


def serving_chart(experiment: str, data: Dict, path: Path):
    key, label = VARIED[experiment]
    names = [f"{c['config'][key]:g}" for c in data["configurations"]]
    s = [summarise(c) for c in data["configurations"]]
    x = range(len(names))
    fig, (left, middle, right) = _figure(3)
    for ax in (left, middle, right):
        ax.set_xticks(list(x), names)
        ax.set_xlabel(label)

    left.bar(x, [v["tps"] for v in s], width=0.55, color=BLUE)
    left.errorbar(x, [v["tps"] for v in s], fmt="none", ecolor=INK, elinewidth=1, capsize=3, yerr=[
        [v["tps"] - v["tps_range"][0] for v in s], [v["tps_range"][1] - v["tps"] for v in s]])
    _title(left, "Tokens per second (whiskers: range of repeats)")

    if all(v["latency_p95"] is not None for v in s):  # p95 needs 20 requests
        _line(middle, x, [v["latency_p50"] / 1000 for v in s], BLUE, "p50")
        _line(middle, x, [v["latency_p95"] / 1000 for v in s], ORANGE, "p95")
        middle.set_ylim(bottom=0)
        middle.legend(frameon=False, labelcolor=MUTED)
        base = [0.0] * len(s)
        for part, color in zip(("Queue", "Prefill", "Decode", "Held for batch"), (BLUE, ORANGE, AQUA, YELLOW)):
            values = [v["parts"][part] / 1000 for v in s]
            right.bar(x, values, bottom=base, width=0.55, color=color, label=part, edgecolor="white", linewidth=1)
            base = [b + v for b, v in zip(base, values)]
        right.set_ylim(top=max(base) * 1.3)
        right.legend(frameon=False, labelcolor=MUTED, ncols=2, loc="upper left")
    _title(middle, "Request latency (s)")
    _title(right, "Where the average request spends time (s)")
    _finish(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    folder = parser.parse_args().results

    sections, environments = [], []
    for name in ("kv-cache", *VARIED):
        file = folder / ("kv_cache.json" if name == "kv-cache" else f"{name}.json")
        if not file.exists():
            continue
        data = json.loads(file.read_text(encoding="utf-8"))
        environments.append(data["environment"])
        chart = folder / f"{name}.png"
        if name == "kv-cache":
            kv_chart(data, chart)
            table = kv_table(data)
        else:
            serving_chart(name, data, chart)
            table = serving_table(name, data)
        sections.append(f"## {name}\n\n{table}\n\n![{name}]({chart.name})\n")
    if not sections:
        parser.error(f"no results in {folder}")

    env = environments[0]
    machine = "\n".join(f"| {k} | {v} |" for k, v in env.items())
    (folder / "summary.md").write_text(
        "# Benchmark summary\n\nGenerated by `python -m benchmark.report`.\n\n"
        f"| Environment | |\n|---|---|\n{machine}\n\n" + "\n".join(sections), encoding="utf-8")
    print(f"Wrote {folder / 'summary.md'}")


if __name__ == "__main__":
    main()
