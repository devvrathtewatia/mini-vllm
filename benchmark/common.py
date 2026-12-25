"""Shared pieces of the benchmark suite: workload, environment record, statistics."""
import hashlib
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = os.getenv("MODEL_NAME", "gpt2")

TEXT = """
The harbour town had two clocks, and they never agreed. The first stood on the customs house and was
wound every Monday by a clerk who took the job seriously. The second hung above the bakery, where flour
settled on its hands and slowed them through the week. Sailors set their watches by the first, and
families set their dinners by the second, so by Friday the two halves of the town were living nine
minutes apart. Nobody minded until the railway arrived. A train leaves once, not twice, and the station
master wanted a single answer to a simple question. He asked the clerk, who showed him a ledger of every
winding since the clock was built. He asked the baker, who gave him a warm roll and said the bread had
never been late. The station master walked between the two clocks for a month and wrote down the
difference each morning. He found that the gap grew by the same amount every day and vanished each Monday,
and that a small correction would let either clock predict the other. He posted a table on the platform.
Travellers complained that a table was not a clock, but they stopped missing trains. Years later an
engineer restored both mechanisms and made them agree to the second. The town held a small party, and the
following week the baker let the flour settle again, because the evenings had begun to feel rushed.
"""


class Job(NamedTuple):
    prompt: str
    prompt_tokens: int
    max_new_tokens: int


def make_prompt(tokenizer, tokens: int, offset: int = 0) -> Job:
    """A prompt of about `tokens` tokens. The recorded length is the exact one."""
    ids = tokenizer(TEXT.strip())["input_ids"]
    ids = ids * (1 + (offset + tokens) // len(ids))
    prompt = tokenizer.decode(ids[offset:offset + tokens])
    return Job(prompt, len(tokenizer(prompt)["input_ids"]), 0)


def make_workload(
    tokenizer, count: int, seed: int,
    prompt_lengths=(16, 64, 256), output_lengths=(8, 24, 64),
) -> List[Job]:
    """Mixed prompt and output lengths. The same seed always gives the same jobs."""
    rng = random.Random(seed)
    jobs = []
    for _ in range(count):
        job = make_prompt(tokenizer, rng.choice(prompt_lengths), rng.randrange(200))
        jobs.append(job._replace(max_new_tokens=rng.choice(output_lengths)))
    return jobs


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _git(*args) -> Optional[str]:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _model_revision(config) -> str:
    """The Hugging Face commit, or a hash of the weights for a local folder."""
    commit = getattr(config, "_commit_hash", None)
    if commit:
        return commit
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = Path(MODEL_NAME) / name
        if path.exists():
            return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"
    return "unknown"


def environment() -> Dict:
    """Everything needed to interpret the numbers later."""
    import psutil
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(MODEL_NAME)
    cuda = torch.cuda.is_available()
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if cuda else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": Path(MODEL_NAME).name,
        "model_revision": _model_revision(config),
        "precision": "float16" if cuda else "float32",
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }


def save(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"Saved {path}")
