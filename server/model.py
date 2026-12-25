import os
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .batch_record import BatchRecord
from .kv_cache import KVCache

MODEL_NAME = os.getenv("MODEL_NAME", "gpt2")

class InvalidRequestError(ValueError):
    """The request can never succeed, whatever else is in its batch."""


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]  # every generated token, including a final EOS
    prompt_tokens: int
    finish_reason: str    # "stop" (EOS) or "length" (token limit)
    first_token_at: float  # time.perf_counter() readings
    last_token_at: float
    row: int = 0          # this request's row in its batch
    record: Optional[BatchRecord] = None  # the shape of that batch


class InferenceEngine:
    def __init__(self, model_name: str = MODEL_NAME, device: Optional[str] = None):
        self.model_name = model_name
        print(f"Loading tokenizer for {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Ensure padding token is set for batching
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Pad on the left so every prompt ends in the last column
        self.tokenizer.padding_side = "left"
            
        print(f"Loading model {self.model_name}...")
        # Use GPU if available
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        if self.device == "cpu":
            self.model.to(self.device)
            
        self.model.eval()
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id
        self.max_context = self.model.config.max_position_embeddings
        print(f"Model loaded and ready on {self.device}!")

    def validate(self, prompt: str, max_new_tokens: int) -> None:
        """Raise InvalidRequestError if this request could not run on its own.

        Checked before a request joins a batch, so one bad request cannot
        fail the other requests that share its batch.
        """
        self._check_lengths(len(self.tokenizer(prompt)["input_ids"]), max_new_tokens)

    def _check_lengths(self, prompt_tokens: int, max_new_tokens: int) -> None:
        """The rules of validate, shared by text and token-ID requests."""
        if max_new_tokens < 1:
            raise InvalidRequestError("max_new_tokens must be at least 1")
        if prompt_tokens == 0:
            raise InvalidRequestError("prompt must contain at least one token")
        if prompt_tokens + max_new_tokens > self.max_context:
            raise InvalidRequestError(
                f"prompt ({prompt_tokens} tokens) plus max_new_tokens ({max_new_tokens}) "
                f"exceeds the model's context length of {self.max_context}"
            )

    def generate(self, prompt: str, max_new_tokens: int = 50) -> GenerationResult:
        """Generate for a single prompt: a batch of one."""
        return self.generate_batch([prompt], max_new_tokens)[0]

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: Union[int, Sequence[int]] = 50,
    ) -> List[GenerationResult]:
        """Greedy decoding for a batch of prompts using KV caching.

        max_new_tokens is one limit for every prompt, or one limit per prompt.
        Each sequence stops at its own limit or at its own EOS token.
        """
        if not prompts:
            return []
        if isinstance(max_new_tokens, int):
            limits = [max_new_tokens] * len(prompts)
        else:
            limits = list(max_new_tokens)
        return self.generate_from_ids(self.tokenizer(prompts)["input_ids"], limits)

    def generate_from_ids(
        self,
        rows: Sequence[Sequence[int]],
        limits: Sequence[int],
    ) -> List[GenerationResult]:
        """generate_batch for prompts that are already token IDs, one limit per row."""
        if not rows:
            return []
        if len(limits) != len(rows):
            raise ValueError("max_new_tokens must have one entry per prompt")
        for row, limit in zip(rows, limits):
            self._check_lengths(len(row), limit)

        # Pad on the left so every prompt ends in the last column
        prompt_tokens = [len(row) for row in rows]
        width = max(prompt_tokens)
        input_ids = torch.tensor(
            [[self.pad_token_id] * (width - len(row)) + list(row) for row in rows],
            device=self.device,
        )
        attention_mask = torch.tensor(
            [[0] * (width - n) + [1] * n for n in prompt_tokens],
            device=self.device,
        )
        batch_size = len(rows)
        record = BatchRecord(
            batch_size=batch_size,
            padded_length=width,
            has_padding=min(prompt_tokens) < width,
        )

        # Positions start at 0 on each prompt's first real token, not on padding
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)

        cache = KVCache()
        generated: List[List[int]] = [[] for _ in range(batch_size)]
        finish_reasons: List[Optional[str]] = [None] * batch_size
        first_token_at = None
        last_token_at = [0.0] * batch_size

        with torch.no_grad():
            while True:
                # Prefill sends whole prompts; decode sends one token per sequence
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=cache.get(),
                    use_cache=True,
                )
                cache.update(outputs.past_key_values)
                next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1).tolist()
                now = time.perf_counter()  # after .tolist(), which waits for the GPU
                if first_token_at is None:
                    first_token_at = now

                for i, token in enumerate(next_tokens):
                    if finish_reasons[i] is not None:
                        # Finished rows are only filler until the batch ends
                        next_tokens[i] = self.pad_token_id
                        continue
                    generated[i].append(token)
                    last_token_at[i] = now
                    if token == self.eos_token_id:
                        finish_reasons[i] = "stop"
                    elif len(generated[i]) >= limits[i]:
                        finish_reasons[i] = "length"

                if all(reason is not None for reason in finish_reasons):
                    break

                input_ids = torch.tensor(next_tokens, device=self.device).unsqueeze(-1)
                attention_mask = torch.cat(
                    [attention_mask, attention_mask.new_ones((batch_size, 1))], dim=-1
                )
                # The clamp only affects finished rows, whose filler tokens would
                # otherwise run past the model's last position
                position_ids = (position_ids[:, -1:] + 1).clamp(max=self.max_context - 1)

        results = []
        for i, (tokens, reason, n_prompt) in enumerate(
            zip(generated, finish_reasons, prompt_tokens)
        ):
            visible = tokens[:-1] if reason == "stop" else tokens
            results.append(GenerationResult(
                text=self.tokenizer.decode(visible, skip_special_tokens=True),
                token_ids=tokens,
                prompt_tokens=n_prompt,
                finish_reason=reason,
                first_token_at=first_token_at,
                last_token_at=last_token_at[i],
                row=i,
                record=record,
            ))
        return results


engine = None

def get_engine():
    global engine
    if engine is None:
        engine = InferenceEngine()
    return engine
