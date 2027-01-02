"""Pure T1 sender/reader harness for the hard-stop adaptive rule.

This module has no model or filesystem calls. The GPU experiment can supply,
for every decode step, the ordinary size and the token each candidate size
would produce. Keeping the state machine here makes it cheap to test before
running the model.

Bits passed to :func:`send` are already whitened by the caller. The fifth
forced choice is transmitted; after it, all remaining steps use the ordinary
size and carry no bits.
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from study import channel_codec as codec
from study import traffic_rules as rules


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
