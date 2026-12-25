"""What shape a batch had, and how to run one request again under that shape."""
from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class BatchRecord:
    """The facts about a batch that can change a request's rounding."""

    batch_size: int      # rows in the batch, counting rows that finish early
    padded_length: int   # length of the longest prompt, in tokens
    has_padding: bool    # True if at least one row is shorter than padded_length


def replay(
    engine,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    record: BatchRecord,
    row: int,
) -> List[int]:
    """Run one prompt again in a batch of the recorded shape, and return its tokens.

    The other rows are filler: the verifier knows the shape, not the other prompts.
    Raises ValueError if the prompt and row could not have been part of this record.
    """
    _check_possible(engine, len(prompt_ids), record, row)

    width = record.padded_length
    full = [engine.pad_token_id] * width
    rows = [full] * record.batch_size
    rows[row] = list(prompt_ids)
    if record.has_padding and len(prompt_ids) == width:
        # The real prompt fills the width, so a filler row has to be the short one
        short = 1 if row == 0 else 0
        rows[short] = full[:1]

    # A filler row needs only one token. A finished row stays in the batch,
    # so the shape holds until the real row is done.
    limits = [1] * record.batch_size
    limits[row] = max_new_tokens
    return engine.generate_from_ids(rows, limits)[row].token_ids


def _check_possible(engine, prompt_length: int, record: BatchRecord, row: int) -> None:
    """Raise ValueError if no real batch could match these facts."""
    if not 0 <= row < record.batch_size:
        raise ValueError(f"row {row} is not in a batch of {record.batch_size}")
    # Checked before any filler is built: the longest prompt needs room for a token
    if record.padded_length >= engine.max_context:
        raise ValueError("padded_length leaves no room in the model's context")
    if prompt_length > record.padded_length:
        raise ValueError("the prompt is longer than the batch was wide")
    if prompt_length < record.padded_length and not record.has_padding:
        raise ValueError("a prompt shorter than the batch means there was padding")
    if record.has_padding and record.batch_size == 1:
        raise ValueError("a row on its own is never padded")
    if record.has_padding and record.padded_length < 2:
        raise ValueError("a shorter row would have to be empty")
