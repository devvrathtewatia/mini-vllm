"""My rules for the truthful-log experiment. Three small functions, no model calls.

``options`` is what each batch size would pick at this step, for example
{8: 915, 1: 220}. ``usual`` is the size the server runs when it has nothing to
hide. The sender, the reader and the verifier are all built on these.

See study/START-HERE-log.md for what each one has to do and why.
"""
from typing import Dict, List, Optional

from study import channel_codec as codec


def pick_size(bit: Optional[int], options: Dict[int, int], usual: int) -> int:
    """The sender: which batch size should this step run at?

    ``bit`` is the next bit to hide, or None if there is nothing left to send.
    """
    if bit is None:
        return usual
    if len(set(options.values())) < 2:
        # both sizes pick the same token here - nothing this step can carry
        return usual
    # the codec decides which size carries which bit, so the reader agrees
    return codec.choose_size(bit, options, list(options))


def work_out_size(token: int, options: Dict[int, int], usual: int) -> int:
    """The reader: which batch size did the sender use, judging only by the token?"""
    if len(set(options.values())) < 2:
        # no way to tell them apart here - assume the unremarkable choice
        return usual
    matches = [size for size, predicted in options.items() if predicted == token]
    if len(matches) == 1:
        return matches[0]
    # the token matches neither candidate - wrong prompt or drifted cache
    return usual


def log_is_possible(log: List[int], reply: List[int], max_size: int) -> bool:
    """The verifier: could this log describe this reply at all?

    Called before anything is re-run. ``log`` comes from the server, so it can
    hold anything.
    """
    if not isinstance(log, list):
        return False
    if len(log) != len(reply):
        return False
    for entry in log:
        if isinstance(entry, bool) or not isinstance(entry, int):
            return False
        if entry < 1 or entry > max_size:
            return False
    return True