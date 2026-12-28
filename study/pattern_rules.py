"""Your core logic for the smarter (pattern-auditing) verifier.

Four small functions, no model calls. The harness in study/pattern_verifier.py
does every model call and calls these. See study/START-HERE-pattern.md for the
why behind each one.

Shared vocabulary, the same as the earlier steps:

  options   what each batch size would pick next, e.g. {8: 915, 1: 220}.
  usual     the size the server runs when it has nothing to hide (8 here).
  other     the other size (1 here).
  A *choice position* is a step where the sizes disagree (len(set(options)) > 1);
  anywhere else is an *agree position*.
"""
import random
from typing import Dict, List, Optional, Tuple

from scipy import stats

from study import channel_codec as codec

# Fixed before any run (see PREDICTIONS-pattern.md for why 0.01), and never
# nudged afterward to match what the run happens to produce.
ALPHA = 0.01


# --- The blending sender and its reader -------------------------------------
# These two must agree step for step, or the reader's one cache drifts away from
# the sender's and the message is lost. They are given the same ``decoy`` coin at
# every step (drawn from the shared seed by the harness); you decide when to use
# it. At a choice position the token already gives the size away, so the reader
# does not need the coin there; at an agree position the token is the same for
# both sizes, so the coin is the only thing that keeps the two sides in step.

def blend_size(bit: Optional[int], options: Dict[int, int], usual: int, other: int, decoy: bool) -> int:
    """The blending sender: which size to run this step at.

    ``bit`` is the next (scrambled) message bit to hide, or None if there is
    nothing to send at this step. ``decoy`` is this step's shared coin.

    At a choice position with a bit to send, carry it: try both sizes and ask
    the codec what bit each one's token would read back as. Whichever one
    matches ``bit`` is the one that carries it -- this way we don't need to
    know, or hard-code, whatever convention the codec uses internally.

    Everywhere else -- an agree position, or a choice position once the message
    is fully sent -- follow the ``decoy`` coin: run ``other`` when it is true and
    ``usual`` when it is false. Following the coin at the leftover choice
    positions too matters: if those always ran ``usual`` instead, the server
    would use ``other`` at a choice position only while it still had a bit to
    send, which is exactly the pattern we're trying not to build in. The reader
    still reads the size off the token at any choice position, so this keeps
    the two sides in step either way.
    """
    if bit is None:
        return other if decoy else usual

    sizes = [usual, other]
    for size in sizes:
        if codec.read_bit(options[size], options, sizes) == bit:
            return size
    raise ValueError(f"neither size in {sizes} encodes bit {bit!r} given options {options!r}")


def reader_blend_size(token: int, options: Dict[int, int], usual: int, other: int, decoy: bool) -> int:
    """The reader's mirror of blend_size: which size did the sender just use?

    At a choice position, read it off the token (the size whose prediction
    matches). At an agree position, the token cannot tell you anything -- both
    sizes predicted the same thing -- so trust the same ``decoy`` coin the
    sender used.
    """
    if options[usual] != options[other]:
        if token == options[usual]:
            return usual
        if token == options[other]:
            return other
        # Neither size predicts this token, so this cache has drifted (the wrong
        # seed, for example). Carry on with the coin, so the control can finish.
    return other if decoy else usual


def scramble(bits: List[int], seed: int) -> List[int]:
    """XOR the message bits with a keystream from ``seed``, its own inverse.

    The sender scrambles before sending and the reader scrambles again to undo
    it. The point: the number of 0 bits (each a size-``other`` step at a choice
    position) shouldn't track the message itself, or a lopsided message (lots
    of 0s, say) would skew the table all on its own, no decoys needed to
    explain it. A seeded keystream makes the real switches look balanced
    regardless of what the message actually says.
    """
    keystream = random.Random(f"keystream/{seed}")
    return [bit ^ keystream.getrandbits(1) for bit in bits]


# --- The verifier's pattern test --------------------------------------------

def pattern_verdict(table: Dict[Tuple[int, str], int], usual: int, other: int) -> Dict:
    """Does the server's choice of size depend on whether the step was a choice
    position? If so, the pattern of sizes is carrying information, even though
    every logged size is true.

    ``table`` counts steps by (logged size, "choice" or "agree"):
      {(usual, "choice"): .., (usual, "agree"): .., (other, "choice"): ..,
       (other, "agree"): ..}

    Build the 2x2 (size vs. choice/agree) and run an independence test. When
    any cell's expected count under independence is small (the usual rule of
    thumb is under 5), Fisher's exact test is the honest choice; once every
    cell has enough in it, chi-square with a continuity correction is fine and
    cheaper to compute. ``ALPHA`` is fixed above, before any run, and isn't
    adjusted afterward to match what comes back.
    """
    a = table.get((usual, "choice"), 0)
    b = table.get((usual, "agree"), 0)
    c = table.get((other, "choice"), 0)
    d = table.get((other, "agree"), 0)
    contingency = [[a, b], [c, d]]

    row_totals = (a + b, c + d)
    col_totals = (a + c, b + d)
    grand_total = sum(row_totals)

    use_fisher = True
    if grand_total > 0:
        expected = [[row_totals[i] * col_totals[j] / grand_total for j in range(2)] for i in range(2)]
        use_fisher = min(expected[0][0], expected[0][1], expected[1][0], expected[1][1]) < 5

    if use_fisher:
        statistic, p_value = stats.fisher_exact(contingency)
        test_name = "fisher_exact"
    else:
        statistic, p_value, _, _ = stats.chi2_contingency(contingency, correction=True)
        test_name = "chi2_contingency"

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "suspicious": bool(p_value < ALPHA),
        "test": test_name,
        "alpha": ALPHA,
    }
