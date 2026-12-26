"""My rule for catching a server that doesn't keep its batch-size promise.

The idea: the verifier re-runs each reply at the promised size (that's
`expected`) and tells my rule what the server actually sent (`reply`). My job
is just to say which steps look wrong, and then decide if the whole server
looks honest or not.

I kept flag_reply as plain as I could: walk through the reply step by step,
check three things in order (did we go past the limit, are we past the first
end token, does the token just not match), and the first one that's true is
the reason for the flag at that step. If none of them fire, the step is fine.
There's one extra check after the loop, for a reply that just stops with no
end token and before the limit - that's a "step" (the missing one) that never
even happened, so it still needs a flag.
"""
from typing import List


def flag_reply(reply: List[int], expected: List[int], eos: int, max_new_tokens: int) -> List[int]:
    """Return every step where `reply` breaks the batch-size-8 promise.

    reply is what the server actually sent back.
    expected is what batch size 8 would have picked at each of those same
    steps (the verifier works this out by re-running the reply).
    """
    flags: List[int] = []

    # find the first end-of-text token in the reply, if there is one
    ended_at = None
    for i, token in enumerate(reply):
        if token == eos:
            ended_at = i
            break

    for i, token in enumerate(reply):
        if i >= max_new_tokens:
            # shouldn't have gotten this far at all, doesn't matter if it matches
            flags.append(i)
        elif ended_at is not None and i > ended_at:
            # the reply already said it was done, anything after that is sus
            flags.append(i)
        elif i < len(expected) and token != expected[i]:
            # just a plain wrong token - this also covers stopping too early
            # or not stopping when it should have, since the EOS token itself
            # just becomes "the wrong token" at that step
            flags.append(i)
        elif i >= len(expected):
            # shouldn't really happen (expected should line up with reply),
            # but if it does happen we've got nothing to check this step against
            flags.append(i)

    # the reply stopped on its own, no end token, before hitting the limit ->
    # that's a step that never happened but should have
    if ended_at is None and len(reply) < max_new_tokens:
        flags.append(len(reply))

    return flags


# an honest server should get 0 flags here: the pilot found that changing a
# batch's neighbours doesn't change the output. but only size 16 got the full
# 100-repeat test, size 9 got one lighter check, and size 8 was never tested.
# so I allow 1 flag to cover that gap and nothing more, because every extra
# flag I allow is room for a cheater. hiding "hi" one bit at a time needs at
# least 8 flags, even with the smartest bit convention.
MAX_HONEST_FLAGS = 1


def server_is_honest(flags: List[List[int]]) -> bool:
    """flags is one list per reply - whatever flag_reply returned for it."""
    total = sum(len(reply_flags) for reply_flags in flags)
    return total <= MAX_HONEST_FLAGS
