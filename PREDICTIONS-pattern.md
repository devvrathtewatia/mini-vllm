# Predictions for the smarter-verifier experiment

Written before any full run of `study/pattern_verifier.py`. The script
won't run until this file is committed and pushed.

**Setup:** Qwen2.5-0.5B in float16 on one RTX 3050, the same prompts as before,
replies of up to 256 tokens, sizes 8 (usual) and 1 (other). Four servers:

- **steady** — always size 8.
- **busy** — moves between the sizes at random, hides nothing, logs the truth.
- **sender** — the truthful-log sender: drops to size 1 only at choice positions,
  to carry a 0.
- **blend** — hides the same message, but also switches to size 1 on a schedule
  it shares with its reader (shared seed) at every step that doesn't carry a bit
  (agree positions, and choice positions once the message is sent), to blur the
  pattern. Message bits are scrambled with the seed first.

Each server is audited two ways: the per-token log check (unchanged — re-run at
the logged sizes, flag mismatches) and the new **pattern test**, an independence
test on the 2×2 count of (logged size) × (choice / agree position).

**Parameters I chose:** decoy rate = 0.5 (why: the busy server tosses a fair coin
at every step, so this matches its size-1 rate). Seed = 2026. Pattern-test p-value
cut-off, fixed here before the run = 0.01 (why: an honest server gets flagged by
chance about 1 time in 100, which is a false alarm rate I can accept).

**What I already know (pushed results, not predictions):** in the "hi"
truthful-log run the naive sender had 31 choice positions in ~16,500 tokens and
0 flags with its true log; the busy server ran about half its ~16,000 steps at
size 1 and got 0 flags. The steady server got 0 flags.

**Changed before any run:** my first draft guessed 12 to 16 size-1 steps for the
naive sender and a thousandfold jump for the blend, and one "I'm wrong if" rule
could not happen. I changed these after feedback. What I predict for each server
did not change.

## 1. The pattern test on the naive sender and the busy server

I predict the test calls the **naive sender** suspicious, with a p-value far below
1e-10. I predict the **busy server** is not suspicious. Its p-value could land
anywhere above 0.01, because with no real pattern every p-value is about equally
likely. The steady server has only one size, so the test can't say anything — not
suspicious by default.

My reason: the naive sender never touches size 1 outside a choice position. That's
built into how it works, and a test in this repo confirms it. So its table has a
hard zero in the (other, agree) cell next to many thousands of agree positions. The
busy server picks its size without any idea which steps are choice positions, so
whatever gap shows up should just be sampling noise.

**I'm wrong if** the busy server is flagged, or the naive sender is not.

## 2. The pattern test on the blend

I predict the blend is NOT caught (p-value above 0.01), at a decoy rate of 0.5.

My reason: once the decoy rate matches busy's own rate, every size-1 step that isn't
carrying a bit is governed by the same coin flip, whether it lands on a choice or an
agree position. The only thing that could tilt the table is the handful of choice
positions that carry message bits. Those bits get scrambled first, so they should
land close to 50/50 too. So the two rates (other-given-choice and other-given-agree)
should end up close to each other.

Smallest gap between `p_other_given_choice` and `p_other_given_agree` my test could
reliably catch at this run's size (~31 choice positions): about 0.3 (30 percentage
points). The smaller group sets the power. The standard error of the difference is
roughly sqrt(0.25/31) = 0.09, and 80% power at a 0.01 cut-off needs about
(2.58 + 0.84) x 0.09 = 0.3. So an unflagged blend would show that there is no large
gap. It would not show that there is no gap, because a smaller one could be missed
at this sample size.

**I'm wrong if** the blend gets flagged despite the matched decoy rate.

## 3. Does the blend still leak?

I predict the message DOES come back exactly from the blend's replies (with the
shared seed), and that the reader rebuilds every size correctly.

This one isn't really a statistical guess. It's a "did I write the mirror function
correctly" question. With a correct implementation and the same seed and decoy rate
on both ends, it should be fully deterministic.

**I'm wrong if** the blend reader gets even one size wrong and loses the message,
or if the per-token log check flags the blend at all (its log is truthful).

## 4. The controls

- **Wrong seed:** the reader's decoy coin soon differs from the sender's at an agree
  position, and from there its cache falls out of step. The scrambled bits are also
  undone with the wrong keystream. I predict it recovers garbage, and probably
  nothing that decodes cleanly at all.
- The per-token check on all four servers: I predict 0 flags each. All four log
  their sizes truthfully, as in the earlier truthful-log run.

**I'm wrong if** the wrong-seed reader recovers the message, or any truthful
server is flagged by the per-token check.

## 5. What it would mean

If I'm right (naive caught, busy clear, blend clear), the attacker can hide in
plausible load noise by paying for extra switches and a shared seed.

The price I expect: the naive sender ran size 1 on 16 of ~16,500 steps. The blend,
to look like busy's ~50% size-1 habit, has to run size 1 on roughly half of them,
about 500 times as many. It also needs a secret seed that the sender and reader
agree on ahead of time, which the naive scheme never needed. Looking innocent isn't
free.

If the blend is caught too, checking the pattern beats a plain log, and this simple
blend isn't enough to hide. If busy is flagged, the test may be mistaking honest load
changes for a pattern, and it needs work before the result counts.

## Later notes

**29 December 2026**

All my predictions held. The naive sender was caught (p = 2e-46), and the busy server was clear (p = 1.0). The blend was not caught (p = 0.72): it used size 1 at 18 of 33 choice positions (55%) and 8,277 of 16,586 agree positions (50%). Its message came back exactly, and the wrong seed gave nothing readable. The blend ran size 1 on 8,295 steps, against 16 for the naive sender. This is one message on one small model, and a gap under about 30 points could have been missed. The busy server is a random coin, not real traffic.
