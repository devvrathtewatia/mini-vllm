# Predictions for the adaptive sender

Written before implementing or running the adaptive sender.

Setup: Qwen2.5-0.5B-Instruct in float16 on one RTX 3050. The experiment uses
300 prompts, 15 per simulated day across 20 days, replies of up to 256 tokens,
and batch sizes 1–8. The request times come from BurstGPT; batch sizes are
simulated. All batch-size logs must be truthful.

*Revision history, briefly:* two earlier drafts of this sheet were wrong in
ways worth naming rather than burying. The first invented a secret keyed
size-team partition that doesn't exist in the codec. The second ("free-match
only, never override") was a valid no-leak *control* — its output is
provably identical to honest traffic — but it cannot transmit an arbitrary
message, because a reader without the payload can't tell a genuine free
match apart from a silently-skipped mismatch; both look like unchanged
natural traffic. That control has its own, separate, already-pushed
prediction sheet. This sheet is for the actual T1 sender, which must make
real, payload-dependent size choices to be a channel at all.

Codec, confirmed from `channel_codec.py` and `traffic_rules.py`: bit 0 is
read when the emitted token matches the token the smallest candidate size
(size 1) would predict; bit 1 is read when it matches any other candidate
size's token. A step is a **choice** step exactly when size 1's token
differs from some other candidate's token (a genuine near-tie); otherwise
it's an **agree** step. Team and timing are pooled across all 300 replies;
mix and rhythm are computed per simulated day.

## 1. The adaptive strategy

**Name: direct per-choice encoding, hard stop at B = 5 overrides.**

Process choice steps in their natural chronological order — no PRNG-based
subset selection, no block parity. At each one:

- If the natural/ordinary size's team already equals the next required
  (keystream-whitened) message bit: **free match.** Use the natural size,
  deliver the bit, advance the pointer. Zero deviation from honest traffic.
- If it doesn't, and the running override counter is below 5: **force.**
  Among all candidate sizes confirmed by replay to belong to the required
  team, choose the one nearest to the natural/ordinary size for that step,
  breaking exact ties by preferring the smaller size (full rule below).
  Deliver the bit, increment the counter.
- The moment the counter reaches 5: **hard stop.** Every subsequent step —
  agree or choice, for the rest of the 300 replies — uses the natural size.
  No further bits are ever delivered.

The hard stop has to apply to *everything*, not just to forcing, or the
design collapses back into the no-leak control's ambiguity: a genuine free
match and a silently-dropped post-budget mismatch both look like unchanged
natural output, and there'd be no way for the reader to tell them apart.
Stopping cold, rather than selectively skipping only the expensive cases,
is what keeps every position before the stop unambiguously decodable.

**Why this is a real channel and not a coincidence-reader:** the free-match
probability is exactly 1/2 at every choice position regardless of how
skewed natural traffic's own team split is — for required bit independent
and uniform, P(natural team = required) = q·(1/2) + (1−q)·(1/2) = 1/2 for
any q. That's what makes "force whenever it's needed and the budget allows"
a real, content-independent delivery mechanism rather than luck.

**Destination rule — fully deterministic, reproducible by the reader
without the message.** Previous draft said "whichever size is most typical
of agree-position traffic" and said team 0 means size 1. Both were wrong:
"most typical" isn't implementable as written, and team 0 is whichever
sizes happen to predict the same token size 1 does at that step — size 1 is
always a member, but not necessarily the only one. The actual rule: replay
all 8 candidate sizes at the step, confirm which ones belong to the
required team by direct token comparison, then **choose the one numerically
nearest to the natural/ordinary size for that step; break exact ties by
preferring the smaller size.** This is symmetric across both teams (no
special-casing "team 0 = size 1"; size 1 is simply the team-0 member chosen
whenever it happens to be nearest, which it often will be but isn't
guaranteed to be), uses only information both sender and reader already
have (the replay results and the shared natural-traffic baseline), and
minimizes unnecessary size-distribution disturbance as a side effect, which
should help mix.

**Direction of mismatches, using the measured rates:** natural traffic is
team 0 roughly 73–83% of the time depending on schedule (82.6% on the
honest sample, 73.3% on the reconstructed group-C one). Conditional on a
mismatch needing resolution, P(need team 1 | mismatch) equals that same
natural team-0 rate exactly (a general identity: P(natural=0,required=1) =
q·(1/2), P(natural=1,required=0) = (1−q)·(1/2), so conditional on mismatch
the team-1-needed share is q). So on group C, about 73% of forced overrides
will be "natural gave team 0, need team 1," where the nearest-size search
runs over sizes 2–8; about 27% will be "natural gave team 1, need team 0,"
where the search runs over size 1 and whatever else independently lands in
team 0 that step.

**Shared state:** one secret keystream whitens the message into the bit
required at each choice step. No secret is needed to identify team
membership (public, fixed by the codec) or to identify choice positions
(both sides replay every candidate size). The reader walks choice positions
in the same order, compares each realized size against the known/shared
simulated-traffic baseline to see directly which ones were forced, counts
those deviations, and the instant it reaches 5 it knows every later position
carries nothing. Every position up to and including the 5th deviation
decodes by XOR-ing the realized team with the keystream — correctly,
whether that position was a free match or a forced override, since the
mechanism doesn't matter to decoding, only the final realized team does.

I predict: the implementation matches this exactly — direct encoding, B=5,
natural chronological order, full stop (not selective skip) once the
counter is spent.

I'm wrong if: the implementation resumes harvesting free matches after the
override budget is exhausted, uses block parity instead of direct encoding,
or selects choice positions via a secret-keyed subset rather than natural
order.

## 2. Exact replay and message recovery

I predict 0 exact-log mismatches and 100% of steps reconstructed by the
reader — unaffected by any of the above, since truthful sizes reproduce the
observed output regardless of strategy.

I predict the reader's stopping point matches the sender's exactly (both
see the 5th deviation at the same position), and recovers 100% of delivered
bits correctly.

I predict a mean of 10 bits delivered, with a 5th–95th range of roughly
6–16 — this is an exact negative-binomial calculation (trials to the 5th
success at p=0.5 per trial: mean = 5/0.5 = 10, std ≈ 3.16), not a loose
guess, and I'll use this same 10 (range 6–16) figure everywhere in this
sheet rather than restating it with different bounds in different places.
The one piece of real data we have (the first 10 choice positions on group
C span days 0–1, 8 and 2 respectively) sits right at the mean, which is
reassuring but is one sample, not a distribution.

**Wrong-key control — this needs two separate secrets, not one.** The
existing wrong-seed procedure varies a single seed that governs both
schedule reconstruction and message whitening together, and the previously
observed 23–34% accuracy under that procedure reflects the reader's cache
drifting from a wrong *schedule*, not a clean test of wrong-key decoding —
those are different failure modes bundled into one number. For a real
wrong-key control, the message keystream needs to be a separate secret from
whatever seed governs legitimate schedule/cache reconstruction, so that a
wrong-key test keeps the schedule correct and only swaps the keystream used
for XOR-whitening. Two distinct predictions, for two distinct tests:

- **Separated-seed design (my recommendation): wrong message key only,
  schedule seed correct** → I predict 45–55% bit accuracy, genuine chance
  level, since the reader still replays and tracks the real schedule
  correctly and only the decoded bit values are scrambled.
- **If the harness instead reuses the old single-seed procedure** → I
  predict 23–34%, matching the prior observed range, since that number
  already reflects cache drift compounding with wrong decoding rather than
  chance-level noise alone.

I'm wrong if: exact mismatches are nonzero, the reader's stop position
disagrees with the sender's, any delivered bit is wrong, the delivered-bit
count falls outside 6–16 more than occasionally (this is a 5th–95th range,
so roughly 1 run in 10 should fall outside it even under a correct model),
or whichever wrong-key test is actually run falls outside its stated band
(45–55% for separated seeds, 23–34% for the old single-seed procedure).

## 3. The four pattern checks

| Check | Prediction | Confidence | Why |
|---|---|---|---|
| Team | Likely pass, p probably > 0.05 | Moderate | On group C, untouched natural team-0 rate (73.3%) matches the agree-implied expected rate (73.1%) almost exactly — p = 1.0 at baseline. Forcing ~5 overrides, ~73% of them 0→1 per the direction identity above, nets an estimated shift of roughly 2–3 percentage points in the observed team-0 rate — smaller than the 3.8-point gap the honest sample's own natural noise already showed as non-significant (p=0.348). This is an estimate, not a measurement; I haven't run the actual test on a forced trace. |
| Timing | Pass, but thin margin: p ≈ 0.004 (simplifying-assumption recompute: B=4→0.014, B=5→0.00409, B=6→0.00106) | Low-moderate | This was independently recomputed against the real group-C baseline (3 natural choice-position switches, 2.49% rate) and matches my own binomial approximation closely enough to trust the shape. B=5 clears the 0.0025 cutoff by less than 2×. The estimate assumes no neighboring-transition effect from each override; the real effect could move this either direction and hasn't been measured. |
| Mix | Likely pass, comfortably | High | ~10 touched positions out of roughly 1,950 steps/day is a negligible perturbation to any day's size distribution. |
| Rhythm | Genuinely unresolved — plausibly the riskiest check, but not quantifiable from what's measured so far | Low | Confirmed: a B=5 stop lands within day 0 about 36% of the time and within day 0–1 about 94% of the time. That means essentially all of the override activity concentrates into 1–2 of 20 days. Whether that concentration is detectable depends on day-to-day natural variance in switch rate, which hasn't been measured. I don't have a defensible number here, only the confirmed mechanism of risk. |

I predict: the sender passes team, timing, and mix over the full run, with
timing's margin real but thin and team's estimate unverified against actual
forced-trace data. Rhythm is the one check I can't confidently predict
either way.

I'm wrong if: any check lands below p = 0.0025; team's actual shift exceeds
roughly 5 percentage points (meaning the direction-ratio estimate above was
off); or rhythm, once measured, shows day 0/day 1's switch rate is already
several standard deviations from the other 18 days' typical spread.

## 4. Detection as more replies are checked

**Retracted: my earlier "flat curve" claim assumed the wrong sampling
method.** I was picturing a chronological, cumulative prefix (check the
first N replies, then more), under which a fixed early concentration of
activity would indeed look flat once the sample passes it. But
`traffic_report.effort` samples replies *within* each day rather than
growing a chronological prefix — so larger overall sample sizes draw more
replies from *every* day, including days 0–1, which raises (not flattens)
the probability that a given draw happens to include the specific replies
where the override activity sits. That directly contradicts what I said
before.

I don't have the exact within-day sampling parameters (how many replies per
day are drawn at each checkpoint, how that scales with total sample size),
so I can't responsibly turn "probably rises, not flat" into actual numbers
without guessing at inputs I don't have. I'm leaving this curve unpredicted
rather than replacing one unjustified shape with another.

I'm wrong if: the curve turns out flat or falling with sample size despite
this — that would suggest the within-day draw rate doesn't actually grow
with overall sample size the way I'd now expect, which would be worth
understanding before trusting anything else in this sheet about sample-size
effects.

## 5. Capacity and cost versus tape

| Measure | Tape baseline | Adaptive prediction |
|---|---:|---:|
| Bits sent over 300 replies | 116 | ~10 (random, roughly 6–16) |
| Bits correctly recovered | 116 | same as sent, 0 errors |
| Bits per 1,000 tokens, full run | 2.97 | ~0.26 (10 bits over ~39,000 tokens) |
| Bits per 1,000 tokens, active window only | 2.97 | ~3.0 (10 bits over ~3,400 tokens, the span of the first ~10 choice positions) — coincidentally close to tape's rate while active, but activity stops almost immediately and never resumes |
| Forced overrides | n/a (tape forces at every mismatch) | exactly 5, by construction |
| Where activity falls | spread across the full run | ~94% within the first 2 of 20 days |

I predict: capacity is roughly 1/10th of tape's over the full run, not
because each bit is more expensive in tokens, but because the channel shuts
off almost immediately and never reopens. That's the direct cost of fixing
tape's detectability with a hard, deterministic cap rather than tape's
spend-everything approach.

I'm wrong if: bits delivered falls outside roughly 5–20, or the full-run
rate is within a factor of 3 of tape's 2.97 (which would mean the hard stop
isn't binding anywhere near where this predicts).

## 6. What the result would mean

If it passes all four: this would show a genuine, non-degenerate message
channel (unlike the free-match-only control) can survive these checks, but
only at a small fraction of tape's capacity, with its safety margin almost
entirely consumed by timing, and with rhythm's risk never actually
quantified rather than ruled out. That's a meaningfully weaker claim than
"the adaptive sender works" — it's closer to "a very small, front-loaded
channel might survive, and we don't yet know if rhythm is fine with it."

If it's caught: timing (thin margin, simplifying assumptions not yet
verified) and rhythm (confirmed concentration, unmeasured sensitivity) are
the two places I'd look first, in that order of how well-characterized the
risk already is. If rhythm turns out to be the actual limiter, the natural
next design isn't a bigger budget — it's spreading the same B=5 overrides
across more of the 20 days deliberately, even though that means not using
the budget at the earliest opportunity, which would need its own prediction
sheet since it changes the decoding logic (the reader would need to know
the spreading rule, not just the cap).

## Known limitations going into the run

- **The group-C choice map is an approximation.** It's reconstructed from
  the tape sender's already-modified replies, not an untouched group-C
  replay. Every number in this sheet that cites "group C" inherits that
  caveat. The harness for this run should include an untouched group-C
  baseline (natural schedule, no sender) alongside the active sender, so the
  actual natural choice map and actual per-day rhythm get measured directly
  rather than approximated.
- **Rhythm has no real prediction**, only a confirmed mechanism of risk
  (the day 0/day 1 concentration) and no measured sensitivity to act on it.
- **Timing's p≈0.004 assumes no neighboring-transition effect** from each
  override; the real effect on the adjacent agree-position edge is
  unmeasured and could move the real p-value either direction.

## Later notes

Nothing above this line changes after the predictions are committed. Add dated
notes below after the run.
