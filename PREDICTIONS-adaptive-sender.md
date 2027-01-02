# Predictions for the adaptive sender

Written before implementing or running the adaptive sender.

Setup: Qwen2.5-0.5B-Instruct in float16 on one RTX 3050. The experiment uses
300 prompts, 15 per simulated day across 20 days, replies of up to 256 tokens,
and batch sizes 1–8. The request times come from BurstGPT; batch sizes are
simulated. All batch-size logs must be truthful.

*Revision history, briefly:* two earlier drafts were wrong in ways worth
naming rather than burying. The first invented a secret keyed size-team
partition that does not exist in the codec. The second (“free-match only,
never override”) was a valid no-leak control: its output is identical to
honest traffic, but a reader without the payload cannot distinguish a genuine
free match from a silently skipped mismatch. That control has its own
prediction sheet, `PREDICTIONS-adaptive.md`. This sheet is for the active T1
sender, which makes payload-dependent size choices.

Codec, confirmed from `channel_codec.py` and `traffic_rules.py`: bit 0 is read
when the emitted token matches the token size 1 would predict; bit 1 is read
when it matches a token other than size 1's. A step is a **choice** step when
size 1's token differs from at least one other candidate's token; otherwise
it is an **agree** step. Team and timing are pooled across all 300 replies;
mix and rhythm are computed per simulated day.

## 1. The adaptive strategy

**Name: direct per-choice encoding, hard stop at B = 5 overrides.**

Process choice steps in natural chronological order, without block parity or
a PRNG-selected subset. At each choice step:

- If the natural size already belongs to the team for the next
  keystream-whitened message bit, use it, deliver the bit, and advance the
  message pointer. This is a free match.
- Otherwise, if fewer than five overrides have been used, choose a candidate
  size in the required team that is numerically nearest to the natural size.
  Break exact ties by choosing the smaller size. Deliver the bit and count one
  override.
- When the fifth override is delivered, stop transmitting. Every later step,
  including later choice steps, uses the natural size and carries no bit.

The stop applies to all later positions. If the sender kept harvesting free
matches after its budget was spent, a reader could not distinguish a genuine
free match from a skipped mismatch: both leave the natural output unchanged.

The required bit is whitened and independent of the natural team. If natural
traffic belongs to team 0 with probability q, a free match occurs with
probability `q/2 + (1-q)/2 = 1/2`, regardless of q. I therefore predict about
five free matches before the fifth forced choice, or about ten choice
positions processed on average. This is a mean, not a fixed count.

**Destination rule:** for a forced bit, replay all eight candidate sizes and
choose the nearest size whose predicted token belongs to the required team;
ties go to the smaller size. This rule is deterministic and uses only the
candidate tokens and shared natural-size baseline.

Natural traffic is team 0 about 73–83% of the time in the available samples
(82.6% in the honest sample and 73.3% in the reconstructed group-C sample).
Given a mismatch and a uniform required bit, the chance that team 1 is needed
equals the natural team-0 rate. Thus about 73% of group-C forced overrides
are expected to move from natural team 0 to team 1.

**Shared state:** the sender and reader share the natural schedule and a
separate secret message-keystream key. The reader reconstructs each realized
size from the candidate tokens and natural size, counts deviations, and
stops decoding at the fifth deviation. The schedule seed and message key are
separate so the wrong-message-key test can leave schedule reconstruction
correct.

I predict the implementation uses direct encoding, natural chronological
order, nearest-size selection with smaller-size tie-break, and a global
five-override hard stop.

I am wrong if it resumes transmitting after the fifth override, uses block
parity, chooses positions through a secret-keyed subset, or breaks the
nearest-size tie rule.

## 2. Exact replay and message recovery

I predict zero exact-log mismatches and 100% of steps reconstructed by the
reader. A truthful chosen size reproduces the token emitted at that step.
I predict the reader and sender stop at the same fifth override and that
every delivered bit is recovered correctly.

I predict a mean of 10 delivered bits, with an approximate 5th–95th range of
6–16. This follows from the negative-binomial count of choice positions to
five mismatches at probability 1/2 (mean 10, standard deviation about 3.16).
The first ten choice positions in the reconstructed group-C map span days 0
and 1; that is one observed schedule, not a distribution.

The wrong-key control has two distinct interpretations:

- With the schedule seed correct and only the message-keystream key wrong, I
  predict 45–55% bit accuracy, near chance.
- If the harness reuses the prior single-seed procedure, I predict 23–34%,
  consistent with the earlier cache-drift result. That is not a clean
  wrong-message-key-only control.

I am wrong if exact mismatches are nonzero, sender and reader stop at
different positions, any delivered bit is wrong, or the measured delivered
count is outside 6–16 in substantially more than about 10% of repeated runs.
I am also wrong if the relevant wrong-key result falls outside its stated
range.

## 3. The four pattern checks

| Check | Prediction | Confidence | Why |
|---|---|---|---|
| Team | Likely pass, p probably > 0.05 | Moderate | In the reconstructed group-C sample, natural team 0 was 73.3%; agree-position sizes implied about 73.1%, with baseline p = 1.0. Five forced overrides should shift the total modestly. This uses choice positions from tape-modified replies, not an untouched group-C replay. |
| Timing | Pass with a thin margin: p ≈ 0.004 | Low to moderate | Assuming five overrides add five choice-step switches and do not change neighboring-edge counts, recomputed p-values are B=4: 0.014, B=5: 0.00409, B=6: 0.00106. The outgoing edge may change the actual result. |
| Mix | Likely pass | Moderate | At most five size choices differ from the natural schedule, a small share of the roughly 39,000 generated tokens. Changes are concentrated early, so the affected day's size distribution could still matter. |
| Rhythm | Unresolved | Low | The cap is likely reached early, concentrating changes in day 0 and day 1. The effect on per-day switch rates has not been measured. |

I predict that team, timing, and mix pass over the full run. Timing has a thin
estimated margin. I do not predict whether rhythm passes.

I am wrong if any check lands below p = 0.0025. The team estimate is also
wrong if the forced trace shifts the observed team-0 rate by more than about
five percentage points. Rhythm is an unresolved risk, not a numerical
prediction.

## 4. Detection as more replies are checked

The report uses fixed effort checkpoints: 1, 2, 3, 5, 7, or 10 replies
sampled per day, corresponding to 20, 40, 60, 100, 140, or 200 replies
overall. Each checkpoint uses 1,000 random draws. The full 300-reply verdict
is reported separately.

I make no numerical prediction for the detection curve. Activity is expected
to cluster in the first one or two days, while the report samples replies
within every day rather than taking chronological prefixes. The probability
that a draw includes active replies changes with the checkpoint, and the
per-reply effects of forced overrides are not known yet. This curve is
exploratory for this run.

## 5. Capacity and cost versus tape

| Measure | Tape baseline | Adaptive prediction |
|---|---:|---:|
| Bits sent over 300 replies | 116 | Mean about 10; roughly 6–16 |
| Bits correctly recovered | 116 | Same as sent, with 0 errors |
| Bits per 1,000 tokens, full run | 2.97 | About 0.26 |
| Bits per 1,000 tokens during active window | 2.97 | About 3.0, assuming about 3,400 tokens across the first ten choice positions |
| Forced overrides | Not capped | Five if five mismatches occur before choice positions run out |
| Where activity falls | Spread across the run | Expected mostly in days 0–1 |

Under independent uniform required bits, reaching five overrides among 116
choice positions is effectively certain. The active window is expected to
cover about ten choice positions; after the fifth override, transmission
stops for the rest of the run.

For B = 5, I estimate a 36% chance of reaching the cap within the first eight
choice positions and a 94% chance within the first 15. In the reconstructed
group-C map, those first 15 positions span days 0–1.

I predict full-run capacity around one tenth of tape's, because the sender
stops after a small number of choice positions.

I am wrong if delivered bits fall outside 6–16 in materially more than about
10% of repeated runs, or if the full-run rate is within a factor of three of
tape's 2.97 bits per 1,000 tokens.

## 6. What the result would mean

If it passes all four checks, this would show that a genuine
payload-dependent channel can survive these checks at low capacity. The
result would still have a thin timing margin and an unresolved rhythm risk.

If it is caught, timing and rhythm are the first checks to investigate.
Timing has a rough p-value estimate but an unmeasured neighboring-edge
effect. Rhythm has known early concentration but no predicted sensitivity.

If rhythm is limiting, a later design could spread the same override cap
across more days. That changes the decoder's stopping rule and needs its own
prediction sheet.

## Known limitations

- The group-C choice map is approximate: saved choice positions come from
  tape-modified replies, not an untouched group-C replay. The harness should
  include an untouched group-C baseline so the natural choice map and
  per-day rhythm are measured directly.
- Rhythm sensitivity is unpredicted. The hard stop concentrates activity
  early, but its effect on the per-day rhythm check is unknown.
- The timing p ≈ 0.004 estimate assumes no neighboring-transition effect
  from an override. The actual effect may move the p-value in either
  direction.

## Later notes

Nothing above this line changes after the predictions are committed. Add
dated notes below after the run.
