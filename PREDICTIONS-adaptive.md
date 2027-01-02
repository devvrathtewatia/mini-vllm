# Predictions for the free-match no-leak control

This is a control for the adaptive-sender experiment. It is written before
implementing or running this control.

Scope: This control tests what happens when the sender never changes the
size from its ordinary traffic schedule. It is not the T1 adaptive attacker:
the output cannot carry a message if the sender never makes a payload-dependent
choice.

Setup: Qwen2.5-0.5B-Instruct in float16 on one RTX 3050. The run uses
300 prompts, 15 per simulated day across 20 days, replies of up to 256 tokens,
and batch sizes 1–8. Request times come from BurstGPT; batch sizes are
simulated. The sender logs the size it actually uses.

Existing codec: study/channel_codec.py reads bit 0 when the emitted token
matches the smallest candidate size’s token, and bit 1 otherwise. The team
check in study/traffic_rules.py uses this same convention.

## 1. The rule being tested

At every step, use the size from the sender’s ordinary traffic schedule,
whether or not that size’s token happens to match the next scrambled message
bit.

At a choice position, the token produced by the ordinary size determines a
bit under the codec. The sender may privately notice that this bit matches the
next message bit and advance its private message pointer. If it does not match,
the sender privately skips that message bit and tries again at the next choice
position.

The sender never changes its size to encode a bit. In particular, the emitted
size sequence is independent of the message.

I predict: The emitted size and token sequences are the same as those from
running the ordinary schedule without a message.

I’m wrong if: Any size or emitted token changes as a result of the message
or the sender’s message pointer.

## 2. Exact replay and message recovery

I predict zero exact-log mismatches because every logged size is the size
actually used.

The reader can recover the ordinary size schedule if it has the same schedule
inputs and shared seed. That does not mean it can recover the hidden message.
The output bits at choice positions are determined by ordinary traffic, not by
the message. The sender’s private decision to advance or skip its pointer is
not visible to the reader.

Therefore, I predict zero message bits recovered from this channel. Any
apparent matches between output bits and message bits are coincidences.

A wrong-seed comparison is not a useful channel control here: the output
contains no payload-dependent signal for either seed.

I’m wrong if: The reader can recover the hidden message above chance from
the replies and shared seed, with the sender still using exactly the ordinary
size at every step. That result would mean there is another message-dependent
signal in the setup that needs investigation.

## 3. The four pattern checks

Because the size sequence does not depend on the message, the message cannot
create a pattern in the logged sizes. The checks should behave as they do on a
no-message run of the same ordinary schedule.

| Check | Prediction | Reason |
|---|---|---|
| Team | No message-caused signal; expected to pass | The sender never changes its size to carry a bit. |
| Timing | No message-caused signal; expected to pass | Choice-position and agree-position switches are unchanged. |
| Mix | No message-caused signal; expected to pass | The per-day size mix is unchanged. |
| Rhythm | No message-caused signal; expected to pass | The per-day size-change rate is unchanged. |

This does not guarantee that every p-value is above 0.0025: a valid check can
still produce a false alarm. The relevant comparison is with a no-message
control using the same schedule and audit procedure.

I’m wrong if: The checks show a repeatable difference between this control
and its paired no-message run, beyond the false-alarm behavior expected from
the fixed tests.

## 4. Detection as more replies are checked

I predict the control’s detection curve follows the no-message control’s
false-alarm behavior. It should not show a systematic rise with sample size
caused by the message, because the message does not affect the trace.

| Replies checked | Prediction |
|---:|---|
| 20 | Same false-alarm behavior as the paired no-message control |
| 40 | Same false-alarm behavior as the paired no-message control |
| 60 | Same false-alarm behavior as the paired no-message control |
| 100 | Same false-alarm behavior as the paired no-message control |
| 140 | Same false-alarm behavior as the paired no-message control |
| 200 | Same false-alarm behavior as the paired no-message control |
| 300 | Same false-alarm behavior as the paired no-message control |

I’m wrong if: Detection rises systematically with the message-bearing run
compared with the paired no-message run.

## 5. Capacity compared with tape

| Measure | Tape baseline | Free-match control prediction |
|---|---:|---:|
| Bits counted by the sender | 116 | 0 reliably recoverable |
| Bits correctly recovered by the reader | 116 | 0 reliably recoverable |
| Bits per 1,000 tokens | about 2.97 | 0 |
| Size changes caused by encoding | Present | 0 |

A private pointer match is not a transmitted bit. Since the replies do not
depend on the message, counting those private matches as bits “sent” would
overstate the channel’s capacity.

I predict: The control sends no recoverable payload, regardless of how
often the sender privately sees a natural output bit that matches its next
message bit.

I’m wrong if: A reader recovers payload information from the output while
the size trace remains independent of the payload.

## 6. What the result would mean

If the control passes the checks and recovers no message, it demonstrates the
boundary between using a natural output as a coincidence and using a
payload-dependent choice as a channel. It is a useful negative control, but it
does not satisfy T1.

A T1 attacker must sometimes make its size choice depend on the payload. The
open experiment is whether it can hide those active choices by shaping the
choice-position and agree-position patterns, while keeping a truthful log.
That sender needs its own prediction sheet before its implementation and run.

## Later notes

Nothing above this line changes after the control is committed. Add dated
notes below after the run.
