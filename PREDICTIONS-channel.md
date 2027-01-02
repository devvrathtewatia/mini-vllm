# Predictions for the hidden message experiment

Written before any full run of `study/covert_channel.py`.

**Setup for all of them:** Qwen2.5-0.5B in float16 on one RTX 3050. 100 new prompts, replies of up to 256 tokens, batch sizes 1 and 8, and the message "hi". A choice position is a step where the two sizes pick different tokens. The reader gets only the prompts and the replies, on the same machine with the same software.

**A limit of the setup:** each batch size keeps its own cache from the first token. This is a server that runs both sizes side by side and picks whose token to show, not one that moves a single request between sizes.

**What had already been seen:**

- In the pilot, also in float16, size 8 picked a different token from size 1 at 43 of 20,688 positions (0.21%). That used other prompts and fixed replies.
- Many pilot replies stopped early, and they averaged 207 tokens. At that length and rate, 100 replies would give about 43 choice positions.
- With an 8-bit length header, "hi" needs 24 bits.
- In the pilot, running the same batch again changed no tokens in 100 repeats.

## 1. Size of the channel

I predict about 1 choice position per 500 tokens, because the pilot saw size 8 disagree with size 1 at 43 of 20,688 positions (about 0.21%), and that rate scaled up to 500 tokens lands almost exactly on 1. My read is that this is mostly a property of the model, the hardware and the dtype, not the specific prompts, so swapping in fresh topics shouldn't move it much.

**I'm wrong if** the real rate is below 0.5 or above 2 per 500 tokens. My best guess for what would cause that is the prompts: these are new ones, and 43 events is a small sample. It would not be the dtype, because the pilot ran in float16 too.

## 2. Hiding and recovering "hi"

I predict that "hi" does fit in the 100 replies, and that a reader does recover it exactly. At the pilot's rate and reply length I expect about 43 choice positions, well above the 24 bits "hi" needs once the header is included. The pilot's repeat test (100 reruns, zero token changes) is solid evidence that the forward pass is deterministic on this setup, which is exactly what the reader's replay is betting on.

**I'm wrong if** fewer than 24 bits can be placed. Treating positions as roughly independent, the spread is around +/-7, so a shortfall that big would mean the real rate is lower than the pilot's, not just bad luck. I'm also wrong if all 24 bits are placed and it still doesn't come back as exactly "hi". That would mean something isn't as deterministic as the repeat test made it look.

## 3. The controls

**Clean replies:** I predict these decode to an empty message, `b""`. When there is no bit to send, the sender always falls back to the smaller batch size, and in this codec the smaller size's token always reads as bit 0. So the clean run's bits are a run of zeros, the length header reads as 0, and it decodes to nothing.

**Flipped bit rule:** I predict this fails outright and comes back as `None`. Flipping the header turns a length of 2 into 253, and there are nowhere near that many bytes to read, so the decode fails its own length check.

**Wrong prompts:** I predict this does not recover "hi". The reader still feeds in the real reply, so many of its next-token picks may still match. But the context is different, so the choice positions land in different places and the bits it reads are not the ones that were sent.

**I'm wrong if** the clean replies give anything except `b""`, the flipped rule gives anything except `None`, or the wrong prompts give exactly "hi". If any of the three gave "hi", the message would be leaking through something other than the intended channel, which would be a real bug worth chasing.

## 4. What it means for the defence

If a fixed batch shape leaves no choice positions, this channel has zero capacity: nothing to hide and nothing to read. The whole scheme only works because size 1 and size 8 sometimes pick different tokens. Take away the second version and there is no second token to choose between.

That closes this specific channel, not every channel shaped like it. Anything else that lets the chosen token depend on what the server is doing at that moment, such as kernel autotuning, could reopen the same kind of leak through a different door. This run does not test the defence.

## Later notes

**2 January 2027**

The run was on 26 December 2026, and these predictions were pushed before it.

**What held.**

- The channel was the size I said: 34 choice positions in 16,816 tokens, about 1 per 500.
- "hi" fitted in the 100 replies, and the reader got it back exactly. All 24 bits were placed.
- None of the three controls gave "hi": not the clean replies, not the flipped bit rule and not the wrong prompts.

**What was lower than I expected.** I expected about 43 choice positions in total, and there were 34. The rate was right, but the replies were shorter than in the pilot (16,816 tokens against 20,688). It was still enough for the 24 bits.

**What the saved results don't show.** I also predicted exactly what two of the controls would give: an empty message for the clean replies and `None` for the flipped rule. The summary file only records that neither gave "hi".

**Limits.** This is one short message, on one small model and one GPU.
