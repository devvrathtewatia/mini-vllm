# Predictions for the defence

Written before any full run of `study/defence.py` or `study/fixed_shape_cost.py`.

**Setup:** Qwen2.5-0.5B in float16 on one RTX 3050. The same 100 prompts as the hidden message experiment, with replies of up to 256 tokens. Three servers promise to run every step at batch size 8. The honest one does. The small one runs every prompt alone. The cheater switches to size 1 to hide "hi", and otherwise runs at size 8. The verifier gets only the prompts, the replies, the promised size and the token limit.

**Limits of the setup:** the verifier uses the same machine and software as the server. All prompts have the same length, so nothing is padded. The cheater keeps one cache per batch size from the first token.

**What had already been seen:**

- In the hidden message run, sizes 1 and 8 disagreed at 34 of 16,816 positions in the clean replies. Those replies were made at size 1 from the same prompts, so the small server should get 34 flags. That is a check of the setup, not a prediction.
- In that run, "hi" needed 24 bits and was recovered exactly.
- In the pilot, changing the neighbours changed no tokens at batch sizes 9 and 16. Size 8 was not tested.
- One step took about 16 ms at batch size 16 in the pilot. In the hidden message run, one step at size 1 plus one at size 8 took about 27 ms together.

**My line for calling a server honest:** 1 flag or fewer in 100 replies. I expect an honest server to get exactly 0, so any margin is mostly free room for a cheater. The only reason to allow one is that the "neighbours don't change the output" check got its full 100-repeat test only at batch size 16. Size 9 got one lighter check, and size 8, the one that matters here, was never tested directly. The line still holds up against a cheater trying to sneak under it. Sending "hi" one bit at a time needs at least 8 flags, even with the smartest bit convention. Choosing which single spot gets flagged, out of roughly 34, gives away only about 5 bits.

**Changed before any run:** my first draft allowed 5 flags, estimated about 52 choice positions for the cheater, gave single numbers for the price, and used a different example in number 4. I changed these after feedback, before running either script. The predictions of 0 and 16 flags did not change.

## 1. The honest server

I predict 0 flags, because the pilot showed that swapping a batch's neighbours didn't change a single token at sizes 9 and 16. I can't lean on that too hard: size 16 got the 100-repeat test, size 9 got one quick look, and size 8 is below both and wasn't tested.

**I'm wrong if** any honest reply gets flagged at all, even if the server still passes my line. That would mean neighbours do matter at size 8, which would be a more interesting finding than the prediction itself.

## 2. The cheater

I predict that "hi" does still fit when the cheater falls back to size 8. Replies averaged about 168 tokens in the hidden message run, so there are about 34 choice positions to work with, and "hi" needs 24. I put the chance of falling short at about 4%.

I predict 16 flags. A flag only happens where the cheater's token differs from what size 8 would have picked, and that only happens when it sends a 0, because my code sends 0 with the smaller size and 1 with size 8, which is also the default. With the 8-bit length header, "hi" is `00000010 01101000 01101001`, which has 16 zeros in 24 bits. Every other step should match.

**I'm wrong if** it's not 16. Either the message didn't fully fit, or switching at one step causes extra mismatches later that I'm not accounting for.

## 3. The price

With 1 real request, I predict that the fixed shape loses 25% to 35% of the speed. With 4, 12% to 22%. With 8, 0%, give or take 3% for timing noise. The fixed version always pays for a size 8 step, however few real requests there are, so the loss depends on how much slower a size 8 step is than a step at the real load. I used the pilot's 16 ms at size 16 as a stand-in for size 8, which leaves about 11 ms for size 1, and I assumed about 13 ms for size 4. At 8 requests both versions do the same work.

**I'm wrong if** any of the three falls outside its range.

## 4. What the defence does not stop

Even if the verifier works, a server could still leak information through how long each step takes, because the verifier only checks tokens, never the clock. At most steps sizes 1 and 8 pick the same token, so a server could run some of those steps at a different size and every token would still match size 8. If the step times differ enough to notice, as I predict in number 3, someone watching the timing could read a message from replies that get zero flags. This run does not test that.

## Later notes

**27 December 2026**

Number 3 was wrong. I predicted a 25% to 35% speed loss with 1 real request and 12% to 22% with 4. The measured losses were 6.1% and 3.2%. With 8 requests it was -0.8%, which is inside my 3% range for noise. My 11 ms for size 1 was about right. The mistake was using the pilot's 16 ms at size 16 as a stand-in for size 8. A size 8 step really took about 11.6 ms, so running the extra rows cost much less than I assumed. I should have measured size 8 directly.

That is only the total speed. The wait for the first token grew much more with 1 request, from 13 ms to 76 ms.

This also weakens number 4. The timing leak needs a clear gap between size 1 and size 8 steps, and here the gap is only about 0.6 ms. It could still be possible, but it would be harder to read than I assumed. I have not tested it.

I also ran the verifier again in fresh processes on the saved replies. It gave 0 flags for the honest server and 16 for the cheater, the same as the main run.

These results are from one small model on one GPU, and the cost of the verifier re-running every reply is not included.
