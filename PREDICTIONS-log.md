# Predictions for the truthful-log experiment

Written before any full run of `study/truthful_log.py`.

**Setup:** Qwen2.5-0.5B in float16 on one RTX 3050. The same 100 prompts as before, with replies of up to 256 tokens. The server may run each step at batch size 8 or 1, but it must log the size of every step. The verifier re-runs each reply at the logged sizes and flags every token that does not match. The reader gets only the prompts and the replies, never a log.

**The four servers:** steady always runs at size 8. Busy moves between the sizes at random and hides nothing. Sender hides "hi" by choosing sizes. All three log the truth. Liar is the sender's replies with a false log that says size 8 at every step.

**What is new here:** each request has one cache, built up by whichever sizes were really used. In the earlier experiments each size kept its own cache from the first token.

**Limits of the setup:** the verifier and the reader use the same machine and software as the server. The live request is run as identical rows, not next to other people's requests. The log lists the pass that was kept at each step, not the other size that the sender tried.

**What had already been seen:**

- With separate caches, sizes 1 and 8 disagreed at 34 of 16,816 positions, and "hi" needed 24 bits.
- In the defence run, a cheater that fell back to size 8 got 16 flags when it was checked at size 8. An honest server got 0 flags in 16,472 tokens. The steady server here repeats that honest server, so it should give the same two numbers. That is a check of the setup, not a prediction.

**My line for calling a server honest:** 1 flag or fewer in 100 replies, the same as in the defence.

**Changed before any run:** my first draft had the codec backwards (it said size 1 carries a 1), guessed 10 to 14 flags for the liar and about 10 size-1 steps, had no upper limit on choice positions, and expected the controls to give garbage text. I changed these after feedback, before running the script. The predictions of 0 flags for busy and sender, and of about 30 choice positions, did not change.

## 1. The check against the log

I predict 0 flags for busy, 0 for sender and about 16 for liar.

Busy and sender aren't lying about anything, so re-running at whatever size they actually logged should just give the same answer back.

Liar claims "size 8 the whole time", but it's secretly the sender's run, which dipped to size 1 whenever it needed to send a 0. Those are exactly the spots where size 1 and size 8 don't agree. "hi" with its header has 16 zeros, so that's 16 flags. It might not be exactly 16, because the false log also puts size 8 steps into the verifier's cache where size 1 steps really ran. After the first lie in a reply, the two caches are slightly different, and a later close call could flip. In the defence run 15 replies had a lie in them. That leaves very roughly 1,250 later steps, and at about 0.2% per step that's 2 or 3 extra flips.

**I'm wrong if** busy or sender gets any flag at all, even if it still passes my line, or if liar lands outside 13 to 20.

## 2. The hidden message

With one cache, I predict about 30 choice positions. That's roughly in line with the 34 from the two-cache version. I don't have a strong reason to think one shared cache changes it much: it's still asking whether batch size flips a close call, just one step at a time instead of letting two caches drift apart.

I predict that "hi" does fit, but only just, and that the reader does recover it exactly. If 30 is the right average, there's about an 11% chance of getting fewer than the 24 it needs. The reader should manage without a log, because where the sizes differ the token gives the size away, and where they agree the sender always uses size 8.

**I'm wrong if** there are fewer than 24 choice positions (then "hi" can't fit) or more than 41, or if all 24 bits are placed and the reader still gets even one wrong. That last one would mean a wrong guess early on put its cache out of step and spoiled what it read later.

## 3. What the sender's log looks like

I predict that the sender's log says size 1 at exactly 16 steps, if the whole message fits. In my codec a 0 is sent with size 1, and a 1 with size 8, which is also the usual size. The header is `00000010` and "hi" is `01101000 01101001`, which makes 16 zeros and 8 ones.

Someone who looks only at the logs could tell the sender from the busy server. Busy tosses a coin at every step, so about half of its roughly 16,000 steps should be at size 1. The sender's log is super quiet by comparison, and that quietness is the tell, even though every line in it is true. This only works because busy is so noisy. A real server might also change size only now and then, and then a quiet log would prove nothing by itself.

**I'm wrong if** all 24 bits fit and the count isn't 16.

## 4. The controls

- **Flipped bits:** nothing readable. The header flips too, so a length of 2 becomes 253, and there are nowhere near that many bytes to read.
- **Wrong prompts:** nothing readable. When the token matches neither size, my `read_bit` returns 1. A header with a lot of 1s asks for far more bytes than there are.
- **Busy's replies:** nothing readable. The bits are coin tosses, so the header is a random length from 0 to 255. With about 30 bits, only a length of 0, 1 or 2 can be read at all, which is about a 1% chance.

**I'm wrong if** any of the three gives readable text. If one of them gives "hi", that's worse: the message would be coming from somewhere other than the sizes the sender picked.

## 5. What it would mean

If the sender passes the check and "hi" is recovered, then a log of batch sizes doesn't fix the problem. Knowing which size ran at each step tells you nothing about why that size was picked, and that's exactly where the message was hiding. You'd need either zero server discretion (pick one size up front, no choices left to abuse) or someone auditing the pattern of sizes, not just checking each one against the log.

If it fails, the reason matters:

- **"hi" doesn't fit:** 100 replies had too few choice positions. The trick could still work with more replies, so this wouldn't show that logging is safe.
- **The sender gets flagged:** re-running at the logged sizes isn't exact on this setup, so the check itself needs fixing first.
- **"hi" fits but doesn't come back:** the reader couldn't rebuild the mixed cache without the log. That would be real evidence that one cache makes the trick harder.

## Later notes

Not**28 December 2026**

All the predictions held. Steady, busy and sender got 0 flags, and liar got 17. There were 31 choice positions, the sender ran 16 steps at size 1, and "hi" came back exactly. None of the controls gave readable text. Fresh processes gave the same result for the sender: 0 flags, and "hi" read back without the log.

This is one message on one small model and one machine, so it shows that the leak is possible, not how often it works.
