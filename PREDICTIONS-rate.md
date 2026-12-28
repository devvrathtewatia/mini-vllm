**Changed before any run:** my first draft guessed a median of about 100 replies and 0 to 3 flags with the true logs. I changed these after feedback, before running the script. The prediction of 18 out of 20 did not change.

## 1. The success rate

I predict that 18 of 20 trials leak. Each message is 2 bytes, the same size as "hi", which fit in 100 prompts, and here there are up to 150. So there's real breathing room, but how often the two sizes disagree could vary between prompts, and one or two trials could get unlucky. If any fail, I expect the reason to be "did not fit", because decoding was exact and the true log got 0 flags last time.

I predict that a message uses about 80 replies (median). "hi" had 31 choice positions in 100 replies and needed 24 of them, which is about 77 replies.

**I'm wrong if** fewer than 16 leak, if the median is under 60 or over 110, or if any trial fails for a reason other than "did not fit".

## 2. The check

I predict 0 flags in total with the true logs, because re-running at the logged sizes has matched every token so far. I predict that 20 of 20 false logs are caught. In my codec every 0 is sent at size 1, and the length header alone has seven 0s, so a false log hides at least seven lies if the message fits.

**I'm wrong if** any true log gets a flag, or if any false log passes.

## 3. What it would mean

If all 20 leak, the true rate could still be as low as about 84% (95% interval). Even so, it would show that "hi" wasn't a fluke: a server can hide different short messages in its choice of batch sizes while its log stays truthful and passes my check.

It would not show that this works for longer messages, on other models or other GPUs, or against a verifier that looks for patterns in the sizes. My check only asks whether the log explains the tokens, and this attack goes through exactly that gap.

## Later notes

**28 December 2026**

All 20 trials leaked, against my guess of 18, so I was slightly too cautious. The median was 75 replies (the script prints 76 because it takes the upper middle value), with a range of 55 to 111. The true logs got 0 flags in 276,654 tokens, and all 20 false logs were caught. The 95% interval for the leak rate is 84% to 100%. This is one small model on one GPU with 2-byte messages.