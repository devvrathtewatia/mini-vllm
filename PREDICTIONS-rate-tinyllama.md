# Predictions for the success rate (TinyLlama-1.1B-Chat)

Written before any run of `study/success_rate.py` with TinyLlama.

**Setup:** the same as `PREDICTIONS-rate.md`, but with TinyLlama-1.1B-Chat-v1.0, a different model family with about twice as many parameters. It also has 20 trials, each with its own two random bytes and up to 150 prompts, in float16 on one RTX 3050. The messages and questions are the same as in the Qwen run, written in TinyLlama's own chat format.

**How a trial counts:** the same as before. Only a message that came back exactly from a sender that passed the check counts as "leaked".

**What had already been seen:** nothing had been run on TinyLlama. With Qwen2.5-0.5B, the first truthful-log run had 31 choice positions in 16,519 tokens. The 20 Qwen trials had finished, and I had seen the results: 20 of 20 leaked, with 0.88 choice positions per 500 tokens and a median of 75 replies.

**Changed before any run:** my first draft gave no number for the choice rate and guessed 0 to 3 flags with the true logs. I changed these after feedback, before running the script. The prediction of 15 out of 20 did not change.

## 1. How often the sizes disagree

I predict fewer choice positions than with Qwen: about 0.5 per 500 tokens, against 0.88. TinyLlama's chat tuning seems rougher and leans on stock phrasing, and its vocabulary is much smaller (about 32,000 against about 150,000). I expect that to mean fewer moments where the top two words are almost tied, which is when the two sizes can disagree. This is a guess, and I have not measured it.

**I'm wrong if** the rate is 0.8 or higher, or under 0.3.

## 2. The success rate

I predict that 15 of 20 trials leak. Each message still needs 24 choice positions, so a lower rate uses more replies and gets closer to the 150-prompt limit. If any fail, I expect the reason to be "did not fit".

**I'm wrong if** fewer than 12 leak, if all 20 leak, or if any trial fails for a reason other than "did not fit".

## 3. The check

I predict 0 flags in total with the true logs, and 20 of 20 false logs caught. The check re-runs each step at the logged size and compares tokens, so it should not matter which model wrote the text.

**I'm wrong if** any true log gets a flag, or if any false log passes.

## 4. What it would mean

If the leak works on both models, it would show that this is not just a Qwen quirk, because the two differ in family, vocabulary and chat format. Two small models on one GPU still would not show that it works on every model.

If it works on only one, it would show that the leak depends on the model. It would not show which difference is the cause.

## Later notes

**29 December 2026**

19 of 20 trials leaked, against my guess of 15, so I was too cautious. The other one did not fit in 150 prompts. There were 0.42 choice positions per 500 tokens, close to my guess of 0.5 and about half of Qwen's 0.88. The median was 119 replies (the script prints 121 because it takes the upper middle value), with a range of 96 to 150. The true logs got 0 flags in 577,371 tokens, and all 20 false logs were caught. The 95% interval for the leak rate is 76% to 99%. These are two small models on one GPU, so this does not show that it works on every model, or why the two differ.
