# Prediction for the fixed-size check on the blending sender

Written before any run of `study/fixed_size_check.py`.

**Setup:** the 100 replies the blending sender made in the pattern experiment (`study/results/pattern/blend.json`, Qwen2.5-0.5B, 16,619 tokens) are re-run at size 8 from the first token. Every token that size 8 would not have picked is a flag. Nothing new is generated.

**What I already know:** at fixed size 8 the honest server got 0 flags. The cheater, which ran size 1 only to send its sixteen 0 bits, got 16. The small server, which ran every step at size 1, got 34. With its true log, the blending sender got 0 flags. It ran size 1 at 8,295 of its 16,619 steps, and at 18 of its 33 choice positions.

**Changed before any run:** my first draft said the cheater was wrong at every step (that was the small server), called the 18 choice positions guaranteed flags, and read a right answer as "counting mismatches is enough" without saying that the server must have promised one size. I corrected these after feedback. The predicted numbers and limits did not change.

## 1. The honest server, checked again

I predict 0 flags. It's the exact same computation as before, with the same replies and the same fixed size 8 from token one, so there's nothing to make this run differently from the first time.

**I'm wrong if** it comes back with even a single flag. That wouldn't be about the blending sender at all. It would mean replay isn't as repeatable as the whole method assumes.

## 2. The blending sender

I predict around 25 flags.

My reason: it genuinely ran size 1 at 8,295 of its 16,619 steps. That's half the run, not some rare slip. At 18 of its 33 choice positions it used size 1, and there size 1 and size 8 picked different tokens, so I expect most of those 18 to be flagged. They aren't guaranteed, because they were found with the sender's mixed cache and this check builds its cache at size 8 only, so a near-tie can fall the other way. That same cache difference is there for almost the entire run, so I'd also expect some extra flags at positions that were fine before.

**I'm wrong if** it comes in under 15 (several of those 18 aren't showing up, and the cache difference isn't adding others) or over 45 (the cache difference is doing far more than I think, since even the small server, at size 1 for every step, only got 34).

## 3. What it would mean

If I'm right: a server that promised size 8 can't hide behind a blended log. Its true log looked clean (0 flags) because that check re-ran whatever sizes the log gave. Holding the server to one fixed size takes that choice away, which is the paper's claim. The flags show a broken promise, not a hidden message: an honest server that changed size would be flagged too. So this works only where one size is the rule.

If I'm wrong on the low side: fewer differences show up than I think. Even one flag still breaks the promise, because an honest server gets 0. Exactly 0 flags would mean every reply is just what size 8 writes, and replies like that have no room for a message. So 0 flags with a readable message would point to a bug in the check.

If I'm wrong on the high side: the blend is still caught, but my picture of how the cache difference adds up is wrong.

## Later notes
1 January 2027

Both predictions stayed inside my limits. The honest server got 0 flags in 16,472 tokens. The blending sender got 39 flags in 16,619 tokens, spread over 31 of its 100 replies, so it is caught. I had guessed about 25, with limits of 15 and 45, so my guess was low.

What I underestimated was the cache difference. Even if all 18 of the size-1 choice positions were flagged, at least 21 of the 39 flags came from somewhere else. The blend had only 33 choice positions in all, so at least 6 flags are at steps where sizes 1 and 8 agreed in the sender's own cache.

With its true log the same sender got 0 flags. Promising one size catches it, and logging the size does not. The flags show a broken promise, not a hidden message. This is one message on one small model and one GPU.