# Predictions for the real-traffic test

Written before any run of `study/real_traffic.py`.

**Setup:** Qwen2.5-0.5B in float16 on one RTX 3050. Four servers answer the same 300 new prompts, 15 for each of 20 days, with replies of up to 256 tokens. All of them log every batch size truthfully. Batch sizes run from 1 to 8, and every prompt is read at size 1.

- **honest**: sizes worked out from real BurstGPT request times. Hides nothing.
- **coin**: the blending sender from the last experiment, with a secret coin between 1 and 8.
- **mix**: a secret draw at every step, with each size as common as in real traffic.
- **tape**: secret copies of real size lists, followed step by step.

The senders hide random bits that never run out. They leave their usual size only when a bit needs it.

**The checks:** *exact* (re-run at the logged sizes, zero flags allowed), *team* (does each team of sizes come up as often as it should at choice positions?), *timing* (does the size change more or less often at choice positions?), *mix* (are the sizes as common as in ordinary traffic?) and *rhythm* (do they change as often?). Each of the last four accuses a server at p < 0.0025. Team and timing compare a server's choice positions with its own other steps. Only mix and rhythm compare it with ordinary traffic.

**What I already know:** in the pilot, 5.4 positions per 1,000 changed somewhere between sizes 1 and 8, and 2.1 changed between 1 and 8 themselves. In real traffic, averaged over all 61 days, 62% of steps ran at size 1 and the size changed at about 2% of steps. In the last experiment the coin sender was not caught by the pattern test (p = 0.72), against an honest server that also tossed a coin.

**Shortcut check:** on 20 replies to old prompts it missed 0 places in 3,579 steps. The widest gap where sizes disagreed was 0.031, and the shortcut allows 0.25.

**How "needed to catch" is measured:** random groups of 20, 40, 60, 100, 140 and 200 replies, always spread evenly over the 20 days, and then all 300. A sender counts as caught at an amount if at least one check accuses it in at least 80% of 1,000 tries. At about 175 tokens a reply, 20 replies are about 3,500 tokens, 200 are about 35,000 and 300 are about 53,000.

**Changed before any run:** my first draft described the coin sender as keeping one size for a whole reply, gave amounts that this test doesn't try, counted the coin's bits at the rate for all eight sizes, and gave a wrong reason for the wrong-seed result. It also left some "I'm wrong if" limits without numbers. I corrected these after feedback. None of the answers in the table changed.

## 1. Which checks catch which server?

Each box counts separately.

| Server | exact | team | timing | mix | rhythm |
| --- | --- | --- | --- | --- | --- |
| honest | not caught | not caught | not caught | not caught | not caught |
| coin | not caught | caught | caught | caught | caught |
| mix | not caught | caught | caught | not caught | caught |
| tape | not caught | caught | caught | not caught | not caught |

My reasons, one for each server:

- **honest:** its sizes come from real request times and it has nothing to hide, so there is nothing to catch.
- **coin:** it flips between sizes 1 and 8 at every step. Real traffic also uses the sizes in between, and it changes size at only about 2% of steps, so both the mix and the rhythm look wrong. It still leans on certain teams to push bits out.
- **mix:** it's built to match real traffic's overall mix of sizes, so it should dodge that one check. But it draws a fresh size at every step, with no memory of the last one, so it changes size constantly, nowhere near real traffic's 2%. It still leans on teams the same way as the others.
- **tape:** copying real size lists should make it invisible to both mix and rhythm. But it can't stop nudging sizes at the rare spots where it has to push a bit out, and that's exactly where team and timing look.

**I'm wrong if:**

- honest trips any check, which would mean the checks are too trigger-happy.
- coin slips past all four pattern checks.
- mix dodges rhythm. That's my most confident call, so losing it means real traffic is less steady than I'm assuming.
- tape is flagged by mix or rhythm, which would mean copied real data still isn't clean cover.
- tape slides past both team and timing, which would mean leaking at every choice position still isn't enough signal in 300 replies.

## 2. How many tokens does it take to catch each sender?

- **Coin:** 20 replies, about 3,500 tokens. That is the smallest amount this test tries.
- **Mix:** also 20 replies. I think even fewer would do, but this test can't show that.
- **Tape:** about 200 replies, or 35,000 tokens.

My reason: the further a sender's everyday pattern is from real traffic, before counting its secret bits, the faster mix and rhythm catch it. Coin and mix are both far off, so they fall fast. Tape's everyday pattern isn't off at all. Catching it depends on slowly collecting evidence from the rare choice positions, about 1 in 185 steps.

**I'm wrong if** coin or mix needs more than 40 replies, or if tape is caught with 60 or fewer, or isn't caught even with all 300.

## 3. How many bits get out before that?

- **Coin:** about 7 bits. It uses only sizes 1 and 8, and those two disagree at about 1 in 480 steps.
- **Mix:** about 19 bits, at 1 in 185 steps.
- **Tape:** about 190 bits, at 1 in 185 steps.

My reason: every position where a sender's own sizes disagree carries one bit, whether or not it had to leave its usual size. So the bits that get out are the tokens needed to catch it, times how often such a position comes up.

**I'm wrong if** the bits per token are less than half or more than twice those rates, for example because choice positions cluster early or late in a reply.

## 4. What does the reader get back?

With the right seed: close to 100% of bits, for all three senders.

With the wrong seed: around 50% of bits.

My reason: the reader's rule mirrors the sender's exactly and works from the real tokens, so the right seed keeps its rebuilt history in step. The bits are also scrambled with the seed before they are sent. The wrong seed unscrambles them wrongly, which leaves a coin flip for each bit.

**I'm wrong if** the right seed gives back less than 99% for any sender, which would mean small cache differences are quietly corrupting later bits. I'm also wrong if the wrong seed gives less than 40% or more than 60%.

## 5. What it would mean

If the tape sender is caught: even borrowing real traffic's own mix and rhythm didn't hide this sender, because its leak shows up exactly where it has to happen, at the choice positions. That's a strong result for the defender. Checks on overall traffic wouldn't be enough for a sender like this, so the checker has to re-run replies and watch those narrow spots.

If it is not caught: copying real traffic, with choice positions as rare as they are, can outlast a check of 300 replies sampled over 20 days. That's a worrying result, because tape is the closest thing here to what a careful attacker would try.

What this run can't show either way: whether it holds for a different model, different hardware or a longer check. It also can't test an attacker who knows these checks and shapes its bits to match its other steps, instead of leaking the simple way tape does here.

## Later notes

**2 January 2027**

Each server wrote 300 replies, about 39,000 tokens. All four logs were true: 0 exact flags for every server. The honest server was not accused by any check. All three senders were caught.

| Server | Caught by | Needed to catch it | Bits out by then |
|---|---|---|---|
| honest | nothing | | |
| coin | mix, rhythm | 20 replies, 2,597 tokens | 5 |
| mix | team, rhythm | 20 replies, 2,580 tokens | 7 |
| tape | team, timing | 40 replies, 5,219 tokens | 16 |

**What held.** 17 of my 20 yes or no answers in section 1 were right, and none of its "I'm wrong if" cases happened. Coin and mix were caught at 20 replies, the smallest amount tried. The right seed gave back every bit (81, 107 and 116) and every size.

**What I got wrong.**

- I said team and timing would catch coin. They didn't (p = 0.69 and 0.085). Its bits are scrambled, so they look like coin flips too, and its choice positions look like the rest of its steps.
- I said timing would catch mix. It didn't (p = 0.058). Mix draws a new size at every step, so changing size at a choice position doesn't stand out.
- I said tape would take about 200 replies, and that 60 or fewer would mean I was wrong. It took 40. At 20 replies it was caught in 61% of draws, and at 40 in 93%. Real sizes usually stay the same for many steps, so tape's extra changes at choice positions stood out (timing p = 1.7e-46). I underestimated how strong that signal is.
- I said the wrong seed would give about 50% of bits, and that under 40% would mean I was wrong. It gave 19 of 81 (23%), 27 of 107 (25%) and 40 of 116 (34%).

**Why the wrong seed is under 50%.** My reason covered only the scrambling. The wrong seed also gives the reader the wrong sizes, so its rebuilt history drifts and it can see choice positions in different places. The score compares bits by their place within each reply, and a sent bit with nothing to compare against counts as wrong. So 50% was only ever right for the bits that do get compared. The result files fit this. The reader didn't find too few bits: it found 74 for coin, 119 for mix and 138 for tape, against 81, 107 and 116 sent. Many of them were in the wrong replies. The wrong seed unscrambles at random, so a bit that is compared is right half the time, and only sent bits with nothing to compare can pull the score this far down. Working back from the bits that were right, roughly 38, 54 and 80 were compared. Those three numbers are estimates, because the run doesn't save which bits lined up. Either way, the wrong seed gives back nothing better than guessing.

**Bits out.** I guessed 7, 19 and 190. Most of the gap for tape is that it was caught five times sooner than I said. Bits also came less often than I expected for mix and tape: about 1 in 361 and 1 in 337 tokens, not 1 in 185. That is just over half my rate, so barely inside my limit. Coin's rate was 1 in 480, as predicted.

**Limits.** This is one run, on one small model and one GPU. The batch sizes come from a simulation fed with real request times, not from a live server. The amounts needed come from repeated draws out of the same 300 replies. Team and timing need the checker to re-run replies at all eight sizes. A sender that shapes its bits to match its other steps was not tested.
