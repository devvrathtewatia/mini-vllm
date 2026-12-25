# Predictions for the final layer follow-up

Written before any run of `study/final_layer_followup.py`. Claude wrote the setup and evidence sections and the questions. The predictions and reasons are mine.

**Setup for all of them:** the pilot again, with the same model (Qwen2.5-0.5B, float16, RTX 3050), prompts, fed tokens and batch sizes 1 to 16. Only the scoring in the last layer varies. Each hidden state is scored in float16 as before, in float16 with a fixed batch shape, and in float32 with that fixed shape.

**What I had already seen, from the pilot (`study/results/pilot`):**

- 126 of 20,688 positions changed token at some batch size. All 126 had an exact tie between the top two scores at some size.
- 217 positions had a tie at some size, and 91 of them never changed token.
- When a changed position was tied, the lower of the two token IDs seen there was the one picked.
- Scores mostly move in steps of 1/64. The untied side usually leads by one step.
- The top score differed from batch size 1 at some size at 18,655 of 20,688 positions, by up to 0.078.

## 1. Hidden states

I predict that the hidden state differs from batch size 1 at some size at all 20,688 positions, because the top score already differed at 18,655 of them despite rounding to 1/64, which hides small changes.

**I'm wrong if** it differs at fewer than 20,600 positions.

## 2. Float16 with a fixed shape

I predict that 100 of the 126 changes still happen, because I expect most of the noise to come from the hidden states.

**I'm wrong if** it is below 80 or above 120.

## 3. Float32 with a fixed shape

I predict that 55 of the 126 changes still happen, because exact ties mostly disappear, so a token changes only if the sign of the top-two margin really flips.

**I'm wrong if** it is below 30 or above 90.

## 4. New changes in float32

I predict that float32 shows 40 changes at positions outside the 126, nearly all among the 91 positions that were tied but never changed. There, the usual winner probably had the lower token ID, so the tie rule hid any movement. If the two groups have similar margins, their sign-flip rates should match (55/126 is about 40/91).

**I'm wrong if** it is below 20 or above 65, or if more than 10 of these changes fall outside the 217 positions that had a tie.

## 5. What it means for hiding data

If number 3 is right, a server that hides data by choosing batch sizes would still have a channel, only a somewhat smaller one, because higher-precision scoring removes the ties but not the batch-dependent hidden states. Numbers 3 and 4 together give 95 changed positions instead of 126. At one bit each, 1 byte would take about 1,700 tokens instead of about 1,300.

Closing the channel would take control of the batch shape through the whole forward pass, or a verifier that flags near-zero margins and bounds what they could carry. This experiment does not test either one.

## Later notes

Nothing above this line changes after the run. Later thoughts go here, with a date.
