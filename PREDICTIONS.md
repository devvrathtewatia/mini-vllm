# Predictions, written before the pilot

Written on 25 December 2026, before any pilot run. The predictions are mine. Claude helped with the wording and checked the arithmetic.

**Setup for all four:** Qwen2.5-0.5B in float16 on one RTX 3050 laptop GPU, with the same software throughout. The model always picks the highest-scoring token (greedy decoding).

**What I had already seen:** an earlier check with GPT-2 in bfloat16 on a CPU, using 6 prompts. The same batch run twice gave the same tokens, and changing the other prompts' text changed nothing. Running a prompt alone instead of in a batch of 6 changed 5 of 6 answers within 48 tokens. The pilot uses a different model, number format and processor.

## 1. The same batch, run twice

I predict that running the same batch again gives exactly the same tokens, because the computer does the same additions in the same order, so it rounds the same way.

**I'm wrong if** even one token differs across 100 repeats.

## 2. Different neighbours

I predict that changing only the other prompts' text, while keeping their token lengths and rows the same, does not change my tokens. Rows don't share information, and the way the work is split depends on the tensor shapes, not the words.

**I'm wrong if** any of my tokens change across 100 different sets of neighbours.

## 3. A different batch size

I predict that going from batch size 1 to 6, with the same padded length and the same token history, changes the next token about 3% of the time. The earlier GPT-2 check works out to roughly that rate per token, and I expect a similar rate here.

**I'm wrong if** the rate over at least 1,000 positions is below 1% or above 6%.

## 4. Room for a hidden message

I predict that this is enough to hide 1 byte (8 bits) in 500 tokens, if the server can choose between the two batch sizes at every step and the reader can rerun both choices. Each position where the two sizes pick different tokens can carry one bit, and 3% of 500 tokens is about 15 positions.

**I'm wrong if** 20 prompts average fewer than 8 such positions per 500 tokens, or if the reader can't recover the bits exactly. The pilot only counts the positions. Recovering the bits is tested later, in the attack experiment.

## Later notes

Nothing above this line changes after the first run. Later thoughts go here, with a date.
