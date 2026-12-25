# Predictions, written before the pilot

Written on 25 December 2026, before any pilot run. Claude helped with the wording and checked the arithmetic.

**Corrected the same day, still before any pilot run.** My first version (commit bd6b310) predicted a 3% rate in number 3 and room for 1 byte in number 4. That rate came from a check that changed the padding as well as the batch size, so it was not evidence about batch size alone. Claude found the problem and suggested the new numbers in 3 and 4, and I agreed with them. Numbers 1 and 2 have not changed. A second edit, also before any pilot run, added the batch size 8 results below, which Claude had left out. It changed no prediction.

**Setup for all four:** Qwen2.5-0.5B in float16 on one RTX 3050 laptop GPU, with the same software throughout. The model always picks the highest-scoring token (greedy decoding).

**What I had already seen:** an earlier check with GPT-2 in bfloat16 on a CPU, using 6 prompts. The same batch run twice gave the same tokens, and changing the other prompts' text changed nothing. Running a prompt alone changed 5 of 6 answers within 48 tokens, but that also changed the padding. When only the batch size changed, 1 of 6 answers changed, and a separate test of sizes 1 and 6 found 0 changes in 1,024 positions. In that same test, batch size 8 did change the token at 79 of 1,024 positions (7.7%), while sizes 2, 3 and 5 changed none. In another test with 16 chat-style prompts, batch size 8 changed 0 of 512 tokens. The pilot uses a different model, number format and processor.

## 1. The same batch, run twice

I predict that running the same batch again gives exactly the same tokens, because the computer does the same additions in the same order, so it rounds the same way.

**I'm wrong if** even one token differs across 100 repeats.

## 2. Different neighbours

I predict that changing only the other prompts' text, while keeping their token lengths and rows the same, does not change my tokens. Rows don't share information, and the way the work is split depends on the tensor shapes, not the words.

**I'm wrong if** any of my tokens change across 100 different sets of neighbours.

## 3. A different batch size

I predict that going from batch size 1 to 6, with the same padded length and the same token history, changes the next token about 0.3% of the time, or 3 in every 1,000 positions. In the earlier check, 1 change in 6 answers of up to 48 tokens is roughly that rate, and the separate test saw none. Float16 rounds more finely than bfloat16, which should make changes rarer, but a GPU may split the work differently for each batch size, which could make them more common.

**I'm wrong if** the rate over at least 1,000 positions is below 0.05% or above 1%.

## 4. Room for a hidden message

I predict that this is not enough to hide even 1 byte (8 bits) in 500 tokens, if the server can only choose between batch sizes 1 and 6 at every step. Each position where the two sizes pick different tokens can carry one bit, and 0.3% of 500 tokens is only 1 or 2 positions.

**I'm wrong if** the pilot's 100 prompts average 8 or more such positions per 500 tokens. Answers in the pilot stop at 256 tokens, so the count is scaled up to 500. The pilot only counts the positions. Whether a reader can recover hidden bits is tested later, in the attack experiment.

## Later notes

Nothing above this line changes after the first run. Later thoughts go here, with a date.
