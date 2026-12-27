# Agent log

**Instruction:** Build the Checkpoint 1 baseline with the required `index` and `search` commands.

**Check:** The agent's workspace could not download the CLIP weights, so it only tested the
commands there with a random stand-in model. I then ran the real model on the real videos
(CPU) and viewed `contact_sheet.jpg` and `top5_sheet.jpg`. The agent also checked crops of
Q04 (seated on the pink bench) and Q05 (position moves left over time).

**Decision:** Keep this baseline for Checkpoint 1. A correct Q05 answer is not treated as
proof of temporal understanding; `queries_test.json` is provided to test this.

## Checkpoint 2

**Instruction:** Improve small-object retrieval without changing the interface.

**Check:** Froze the baseline and saved its results on Q01 to Q13 before the change. Then
compared ranked frames: Q08 evidence rank went from 74 to 1, and Q01 became wrong.

**Decision:** Keep the tiles, and report the Q01 regression and the higher indexing cost.

## Checkpoint 3

**Instruction:** Return NOT_FOUND for requests with no matching evidence.

**Check:** Saved the baseline first, then scored all 20 queries with BLIP. It still accepted
Q14, Q18 and Q20, which are absent, and rejected Q17, which is present.

**Decision:** Add the BLIP threshold, and report it as a weak rule without held-out evaluation.
