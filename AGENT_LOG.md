# Agent log

Instruction: Build the Checkpoint 1 baseline with the required `index` and `search` commands.

Check: The agent's workspace could not download the CLIP weights, so it only tested the
commands there with a random stand-in model. I then ran the real model on the real videos
(CPU) and viewed `contact_sheet.jpg` and `top5_sheet.jpg`. The agent also checked crops of
Q04 (seated on the pink bench) and Q05 (position moves left over time).

Decision: Keep this baseline for Checkpoint 1. A correct Q05 answer is not treated as
proof of temporal understanding; `queries_test.json` is provided to test this.
