# Notes

## Run record

| Item | Value |
|---|---|
| Model and revision | openai/clip-vit-base-patch16, 57c216476eefef5ab752ec549e440a49ae4ae5f3 |
| Device | cpu |
| Frames processed | 240 (2 videos, 3 views each) |
| Index size (bytes) | 9648767, including thumbnails |
| Indexing time (s) | 188.8 |
| Median warm query latency (ms) | 24.3 (max 84.87, over 5 queries) |

Warm query latency covers text encoding and ranking, not model loading.

## Visual check
The top frame for each of the 5 queries was viewed in `contact_sheet.jpg` and judged to
show the requested evidence. This is a manual check on 5 queries, not an accuracy estimate.

## One weak or surprising result
- Query: Q05, "a pedestrian walking left across the foreground after the bus and bicycle are gone".
- What was returned: V2 at 56.5 s, score 0.246 (lowest of the 5 top scores). The pedestrian
  is correct. Across the top-5 frames (49.5 to 57.5 s) their position moves steadily left.
- Why it is surprising: each frame is scored on its own, so the model cannot observe motion
  or the order of events.
- Explanation (hypothesis): the match comes from "pedestrian in the foreground". The words
  "left" and "after the bus and bicycle are gone" have little effect, and the answer is
  correct because of what happens to be in this clip.
- How to test it: run `queries_test.json`, which changes the direction and the order words.
  If "walking right" and "before" return about the same frames, the hypothesis is supported.
- Test result: not run yet, so the explanation is still a hypothesis.

## Checkpoint 2

**Baseline (3 views, 480 frames):** indexing 347.52 s, index 18192178 bytes.
Results are in `results/baseline/`.

**Miss investigated (Q08):** silver drink dispensers on a table near the gym bleachers.
All top-5 frames are from the V4 hallway, which has a table but no gym. The table by the
bleachers is in V3 and is very small in the frame.

**Hypothesis:** the dispensers cover too few pixels after resizing to 224x224, so the
word "table" matches the larger hallway table instead.

**Change:** add six overlapping square tiles (3 columns x 2 rows) to each frame.

**Prediction (written before running the change):** Q08's top result moves from V4 to V3.
Indexing time and embedding size grow by up to about 3 times. Scene-level queries could
get worse, because a small tile can match by accident.

**Result:** prediction supported for Q08. The top result moved from V4 17.0 s to V3 9.0 s,
where the table by the bleachers is visible. The first V3 frame moved from rank 74 to rank 1.
`evidence.json` counts any V3 frame as correct, because the table stays in view.
Full comparison: `results/comparison.md`; ranked frames: `results/baseline/top5_sheet.jpg`
and `results/after/top5_sheet.jpg`.

**Regression on Q01 to Q05:**
- Q01 got worse: V1 54.0 s (waiting room, correct) became V3 5.0 s (gym chairs, wrong), and
  all top-5 frames are now V3. The margin was already small in the baseline (0.279 for V1,
  with V3 frames at ranks 4 and 5). A likely cause, not yet tested: a tile showing only the
  rows of gym chairs matches "several rows of benches".
- Q02 and Q03 have the same top frame. Q04 and Q05 moved to other frames that still show
  the requested evidence.

**Other queries (manual view of the top frame):** Q11 is still wrong (nobody is bending over
a bag). Q12 does not clearly show anyone in light blue reaching. No hydrant is visible to me
in the Q07 frame. Tiles did not solve these.

**Cost:**

| Item | Before (3 views) | After (9 views) |
|---|---|---|
| Indexing time, 480 frames (s) | 347.52 | 871.55 (2.5 times) |
| Index size (bytes) | 18192178 | 24090418 (1.32 times) |

Query latency for the new index is in `results/after/search_metrics.json`.

**Next idea (not tested):** combine the whole-frame score with the best tile score, so that
one matching tile cannot outweigh the scene as a whole.
