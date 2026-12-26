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
