# Checkpoint 3: when to return NOT_FOUND

## Rule
CLIP ranks frames as before. BLIP (`Salesforce/blip-itm-base-coco`) then scores the query
against CLIP's top 5 frames. If the highest match probability is below 0.15, the answer is
NOT_FOUND. Otherwise the CLIP top frame and CLIP score are returned unchanged.

## Why not a CLIP score cutoff
Q18 (yellow helmet, not visible in the returned frames) scores 0.310 in CLIP, higher than
Q17 (handbag, visible) at 0.306.

## How the threshold was chosen
By looking at the BLIP scores of all 20 queries and the returned frames. Any value from 0.09
to 0.24 gives the same decisions on these 20. There is **no held-out evaluation**: every
query was visible when choosing, so the results below are optimistic.

## Results on all 20 queries
Baseline returns FOUND for all 20. Visibility judgements are manual, from the returned frames.

| Query | BLIP | Updated | Note |
|---|---|---|---|
| Q01 | 0.061 | NOT_FOUND | baseline frame was wrong (gym) |
| Q02 | 0.903 | FOUND | correct |
| Q03 | 0.971 | FOUND | correct |
| Q04 | 0.289 | FOUND | correct |
| Q05 | 0.246 | FOUND | correct |
| Q06 | 0.011 | NOT_FOUND | unsure; a genuine match may be lost |
| Q07 | 0.081 | NOT_FOUND | hydrant not visible in the returned frame |
| Q08 | 0.958 | FOUND | correct |
| Q09 | 0.968 | FOUND | correct |
| Q10 | 1.000 | FOUND | correct |
| Q11 | 0.004 | NOT_FOUND | baseline frame was wrong |
| Q12 | 0.814 | FOUND | action not clearly visible |
| Q13 | 0.783 | FOUND | action not verified from one frame |
| Q14 | 0.678 | FOUND | **false match kept** (no cyclist in gym) |
| Q15 | 0.006 | NOT_FOUND | frame was wrong, but the sign exists in V1: genuine match lost |
| Q16 | 0.036 | NOT_FOUND | false match rejected (bus is white) |
| Q17 | 0.005 | NOT_FOUND | **genuine match lost** |
| Q18 | 0.974 | FOUND | **false match kept** (no helmet) |
| Q19 | 0.003 | NOT_FOUND | not confirmed whether the event is there |
| Q20 | 0.563 | FOUND | **false match kept** (no red bicycle by the bench) |

## Summary
- Clearly absent queries (Q14, Q16, Q18, Q20): 1 of 4 rejected.
- Genuine matches lost: Q17, Q15, and possibly Q06 and Q19.
- This is a weak result. BLIP gives high scores when most of a description is present
  (gym, hallway, bench) but the key detail is wrong.

## Cost
Scoring 20 queries with BLIP took about 150 s on CPU, including CLIP ranking.

## Next step (not tested)
Check the key object or colour separately with an object detector, and tune on labelled
queries that are kept apart from the test queries.
