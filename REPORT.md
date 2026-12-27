# Final report

## System
- Index: CLIP ViT-B/16, 2 frames per second, 9 views per frame (whole, two ends, six tiles).
- Search: cosine similarity on the best view; BLIP ITM checks CLIP's top 5 frames and returns
  NOT_FOUND below 0.15.
- Event order: "X before/after Y" is split into target and anchor; the target frame must be on
  the correct side of the anchor in the same video.

## Measured improvement: cache BLIP image features
The bottleneck was running the BLIP image encoder on the same frames again and again. Its
output depends only on the frame, so it is now kept in memory during a run.

Same CPU (6 torch threads), index, 24 queries, 1 warm-up and 3 timed passes. Baseline is
`bench.py --no-cache`. Times include CLIP ranking and BLIP verification.

| Measure | Baseline | With cache |
|---|---|---|
| Warm median per query (ms) | 4284.3 | 646.5 |
| Warm p95 per query (ms) | 5498.1 | 4312.7 |
| Cold start to first answer (s) | 14.19 | 14.90 |
| Cache memory | 0 | 171.9 MB (97 frames) |

Index (unchanged): 480 frames, 871.55 s to build, 24,090,418 bytes.

The answers were identical with and without the cache. Limits:
- The warm figures are for repeated queries in one process. Within a single pass of 24 queries,
  only 23 of 120 candidate frames are repeats, so one `search` run gains much less.
- p95 stays high because uncached frames still need the image encoder.
- The cache is not saved to disk and has no size limit.

`bench_*.json` were measured before event-order answers stopped being rejected. That change
affects which status is returned, not what is computed.

## Failure 1: spatial relation ignored (Q21, V2 39.0 s)
"A pedestrian in dark clothes to the left of the red SUV." The returned frame shows a
pedestrian to the **right** of the SUV. Likely cause: CLIP matches the objects and colours but
not their positions. Test: swap "left" for "right" and compare the returned frames.

## Failure 2: false match (Q14, V3 52.5 s)
"A cyclist riding across the gym floor." The returned frame shows a person walking, with no
bicycle, and BLIP scored it 0.678. It is the same frame returned for Q24, a walking person.
Likely cause: "gym floor" and a moving person outweigh the word "cyclist". Test: run an object
detector for a bicycle on the candidate frames.

## Other limits
- Rejection is weak: of the clearly absent Q14, Q16, Q18 and Q20, only Q16 is rejected.
- Genuine matches lost to rejection include Q17 and Q15.
- The threshold and the event-order exception were chosen on public queries, with no held-out
  test.
- Event-order parsing is pattern based and does not check that the anchor event exists.

Correctness judgements were made by viewing the returned frames, not from annotations.
