# Changelog

## Checkpoint 1
- CLIP retrieval baseline: 2 fps sampling, three views per frame, saved index.

## Checkpoint 2
- Searches four videos. Added six overlapping tiles per frame (3 views to 9).
- Added `tests/test_views.py` and `compare.py`.

## Checkpoint 3
- `search` now verifies CLIP top-5 frames with BLIP and can return NOT_FOUND (see REJECTION_NOTES.md).

## Checkpoint 4
- Handles "X before/after Y" queries by ordering frames within one video.
- Caches the BLIP image-encoder output per frame during a search run.
- Added `bench.py`, temporal and cache tests.
- Event-order answers are no longer rejected by BLIP. Report in REPORT.md.
