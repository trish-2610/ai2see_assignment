# Video moment search (Checkpoint 1)

Finds the moment in a set of videos that best matches a text query, using CLIP.

## Setup (Python 3.10+)

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # macOS / Linux:      source .venv/bin/activate
    pip install -r requirements.txt

Put the videos in `videos/` (V1.mp4, V2.mp4). They are not committed.

## Run

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

The first run downloads the model weights. Search also writes `contact_sheet.jpg`,
`top5_sheet.jpg` and `search_metrics.json` next to `answers.json`.

## Design

- Model: `openai/clip-vit-base-patch16`; the exact revision is saved in `index/meta.json`.
- Sampling: 2 frames per second. A person, bike or bus stays in view for about a second
  or more, so 0.5 s steps should rarely miss one, and two one-minute clips give only
  about 240 frames. Timestamps come from the video's presentation times.
- Views: each frame is embedded nine times (whole frame padded to square, two
  square end crops and six overlapping tiles) so small objects appear larger.
- Score: cosine similarity between the query and the frame's best view. It ranks
  frames; it is not a probability.
- `status` is `NOT_FOUND` when BLIP's best match probability on the top 5 frames is below 0.15.
  The first search downloads this second model. See REJECTION_NOTES.md for its limits.

## Known limits

- Frames are scored one at a time, so direction ("walking left"), motion and order
  ("after the bus is gone") are not understood.
- Very small or distant objects may be missed.

Data credit: see CREDIT.txt.

Test: `python -m unittest discover tests`

## Event order
"X before Y" and "X after Y" queries are split into two searches. The target frame must come
before or after the anchor event in the same video. These answers are not rejected by BLIP.
See REPORT.md for measurements and limits.

## Benchmark

    python bench.py --index index_v2 --queries all_public.json --out results/bench_baseline.json --no-cache
    python bench.py --index index_v2 --queries all_public.json --out results/bench_final.json
