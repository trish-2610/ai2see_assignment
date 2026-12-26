"""Compare two indexes on the same queries and evidence intervals (evaluation only).

    python compare.py --before index --after index_v2 --queries queries_all.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import main


def ranked(index_dir, queries):
    index = Path(index_dir)
    meta = json.loads((index / "meta.json").read_text())
    frames = json.loads((index / "frames.json").read_text())
    embeddings = np.load(index / "embeddings.npy")
    device = main.pick_device()
    model, tokenizer = main.load_model(meta["model_id"], meta["model_revision"], device)
    result = {}
    for q in queries:
        scores = (embeddings @ main.embed_text(model, tokenizer, q["text"], device)).max(axis=1)
        result[q["id"]] = [frames[i] for i in np.argsort(-scores, kind="stable")]
    return result


def first_rank(frames, spans):
    for rank, f in enumerate(frames, 1):
        if any(f["video_id"] == v and a <= f["time_s"] <= b for v, a, b in spans):
            return rank
    return None


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--evidence", default="evidence.json")
    p.add_argument("--out", default="results/comparison.md")
    a = p.parse_args()
    queries = json.loads(Path(a.queries).read_text())
    evidence = json.loads(Path(a.evidence).read_text())
    before, after = ranked(a.before, queries), ranked(a.after, queries)
    lines = ["| Query | Top-1 before | Top-1 after | Evidence rank before | Evidence rank after |",
             "|---|---|---|---|---|"]
    for q in queries:
        i = q["id"]
        b, n = before[i][0], after[i][0]
        spans = evidence.get(i)
        rb = first_rank(before[i], spans) if spans else "not labelled"
        ra = first_rank(after[i], spans) if spans else "not labelled"
        lines.append(f"| {i} | {b['video_id']} {b['time_s']}s | {n['video_id']} {n['time_s']}s | {rb} | {ra} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
