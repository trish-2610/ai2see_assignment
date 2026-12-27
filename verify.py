"""Second-stage check: how well do CLIP's top frames really match each query? (BLIP ITM)

    python verify.py --index index_v2 --queries queries_all.json queries_stage3.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import BlipForImageTextRetrieval, BlipProcessor

import main

VERIFIER_ID = "Salesforce/blip-itm-base-coco"
TOP_K = 5


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--queries", nargs="+", required=True)
    p.add_argument("--out", default="results/stage3_verify/scores.json")
    a = p.parse_args()

    index = Path(a.index)
    meta = json.loads((index / "meta.json").read_text())
    frames = json.loads((index / "frames.json").read_text())
    embeddings = np.load(index / "embeddings.npy")
    queries = [q for f in a.queries
               for q in json.loads(Path(f).read_text(encoding="utf-8-sig"))]

    device = main.pick_device()
    clip, tokenizer = main.load_model(meta["model_id"], meta["model_revision"], device)
    processor = BlipProcessor.from_pretrained(VERIFIER_ID)
    blip = BlipForImageTextRetrieval.from_pretrained(VERIFIER_ID).to(device).eval()

    rows, started = [], time.perf_counter()
    for q in queries:
        text = main.embed_text(clip, tokenizer, q["text"], device)
        clip_scores = (embeddings @ text).max(axis=1)
        top = np.argsort(-clip_scores, kind="stable")[:TOP_K]
        images = [Image.open(index / frames[i]["thumb"]).convert("RGB") for i in top]
        inputs = processor(images=images, text=[q["text"]] * len(images),
                           return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            probs = blip(**inputs).itm_score.softmax(dim=-1)[:, 1].cpu().tolist()
        best = frames[top[0]]
        rows.append({"id": q["id"], "video_id": best["video_id"], "time_s": best["time_s"],
                     "clip_score": round(float(clip_scores[top[0]]), 4),
                     "verify_score": round(max(probs), 4)})
        print(f"{q['id']}  clip={rows[-1]['clip_score']:.3f}  verify={rows[-1]['verify_score']:.3f}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"verifier": VERIFIER_ID,
                               "revision": blip.config._commit_hash, "top_k": TOP_K,
                               "seconds": round(time.perf_counter() - started, 2),
                               "scores": rows}, indent=2))


if __name__ == "__main__":
    run()
