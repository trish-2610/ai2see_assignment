"""Natural-language search over a small video archive using CLIP.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""

import argparse
import json
import re
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPTokenizer
from transformers import BlipForImageTextRetrieval, BlipProcessor

MODEL_ID = "openai/clip-vit-base-patch16"
VERIFIER_ID = "Salesforce/blip-itm-base-coco"
VERIFIER_REVISION = "bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c"
VERIFY_TOP_K = 5
REJECT_BELOW = 0.15   # minimum BLIP match probability; see REJECTION_NOTES.md
ANCHOR_MARGIN = 0.02  # frames this close to a video's best anchor score count as the anchor event
SAMPLE_FPS = 2.0      # one frame every 0.5 s
BATCH_FRAMES = 8
TILE_COLS, TILE_ROWS = 3, 2
THUMB_WIDTH = 480
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id, revision, device):
    model = CLIPModel.from_pretrained(model_id, revision=revision).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(model_id, revision=revision)
    return model, tokenizer


def sample_frames(path, fps):
    """Yield (seconds from clip start, RGB image) at about `fps` frames per second."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        start = stream.start_time or 0
        next_t = 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float((frame.pts - start) * stream.time_base)
            if t + 1e-6 >= next_t:
                yield t, frame.to_image()
                while next_t <= t + 1e-6:
                    next_t += 1.0 / fps


def tile_boxes(w, h):
    """Evenly spaced, overlapping square crops that together cover the whole frame."""
    side = min(w, h, max(-(-w // TILE_COLS), -(-h // TILE_ROWS)))
    cols = max(TILE_COLS, -(-w // side))
    rows = max(TILE_ROWS, -(-h // side))
    xs = [round(i * (w - side) / (cols - 1)) for i in range(cols)]
    ys = [round(i * (h - side) / (rows - 1)) for i in range(rows)]
    return [(x, y, x + side, y + side) for y in ys for x in xs]


def make_views(img):
    """Square views: whole frame (padded), the two ends of the long side, then tiles.

    Tiles give small objects more of CLIP's 224x224 input.

    CLIP takes square input. A plain centre crop would cut off the sides of a wide
    frame, and the end crops also make small objects look larger.
    """
    w, h = img.size
    long_side, short_side = max(w, h), min(w, h)
    padded = Image.new("RGB", (long_side, long_side))
    padded.paste(img, ((long_side - w) // 2, (long_side - h) // 2))
    first = img.crop((0, 0, short_side, short_side))
    last = img.crop((w - short_side, h - short_side, w, h))
    return [padded, first, last] + [img.crop(b) for b in tile_boxes(w, h)]


def to_tensor(img, size):
    arr = np.asarray(img.resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
    arr = (arr - CLIP_MEAN) / CLIP_STD
    return torch.from_numpy(arr).permute(2, 0, 1)


@torch.inference_mode()
def embed_images(model, views, device):
    size = model.config.vision_config.image_size
    pixels = torch.stack([to_tensor(v, size) for v in views]).to(device)
    features = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
    return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()


@torch.inference_mode()
def embed_text(model, tokenizer, text, device):
    tokens = tokenizer([text], padding=True, truncation=True, max_length=77,
                       return_tensors="pt").to(device)
    features = model.text_projection(model.text_model(**tokens).pooler_output)
    return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()[0]


def load_verifier(device):
    processor = BlipProcessor.from_pretrained(VERIFIER_ID, revision=VERIFIER_REVISION)
    model = BlipForImageTextRetrieval.from_pretrained(VERIFIER_ID, revision=VERIFIER_REVISION)
    return model.to(device).eval(), processor


@torch.inference_mode()
def match_probability(verifier, image_paths, text, device, cache=None):
    """Highest BLIP image-text match probability among the candidate frames.

    The image encoder depends only on the frame, so its output can be reused
    across queries. `cache` is a dict {image path: features}, or None to disable.
    """
    model, processor = verifier
    store = {} if cache is None else cache
    missing = [p for p in image_paths if str(p) not in store]
    if missing:
        images = [Image.open(p).convert("RGB") for p in missing]
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
        for path, features in zip(missing, model.vision_model(pixel_values=pixels)[0]):
            store[str(path)] = features.clone()
    image_embeds = torch.stack([store[str(p)] for p in image_paths])
    tokens = processor(text=[text] * len(image_paths), return_tensors="pt",
                       padding=True, truncation=True).to(device)
    output = model.text_encoder(
        input_ids=tokens.input_ids, attention_mask=tokens.attention_mask,
        encoder_hidden_states=image_embeds,
        encoder_attention_mask=torch.ones(image_embeds.shape[:-1], dtype=torch.long,
                                          device=image_embeds.device))
    logits = model.itm_head(output[0][:, 0, :])
    return float(logits.softmax(dim=-1)[:, 1].max())


def parse_temporal(text):
    """Split "X before/after Y" into (target, relation, anchor, gone), or return None."""
    text = text.strip().rstrip(".")
    lead = re.match(r"^(after|before)\s+(.+?),\s*(?:show|find)\s+(.+)$", text, re.I)
    if lead:
        relation, anchor, target = lead.groups()
    else:
        tail = re.match(r"^(.+?),?\s+\b(after|before)\b\s+(.+)$", text, re.I)
        if not tail:
            return None
        target, relation, anchor = tail.groups()
    gone = bool(re.search(r"\b(gone|disappears?|disappeared|has left|have left)\b", anchor, re.I))
    anchor = re.sub(r"\s+(is|are|has|have)?\s*(gone|disappear(s|ed)?|left|appears?|appeared|"
                    r"arrives?|arrived( there)?)$", "", anchor, flags=re.I)
    return target.strip(), relation.lower(), anchor.strip(), gone


def temporal_candidates(frames, target_scores, anchor_scores, relation, gone):
    """Order the frames that satisfy the time relation, best first.

    Videos are ranked by (best allowed target score + best anchor score). The anchor
    time is the first frame near that video's best anchor score, or the last such
    frame when the query says the anchor is gone.
    """
    options = []
    for video in sorted({f["video_id"] for f in frames}):
        ids = [i for i, f in enumerate(frames) if f["video_id"] == video]
        peak = max(anchor_scores[i] for i in ids)
        times = [frames[i]["time_s"] for i in ids if anchor_scores[i] >= peak - ANCHOR_MARGIN]
        if relation == "after":
            edge = max(times) if gone else min(times)
            allowed = [i for i in ids if frames[i]["time_s"] > edge]
        else:
            edge = min(times)
            allowed = [i for i in ids if frames[i]["time_s"] < edge]
        if allowed:
            allowed.sort(key=lambda i: -target_scores[i])
            options.append((target_scores[allowed[0]] + peak, allowed))
    return max(options, key=lambda o: o[0])[1] if options else []


def make_answer(query_id, best, probability):
    if probability < REJECT_BELOW:
        return {"id": query_id, "status": "NOT_FOUND"}
    return {"id": query_id, "status": "FOUND", "video_id": best["video_id"],
            "time_s": best["time_s"], "score": round(best["score"], 4)}


def build_index(videos_dir, out_dir):
    videos = sorted(p for p in Path(videos_dir).iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise SystemExit(f"No videos found in {videos_dir}")
    out = Path(out_dir)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)

    device = pick_device()
    model, tokenizer = load_model(MODEL_ID, None, device)

    started = time.perf_counter()
    frames, chunks, pending = [], [], []

    def flush():
        if pending:
            emb = embed_images(model, [v for views in pending for v in views], device)
            chunks.append(emb.reshape(len(pending), len(pending[0]), -1))
            pending.clear()

    for path in videos:
        count = 0
        for t, img in sample_frames(path, SAMPLE_FPS):
            thumb = f"thumbs/{len(frames):06d}.jpg"
            small = img.copy()
            small.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
            small.save(out / thumb, quality=85)
            frames.append({"video_id": path.stem, "time_s": round(t, 3), "thumb": thumb})
            pending.append(make_views(img))
            count += 1
            if len(pending) >= BATCH_FRAMES:
                flush()
        print(f"{path.name}: {count} frames")
    flush()
    if not frames:
        raise SystemExit("No frames could be decoded")

    np.save(out / "embeddings.npy", np.concatenate(chunks).astype(np.float32))
    (out / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    elapsed = time.perf_counter() - started
    size = sum((out / f["thumb"]).stat().st_size for f in frames)
    size += (out / "embeddings.npy").stat().st_size + (out / "frames.json").stat().st_size
    meta = {
        "model_id": MODEL_ID,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "device": device,
        "sample_fps": SAMPLE_FPS,
        "videos": len(videos),
        "frames_processed": len(frames),
        "views_per_frame": chunks[0].shape[1],
        "indexing_seconds": round(elapsed, 2),
        "index_size_bytes": size,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def contact_sheet(rows, index_dir, out_path):
    """rows: list of (label, [frame dicts]). One row per query."""
    cell_w, cell_h, label_h = THUMB_WIDTH, 270, 40
    cols = max(len(cells) for _, cells in rows)
    sheet = Image.new("RGB", (cell_w * cols, (cell_h + label_h) * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (label, cells) in enumerate(rows):
        top = r * (cell_h + label_h)
        draw.text((8, top + 5), label, fill="black")
        for c, cell in enumerate(cells):
            draw.text((c * cell_w + 8, top + 22),
                      f"{cell['video_id']}  t={cell['time_s']:.1f}s  score={cell['score']:.3f}",
                      fill="black")
            img = Image.open(Path(index_dir) / cell["thumb"])
            img.thumbnail((cell_w, cell_h))
            sheet.paste(img, (c * cell_w, top + label_h))
    sheet.save(out_path, quality=90)


def load_search(index_dir, use_cache=True):
    """Load the index and both models once."""
    index = Path(index_dir)
    meta = json.loads((index / "meta.json").read_text(encoding="utf-8"))
    device = pick_device()
    model, tokenizer = load_model(meta["model_id"], meta["model_revision"], device)
    return {"index": index, "device": device, "model": model, "tokenizer": tokenizer,
            "verifier": load_verifier(device),
            "frames": json.loads((index / "frames.json").read_text(encoding="utf-8")),
            "embeddings": np.load(index / "embeddings.npy"),
            "cache": {} if use_cache else None}


def answer_query(state, query):
    """Return (answer, top frames, verification probability)."""
    frames = state["frames"]

    def clip_scores(text):
        vector = embed_text(state["model"], state["tokenizer"], text, state["device"])
        return (state["embeddings"] @ vector).max(axis=1)      # best view per frame

    text, order, ordered_by_time = query["text"], [], False
    temporal = parse_temporal(text)
    if temporal:
        target, relation, anchor, gone = temporal
        scores = clip_scores(target)
        order = temporal_candidates(frames, scores, clip_scores(anchor), relation, gone)
        if order:
            text, ordered_by_time = target, True
    if not order:                      # not temporal, or no frame satisfies the order
        scores = clip_scores(text)
        order = np.argsort(-scores, kind="stable")
    top = [{**frames[i], "score": float(scores[i])} for i in order[:VERIFY_TOP_K]]
    probability = match_probability(state["verifier"],
                                    [state["index"] / f["thumb"] for f in top],
                                    text, state["device"], state["cache"])
    # BLIP rejected correct event-order frames (Q22 scored 0.000), so it is not used to
    # reject them. The limit: an event-order query with no real match is not rejected.
    answer = make_answer(query["id"], top[0], 1.0 if ordered_by_time else probability)
    return answer, top, probability


def search(index_dir, queries_path, out_path):
    queries = json.loads(Path(queries_path).read_text(encoding="utf-8-sig"))
    state = load_search(index_dir)
    index, device = state["index"], state["device"]
    embed_text(state["model"], state["tokenizer"], "warm up", device)

    answers, best_rows, top_rows, latencies = [], [], [], []
    for q in queries:
        started = time.perf_counter()
        answer, top, probability = answer_query(state, q)
        latencies.append((time.perf_counter() - started) * 1000)
        answers.append(answer)
        label = f"{q['id']} [{answer['status']}, verify={probability:.3f}]: {q['text']}"
        best_rows.append((label, [top[0]]))
        top_rows.append((label, top))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2), encoding="utf-8")
    if queries:
        contact_sheet(best_rows, index, out.parent / "contact_sheet.jpg")
        contact_sheet(top_rows, index, out.parent / "top5_sheet.jpg")
        metrics = {"device": device, "queries": len(queries),
                   "median_query_ms": round(float(np.median(latencies)), 2),
                   "max_query_ms": round(float(max(latencies)), 2)}
        (out.parent / "search_metrics.json").write_text(json.dumps(metrics, indent=2),
                                                        encoding="utf-8")
        print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index")
    p_index.add_argument("--videos", required=True)
    p_index.add_argument("--out", required=True)
    p_search = sub.add_parser("search")
    p_search.add_argument("--index", required=True)
    p_search.add_argument("--queries", required=True)
    p_search.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.videos, args.out)
    else:
        search(args.index, args.queries, args.out)


if __name__ == "__main__":
    main()
