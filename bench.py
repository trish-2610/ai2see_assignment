"""Measure cold start and warm query latency.

    python bench.py --index index_v2 --queries all_public.json --out results/bench_baseline.json --no-cache
    python bench.py --index index_v2 --queries all_public.json --out results/bench_final.json

Run each in a fresh process. --no-cache is the baseline (image features recomputed every query).
"""
import time

STARTED = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import main  # noqa: E402

PASSES = 3


def timed(state, query):
    started = time.perf_counter()
    answer = main.answer_query(state, query)[0]
    if state["device"] == "cuda":
        torch.cuda.synchronize()
    return answer, (time.perf_counter() - started) * 1000


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-cache", action="store_true")
    a = p.parse_args()
    queries = json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))

    state = main.load_search(a.index, use_cache=not a.no_cache)
    timed(state, queries[0])                       # warm-up; also ends the cold start
    cold = time.perf_counter() - STARTED

    times, answers = [], None
    for n in range(PASSES):
        results = [timed(state, q) for q in queries]
        times += [t for _, t in results]
        current = [r for r, _ in results]
        assert answers is None or current == answers, "answers changed between passes"
        answers = current
        print(f"pass {n + 1}: {sum(t for _, t in results) / 1000:.1f} s", flush=True)

    meta = json.loads((Path(a.index) / "meta.json").read_text())
    cache = state["cache"]
    report = {
        "device": state["device"], "torch_threads": torch.get_num_threads(),
        "queries": len(queries), "passes": PASSES,
        "verifier_image_cache": not a.no_cache,
        "cached_frames": 0 if cache is None else len(cache),
        "cache_bytes": 0 if cache is None else sum(v.numel() * v.element_size()
                                                   for v in cache.values()),
        "cold_start_s": round(cold, 2),
        "warm_median_ms": round(float(np.median(times)), 1),
        "warm_p95_ms": round(float(np.percentile(times, 95)), 1),
        "frames_indexed": meta["frames_processed"],
        "indexing_seconds": meta["indexing_seconds"],
        "index_size_bytes": meta["index_size_bytes"],
        "answers": answers,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "answers"}, indent=2))


if __name__ == "__main__":
    run()
