"""MPI search benchmark (requirement 8).

Runs the same authorised candidate corpus and matching algorithm for 1/2/4 (and
optionally 8) ranks, at least three trials each, and reports median wall-clock
time, speedup S = T1/Tp, efficiency E = S/p * 100 % and load balance.

    python scripts/bench_mpi.py --trials 3 --ranks 1,2,4

Writes data/benchmarks/mpi_search_<ts>.json (shown on /benchmarks) plus a CSV
and a Markdown table.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import numpy as np                                            # noqa: E402
from PIL import Image                                         # noqa: E402

from wallet.config import DATA_DIR, SIMILARITY_THRESHOLD        # noqa: E402
from wallet.hashing import phash64, sha256_bytes                # noqa: E402
from wallet.sources import build_corpus                         # noqa: E402
from wallet.search import mpi_runtime, run_search               # noqa: E402

BENCH_DIR = DATA_DIR / "benchmarks"


def _query_images(count: int, size: int = 384):
    rng = np.random.default_rng(20261202)
    queries = []
    for i in range(count):
        arr = np.zeros((size, size, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:size, 0:size]
        arr[..., 0] = (xx * 255 // size)
        arr[..., 1] = (yy * 255 // size)
        arr[..., 2] = ((np.sin(xx / 17.0) + 1) * 110).astype(np.uint8)
        noise = rng.integers(0, 40, (size, size, 3), dtype=np.uint8)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "RGB")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=92)
        raw = buf.getvalue()
        queries.append({
            "id": f"bench{i}",
            "sha256": sha256_bytes(raw),
            "phash": phash64(img),
            "image": img,
            "raw_bytes": raw,
            "ext": ".jpg",
        })
    return queries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--ranks", default="1,2,4")
    parser.add_argument("--queries", type=int, default=4)
    args = parser.parse_args()

    rank_list = [int(r) for r in args.ranks.split(",") if r.strip()]
    if 1 not in rank_list:
        rank_list.insert(0, 1)

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    corpus_dir = BENCH_DIR / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    queries = _query_images(args.queries)
    corpus = build_corpus(corpus_dir, queries, ["surface", "social", "deep"], seed=424242)
    candidates = corpus["candidates"]
    fingerprints = [{"id": q["id"], "sha256": q["sha256"], "phash": q["phash"]} for q in queries]
    print(f"corpus: {len(candidates)} candidates, {args.queries} query images, "
          f"{args.trials} trial(s) per configuration")

    rows = []
    baseline = None
    transport = ""
    for ranks in rank_list:
        times, imbalances, rank_fill = [], [], []
        for trial in range(args.trials):
            out = run_search(candidates, fingerprints, SIMILARITY_THRESHOLD, ranks)
            transport = out["transport"]
            times.append(out["timings"]["wall_s"])
            work = [r["work_seconds"] for r in out["rank_stats"]]
            if work and max(work) > 0:
                imbalances.append((max(work) - min(work)) / max(work) * 100.0)
            rank_fill.append([r["candidates"] for r in out["rank_stats"]])
            print(f"  ranks={ranks} trial={trial + 1} wall={times[-1]:.3f}s "
                  f"matches={len(out['matches'])}")
        median = statistics.median(times)
        if ranks == 1:
            baseline = median
        speedup = (baseline / median) if baseline else 0.0
        efficiency = (speedup / ranks * 100.0) if ranks else 0.0
        counts = rank_fill[0] if rank_fill else []
        spread = (f"{min(counts)}–{max(counts)}" if counts else "—")
        rows.append([
            ranks,
            f"{median:.3f}",
            f"{min(times):.3f}",
            f"{max(times):.3f}",
            f"{speedup:.2f}",
            f"{efficiency:.1f}",
            f"{statistics.median(imbalances):.1f}" if imbalances else "0.0",
            spread,
        ])

    columns = ["ranks", "median wall (s)", "min (s)", "max (s)", "speedup S",
               "efficiency E (%)", "load imbalance (%)", "candidates per rank"]
    header = (f"{'ranks':>5} {'median':>9} {'speedup':>8} {'efficiency':>11} "
              f"{'imbalance':>10}")
    print("\n" + header)
    for r in rows:
        print(f"{r[0]:>5} {r[1]:>9} {r[4]:>8} {r[5]:>11} {r[6]:>10}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "title": "MPI distributed search benchmark",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": {
            "trials per configuration": args.trials,
            "corpus candidates": len(candidates),
            "query images": len(queries),
            "transport": transport,
            "mpi launcher": mpi_runtime() or "none",
            "similarity threshold": SIMILARITY_THRESHOLD,
        },
        "columns": columns,
        "rows": rows,
        "notes": [
            ("Transport is '" + transport + "'. "
             + ("Genuine MPI run under " + mpi_runtime() + "."
                if transport == "mpi-mpi4py"
                else "No MPI runtime was available: identical partitioning and matching ran in a "
                     "process pool, so these figures characterise the parallel decomposition and "
                     "process-start overhead, not an MPI fabric.")),
            "T1 is the median of the 1-rank configuration; S = T1/Tp; E = S/p x 100%.",
            "Load imbalance = (max rank busy time - min rank busy time) / max rank busy time.",
            "Wall clock includes partition construction, result collection and process start-up.",
        ],
    }
    (BENCH_DIR / f"mpi_search_{ts}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(BENCH_DIR / f"mpi_search_{ts}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        writer.writerows(rows)
    md = ["| " + " | ".join(columns) + " |",
          "|" + "|".join(["---"] * len(columns)) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (BENCH_DIR / f"mpi_search_{ts}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nreport written: {BENCH_DIR / f'mpi_search_{ts}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
