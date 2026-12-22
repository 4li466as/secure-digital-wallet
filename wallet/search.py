"""Search driver: real MPI when available, otherwise simulated ranks.

Transport selection
-------------------
* mpi4py importable AND mpiexec/mpirun on PATH -> `mpiexec -n P` running
  wallet.mpi_program (genuine MPI_Bcast/Scatterv/Gatherv).
* P == 1 and no MPI runtime -> in-process serial run (the T1 baseline).
* P > 1 and no MPI runtime -> `simulated-ranks`: the same partition and matching
  code executed in a process pool. This keeps the application demonstrable on a
  machine without an MPI install and is always labelled as simulated in the UI.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

from .scan_core import balanced_partition, deduplicate, scan_candidates


def mpi_runtime() -> str:
    """Return the MPI launcher path or '' when no runtime is installed."""
    try:
        import mpi4py  # noqa: F401
    except Exception:
        return ""
    for name in ("mpiexec", "mpirun"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def _chunk_worker(payload: tuple[list[dict], list[str], list[int], float]) -> dict:
    candidates, query_sha, query_ph, threshold = payload
    outcome = scan_candidates(candidates, query_sha, query_ph, threshold)
    return outcome


def run_search(
    candidates: Sequence[dict[str, Any]],
    queries: Sequence[dict[str, Any]],
    threshold: float,
    ranks: int = 4,
    timeout: int = 900,
) -> dict[str, Any]:
    ranks = max(1, int(ranks))
    query_sha = [q["sha256"] for q in queries]
    query_ph = [int(q["phash"]) for q in queries]
    launcher = mpi_runtime()

    if launcher:
        return _run_mpi(launcher, candidates, queries, threshold, ranks, timeout)
    if ranks == 1:
        t0 = time.perf_counter()
        outcome = scan_candidates(candidates, query_sha, query_ph, threshold)
        wall = time.perf_counter() - t0
        return {
            "transport": "serial-single-process",
            "ranks": 1,
            "matches": deduplicate(outcome["matches"]),
            "scanned": outcome["scanned"],
            "errors": outcome["errors"],
            "rank_stats": [{"rank": 0, "candidates": len(candidates),
                            "work_seconds": round(wall, 4)}],
            "index_rank": {int(c["index"]): 0 for c in candidates},
            "timings": {"wall_s": round(wall, 6)},
            "note": "No MPI runtime found: serial baseline run.",
        }
    return _run_simulated(candidates, query_sha, query_ph, threshold, ranks)


def _run_mpi(launcher, candidates, queries, threshold, ranks, timeout) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="wallet-mpi-") as tmp:
        job_path = Path(tmp) / "job.json"
        out_path = Path(tmp) / "out.json"
        job_path.write_text(json.dumps({
            "queries": queries,
            "candidates": list(candidates),
            "threshold": threshold,
            "out": str(out_path),
        }), encoding="utf-8")

        cmd = [launcher, "-n", str(ranks), sys.executable, "-m", "wallet.mpi_program",
               "--job", str(job_path)]
        env = dict(os.environ)
        env.setdefault("PYTHONPATH", str(Path(__file__).resolve().parent.parent))
        started = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                                  cwd=str(Path(__file__).resolve().parent.parent), env=env)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"MPI run exceeded {timeout}s") from exc
        wall = time.perf_counter() - started
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(
                "MPI run failed:\n" + (proc.stdout or "")[-2000:] + (proc.stderr or "")[-2000:])
        out = json.loads(out_path.read_text(encoding="utf-8"))
        out["driver_wall_s"] = round(wall, 4)
        out["matches"] = deduplicate(out["matches"])
        return out


def _run_simulated(candidates, query_sha, query_ph, threshold, ranks) -> dict[str, Any]:
    buckets = balanced_partition(candidates, ranks)
    payloads = [(bucket, query_sha, query_ph, threshold) for bucket in buckets]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=ranks) as pool:
        outcomes = list(pool.map(_chunk_worker, payloads))
    wall = time.perf_counter() - t0
    matches = [m for o in outcomes for m in o["matches"]]
    rank_stats = [
        {"rank": i, "candidates": len(buckets[i]),
         "work_seconds": round(o["seconds"], 4)}
        for i, o in enumerate(outcomes)
    ]
    return {
        "transport": "simulated-ranks",
        "ranks": ranks,
        "matches": deduplicate(matches),
        "scanned": sum(o["scanned"] for o in outcomes),
        "errors": sum(o["errors"] for o in outcomes),
        "rank_stats": rank_stats,
        "index_rank": {int(c["index"]): i for i, bucket in enumerate(buckets) for c in bucket},
        "timings": {
            "wall_s": round(wall, 6),
            "max_work_s": round(max((o["seconds"] for o in outcomes), default=0.0), 6),
        },
        "note": ("No MPI runtime (mpi4py + mpiexec) installed: identical partitioning and "
                 "matching executed in a process pool and reported as SIMULATED RANKS."),
    }
