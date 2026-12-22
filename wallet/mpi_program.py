"""MPI rank program (mandatory MPI component).

Run under an MPI runtime:

    mpiexec -n 4 python -m wallet.mpi_program --job /path/to/job.json

Rank 0 broadcasts the query fingerprints, scatter-partitions the candidate
batches with MPI_Scatterv (size-balanced), and gathers matches with a
byte-packed MPI_Gatherv. Workers compute SHA-256 + pHash and similarity scores.

The job file is JSON:
    {"queries": [{"id","sha256","phash"}], "candidates": [...],
     "threshold": 60.0, "out": "/path/out.json"}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .hashing import phash_hex
from .scan_core import balanced_partition, scan_candidates


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    t_start = MPI.Wtime()

    if rank == 0:
        job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    else:
        job = None

    # --- MPI_Bcast: every rank receives the same query fingerprints + threshold
    t_bcast = MPI.Wtime()
    job = comm.bcast(job, root=0)
    bcast_seconds = MPI.Wtime() - t_bcast

    candidates = job["candidates"]
    queries = job["queries"]
    threshold = float(job["threshold"])
    query_sha = [q["sha256"] for q in queries]
    query_ph = [int(q["phash"]) for q in queries]

    # --- rank 0 builds the partition; global indices are scattered
    local_indices: list[int] = []
    if rank == 0:
        buckets = balanced_partition(candidates, size)
        counts = [len(b) for b in buckets]
        displs = [sum(counts[:i]) for i in range(size)]
        flat = [int(c["index"]) for b in buckets for c in b]
        sendbuf = flat
    else:
        counts = None
        displs = None
        sendbuf = None
        buckets = None

    local_count = comm.scatter(counts, root=0)

    # --- MPI_Scatterv of candidate indices
    # mpi4py needs a real buffer, not a Python list: root sends sendbuf, every
    # rank (root included) receives its own share into recvbuf.
    t_scatter = MPI.Wtime()
    recvbuf = np.empty(local_count, dtype=np.int64)
    if rank == 0:
        sendbuf = np.asarray(sendbuf, dtype=np.int64)
        comm.Scatterv([sendbuf, counts, displs, MPI.INT64_T],
                      [recvbuf, MPI.INT64_T], root=0)
    else:
        comm.Scatterv(None, [recvbuf, MPI.INT64_T], root=0)
    local_indices = recvbuf.tolist()
    scatter_seconds = MPI.Wtime() - t_scatter

    # --- local work
    t_work = MPI.Wtime()
    by_index = {int(c["index"]): c for c in candidates}
    local_candidates = [by_index[i] for i in local_indices]
    outcome = scan_candidates(local_candidates, query_sha, query_ph, threshold)
    work_seconds = MPI.Wtime() - t_work

    # --- MPI_Gatherv: byte-packed JSON per rank
    payload = json.dumps({
        "rank": rank,
        "indices": local_indices,          # which candidates this rank scanned
        "matches": outcome["matches"],
        "scanned": outcome["scanned"],
        "errors": outcome["errors"],
        "busy_seconds": work_seconds,
    }).encode("utf-8")

    lengths = comm.gather(len(payload), root=0)
    t_gather = MPI.Wtime()
    if rank == 0:
        total = sum(lengths)
        buf = np.empty(total, dtype=np.uint8)
        comm.Gatherv([np.frombuffer(payload, dtype=np.uint8), MPI.BYTE],
                     [buf, lengths, MPI.BYTE], root=0)
    else:
        comm.Gatherv([np.frombuffer(payload, dtype=np.uint8), MPI.BYTE], None, root=0)
    gather_seconds = MPI.Wtime() - t_gather

    rank_stats = comm.gather(
        {"rank": rank, "candidates": len(local_candidates),
         "work_seconds": round(work_seconds, 4)}, root=0)

    if rank == 0:
        # decode the assembled byte buffer back into per-rank result objects
        decoder = json.JSONDecoder()
        text = buf.tobytes().decode("utf-8")
        pos = 0
        per_rank = []
        while pos < len(text):
            obj, end = decoder.raw_decode(text, pos)
            per_rank.append(obj)
            pos = end

        matches = [m for r in per_rank for m in r["matches"]]
        # candidate index -> the rank that scanned it, so every result can name
        # the rank that produced it.
        index_rank = {int(i): r["rank"] for r in per_rank for i in r.get("indices", [])}
        out = {
            "transport": "mpi-mpi4py",
            "ranks": size,
            "matches": matches,
            "index_rank": index_rank,
            "scanned": sum(r["scanned"] for r in per_rank),
            "errors": sum(r["errors"] for r in per_rank),
            "rank_stats": sorted(rank_stats, key=lambda r: r["rank"]),
            "timings": {
                "bcast_s": round(bcast_seconds, 6),
                "scatterv_s": round(scatter_seconds, 6),
                "gatherv_s": round(gather_seconds, 6),
                "wall_s": round(MPI.Wtime() - t_start, 6),
                "max_work_s": round(max((r["busy_seconds"] for r in per_rank), default=0.0), 6),
            },
        }
        Path(job["out"]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    else:
        buf = None

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
