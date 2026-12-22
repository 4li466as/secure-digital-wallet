"""Fingerprint matching core shared by the MPI program and the fallback driver."""
from __future__ import annotations

import time
from typing import Any, Iterable, Sequence

from .hashing import phash64, phash_hex, sha256_file, similarity_percent


def scan_candidates(
    candidates: Sequence[dict[str, Any]],
    query_sha256: Iterable[str],
    query_phashes: Iterable[int],
    threshold: float,
) -> dict[str, Any]:
    """Compute SHA-256 + pHash for each candidate and score it against the queries."""
    t0 = time.perf_counter()
    sha_set = set(query_sha256)
    phashes = list(query_phashes)
    matches: list[dict[str, Any]] = []
    scanned = 0
    errors = 0
    for cand in candidates:
        try:
            sha = sha256_file(cand["path"])
            ph = phash64(cand["path"])
        except Exception:
            errors += 1
            continue
        scanned += 1
        best = max((similarity_percent(ph, q) for q in phashes), default=0.0)
        exact = sha in sha_set
        if exact or best >= threshold:
            matches.append({
                "index": cand["index"],
                "path": cand["path"],
                "source_key": cand["source_key"],
                "source_category": cand["source_category"],
                "source_ref": cand["source_ref"],
                "candidate_kind": cand["candidate_kind"],
                "candidate_sha256": sha,
                "candidate_phash": phash_hex(ph),
                "similarity": round(best, 2),
                "exact_match": bool(exact),
                "collected_at": cand.get("collected_at", ""),
                "scan_ms": 0.0,
            })
    elapsed = time.perf_counter() - t0
    for m in matches:
        m["scan_ms"] = round(elapsed * 1000 / max(scanned, 1), 3)
    return {"matches": matches, "scanned": scanned, "errors": errors,
            "seconds": elapsed}


def balanced_partition(
    candidates: Sequence[dict[str, Any]], ranks: int
) -> list[list[dict[str, Any]]]:
    """Size-aware greedy partition so ranks finish at roughly the same time.

    Candidate file size is used as a cheap proxy for fingerprinting cost; a
    round-robin-by-size assignment keeps rank workloads close without moving
    image bytes between hosts.
    """
    ranks = max(1, ranks)
    ranked = sorted(candidates, key=lambda c: _size(c["path"]), reverse=True)
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(ranks)]
    loads = [0] * ranks
    for cand in ranked:
        target = min(range(ranks), key=lambda i: loads[i])
        buckets[target].append(cand)
        loads[target] += _size(cand["path"])
    for bucket in buckets:
        bucket.sort(key=lambda c: c["index"])
    return buckets


def _size(path: str) -> int:
    try:
        import os
        return os.path.getsize(path)
    except OSError:
        return 0


def deduplicate(matches: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the strongest hit per (source category, reference)."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for m in matches:
        key = (m["source_category"], m["source_ref"])
        cur = best.get(key)
        if cur is None or (m["exact_match"], m["similarity"]) > (cur["exact_match"], cur["similarity"]):
            best[key] = m
    return sorted(best.values(), key=lambda m: (-int(m["exact_match"]), -m["similarity"]))
