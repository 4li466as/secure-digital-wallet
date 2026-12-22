"""End-to-end scan pipeline: corpus, distributed search, detection and forensics."""
from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from . import candidate_detection, crypt, forensics, jobs, sources
from .config import (SCAN_DIR, SIMILARITY_THRESHOLD, utc_now_iso)
from .db import append_audit, connect
from .detect import detect_batch
from .hashing import phash64
from .runtime import cuda_status
from .search import run_search


def _load_queries(conn, image_ids: list[str]) -> list[dict[str, Any]]:
    queries = []
    for image_id in image_ids:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        if row is None:
            raise KeyError(f"registered image {image_id} not found")
        raw = crypt.read_encrypted(Path(row["vault_path"]))
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        suffix = Path(row["original_name"]).suffix.lower() or ".jpg"
        queries.append({
            "id": row["id"],
            "sha256": row["sha256"],
            "phash": int(row["phash"], 16),
            "image": image,
            "raw_bytes": raw,
            "ext": suffix if suffix in (".jpg", ".jpeg", ".png", ".webp") else ".jpg",
            "name": row["original_name"],
        })
    return queries


def _mark_failed(scan_id: str, exc: Exception) -> None:
    """Record a failed run so the UI never shows a scan as running forever."""
    conn = connect()
    try:
        conn.execute("UPDATE scans SET status='failed', finished_at=?, notes=? WHERE id=?",
                     (utc_now_iso(), f"{type(exc).__name__}: {exc}", scan_id))
        append_audit(conn, "system", "scan.failed", {
            "scan_id": scan_id, "error": f"{type(exc).__name__}: {exc}"})
        conn.commit()
    except Exception:
        pass
    finally:
        conn.close()
    jobs.fail(scan_id, f"{type(exc).__name__}: {exc}")


def execute_scan(scan_id: str) -> None:
    try:
        _run_scan(scan_id)
    except Exception as exc:
        _mark_failed(scan_id, exc)
        raise


def _run_scan(scan_id: str) -> None:
    conn = connect()
    try:
        scan = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if scan is None:
            raise KeyError(f"scan {scan_id} not found")
        scope = json.loads(scan["scope"])
        query_ids = json.loads(scan["query_ids"])
        ranks = int(scan["ranks"])
        threshold = float(scan["deepfake_threshold"] if scan["deepfake_threshold"] is not None else 50)

        jobs.update(scan_id, stage="prepare", progress=5,
                    message="Decrypting registered images from the vault")
        queries = _load_queries(conn, query_ids)

        scan_dir = SCAN_DIR / scan_id
        scan_dir.mkdir(parents=True, exist_ok=True)
        seed = int(hashlib.sha256(scan_id.encode()).hexdigest()[:8], 16)

        jobs.update(scan_id, stage="corpus", progress=15,
                    message="Building authorised candidate corpus for the selected sources")
        corpus = sources.build_corpus(scan_dir, queries, scope, seed)
        candidates = corpus["candidates"]
        jobs.update(scan_id, progress=20,
                    message=f"{len(candidates)} candidate images staged",
                    detail={"corpus_size": len(candidates)})

        query_fingerprints = [{"id": q["id"], "sha256": q["sha256"], "phash": q["phash"]}
                              for q in queries]
        jobs.update(scan_id, stage="search", progress=30,
                    message=f"Distributed search over {len(candidates)} candidates "
                            f"({ranks} rank(s))")
        search = run_search(candidates, query_fingerprints, SIMILARITY_THRESHOLD, ranks)
        matches = search["matches"]
        rank_map = {int(k): int(v) for k, v in (search.get("index_rank") or {}).items()}

        cuda = cuda_status()
        jobs.update(scan_id, stage="detect", progress=60,
                    message=f"Analysing {len(matches)} qualifying candidate(s)"
                    + ("" if cuda["available"] else " with the CPU face classifier"))
        candidate_paths = [m["path"] for m in matches]
        if cuda["available"]:
            detection = detect_batch(candidate_paths, threshold, force_cpu=False)
        else:
            detection = candidate_detection.assess(candidate_paths, threshold)
        scored = {s["path"]: s for s in detection["scores"]}

        jobs.update(scan_id, stage="forensics", progress=80,
                    message="Extracting forensic metadata and evidence hashes")
        rows = []
        for m in matches:
            meta = forensics.extract(m["path"])
            score = scored.get(m["path"])
            rows.append({
                "scan_id": scan_id,
                "image_id": query_ids[0] if len(query_ids) == 1 else "",
                "status": "match",
                "source_category": m["source_category"],
                "source_key": m["source_key"],
                "source_ref": m["source_ref"],
                "candidate_kind": m["candidate_kind"],
                "candidate_sha256": m["candidate_sha256"],
                "candidate_phash": m["candidate_phash"],
                "similarity": m["similarity"],
                "exact_match": 1 if m["exact_match"] else 0,
                "rank": rank_map.get(int(m["index"]), 0),
                "scan_ms": m["scan_ms"],
                "deepfake_score": score["score"] if score else None,
                "deepfake_model": detection["model_name"],
                "deepfake_device": detection["device"],
                "deepfake_note": (score["decision"] if score else
                                  "candidate could not be decoded for deepfake analysis"),
                "deepfake_threshold": threshold,
                "metadata": json.dumps({k: v for k, v in meta.items()
                                        if k != "raw_tags" and k != "limitations"}),
                "metadata_flags": json.dumps(meta["flags"]),
                "evidence_sha256": meta["evidence_sha256"],
                "collected_at": m.get("collected_at") or meta["collected_at"],
                "evidence_path": m["path"],
            })

        for key in corpus["unavailable"]:
            meta = sources.SOURCE_BY_KEY[key]
            rows.append({
                "scan_id": scan_id, "image_id": "", "status": "unavailable",
                "source_category": meta["category"], "source_key": key,
                "source_ref": "—", "candidate_kind": "",
                "candidate_sha256": "", "candidate_phash": "", "similarity": 0,
                "exact_match": 0, "rank": 0, "scan_ms": 0,
                "deepfake_score": None, "deepfake_model": "", "deepfake_device": "",
                "deepfake_note": "source unavailable in this environment (no candidates scanned)",
                "deepfake_threshold": threshold,
                "metadata": json.dumps({"note": meta["note"], "label": meta["label"]}),
                "metadata_flags": json.dumps(["source unavailable"]),
                "evidence_sha256": "", "collected_at": "", "evidence_path": "",
            })

        jobs.update(scan_id, stage="persist", progress=92, message="Writing results and audit record")
        for row in rows:
            cols = ", ".join(row.keys())
            marks = ", ".join("?" for _ in row)
            conn.execute(f"INSERT INTO results ({cols}) VALUES ({marks})", tuple(row.values()))

        scanned_by_source = Counter(c["source_category"] for c in candidates)
        matched_by_source = Counter(m["source_category"] for m in matches)
        no_match = {cat: scanned_by_source[cat] - matched_by_source.get(cat, 0)
                    for cat in scanned_by_source}

        timings = {
            "corpus_size": len(candidates),
            "source_status": sources.source_status(scope),
            "search": search.get("timings", {}),
            "transport": search["transport"],
            "ranks": search["ranks"],
            "rank_stats": search["rank_stats"],
            "no_match": no_match,
            "deepfake": detection["timings_ms"],
            "deepfake_kernel": detection["kernel"],
            "deepfake_model": detection["model_name"],
            "deepfake_device": detection["device"],
            "deepfake_notes": detection["notes"],
            "unsupported_candidates": len(detection["unsupported"]),
            "errors": search.get("errors", 0),
        }
        finished = utc_now_iso()
        conn.execute(
            "UPDATE scans SET status=?, finished_at=?, corpus_size=?, match_count=?,"
            " transport=?, timings=? WHERE id=?",
            ("completed", finished, len(candidates), len(matches), search["transport"],
             json.dumps(timings), scan_id))
        conn.commit()

        result_hash = hashlib.sha256(
            json.dumps([{k: v for k, v in r.items() if k != "evidence_path"}
                        for r in rows], sort_keys=True, default=str).encode()).hexdigest()
        append_audit(conn, "system", "scan.completed", {
            "scan_id": scan_id,
            "mode": scan["mode"],
            "scope": scope,
            "ranks": ranks,
            "transport": search["transport"],
            "corpus_size": len(candidates),
            "matches": len(matches),
            "exact_matches": sum(1 for r in rows if r["exact_match"]),
            "results_hash": result_hash,
            "deepfake_model": detection["model_name"],
        })
        jobs.finish(scan_id, f"Scan complete: {len(matches)} qualifying candidate(s)")
    finally:
        conn.close()


def run_async(scan_id: str) -> None:
    jobs.run_async(scan_id, lambda: execute_scan(scan_id))
