"""Integrated analysis orchestrator for one registered image.

Pipeline (each step is optional and reports its own status):
    validation/decoding -> existing SHA-256 + pHash -> existing search
    (wallet.search.run_search, unchanged) -> FAISS visual search -> EXIF
    forensics (wallet.forensics, unchanged) -> Sherloq-style forensics ->
    InsightFace face detection -> Self-Blended Images deepfake classifier ->
    CAT-Net manipulation localization.

One failed optional component never stops the others: the orchestrator
records the error in that component's status and returns the collected
result.  The original evidence in the encrypted vault is never modified;
all derived files go to data/analysis/<image_id>/.
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any, Callable

from PIL import Image
from analysis.ai_assessment import assess
from analysis.ai_ensemble import assess_existing, assess_extended

from analysis import analysis_results
from analysis.analysis_status import (ERROR, NO_FACES, OK, SKIPPED, UNAVAILABLE,
                                      failed, make, summary_state)
from integrations import common
from wallet import crypt, forensics
from wallet.config import ALLOWED_EXT, SIMILARITY_THRESHOLD, utc_now_iso
from wallet.db import append_audit, connect
from wallet.hashing import phash64, phash_hex, sha256_bytes

DEEPFAKE_THRESHOLD = 0.5
LOCALIZATION_THRESHOLD = 0.5


def _safe(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        return fn()
    except Exception as exc:
        return failed(name, exc, elapsed_ms=(time.perf_counter() - t0) * 1000)


def _workdir(image_id: str) -> Path:
    folder = Path(common.ANALYSIS_DIR) / image_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _existing_search(conn, row: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """Reuse the unchanged wallet.search.run_search over the registered library."""
    from wallet.search import run_search
    t0 = time.perf_counter()
    others = [dict(r) for r in conn.execute(
        "SELECT * FROM images WHERE id <> ? ORDER BY created_at DESC",
        (row["id"],)).fetchall()]
    base = {
        "note": ("The existing SHA-256 / pHash search (wallet.search.run_search, "
                 "unchanged) ran on the registered library with 1 rank. Exact and "
                 "perceptual results are reported separately from FAISS."),
    }
    if not others:
        return make("existing_search", OK, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model="SHA-256 + 64-bit pHash (existing)", device="cpu",
                    data={**base, "transport": "n/a", "ranks": 1, "scanned": 0,
                          "matches": []})
    search_dir = workdir / "search"
    search_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    for index, other in enumerate(others):
        data = crypt.read_encrypted(Path(other["vault_path"]))
        copy_path = search_dir / f"{other['id']}.img"
        copy_path.write_bytes(data)
        candidates.append({
            "index": index,
            "path": str(copy_path),
            "source_key": "vault",
            "source_category": "Registered vault",
            "source_ref": other["original_name"],
            "candidate_kind": other["mime"],
            "collected_at": other["created_at"],
        })
    queries = [{"id": row["id"], "sha256": row["sha256"],
                "phash": int(row["phash"], 16)}]
    outcome = run_search(candidates, queries, SIMILARITY_THRESHOLD, ranks=1)
    by_id = {other["id"]: other for other in others}
    matches = []
    for match in outcome.get("matches", []):
        owner = others[match["index"]]
        matches.append({
            "image_id": owner["id"],
            "name": owner["original_name"],
            "exact_match": bool(match["exact_match"]),
            "similarity": match["similarity"],
            "candidate_sha256": match["candidate_sha256"],
            "candidate_phash": match["candidate_phash"],
        })
    matches.sort(key=lambda m: (-int(m["exact_match"]), -m["similarity"]))
    return make("existing_search", OK, elapsed_ms=(time.perf_counter() - t0) * 1000,
                model="SHA-256 + 64-bit pHash (existing)", device="cpu",
                data={**base, "transport": outcome.get("transport", ""),
                      "ranks": outcome.get("ranks", 1),
                      "scanned": outcome.get("scanned", 0),
                      "similarity_threshold": SIMILARITY_THRESHOLD,
                      "matches": matches})


def _faiss_component(conn, row: dict[str, Any], image: Image.Image) -> dict[str, Any]:
    from integrations.faiss_search import embedder, index as faiss_index
    t0 = time.perf_counter()
    available, reason = faiss_index.faiss_available()
    if not available:
        return make("faiss", UNAVAILABLE, reason=reason)
    embed_status = embedder.status()
    if not embed_status["available"]:
        return make("faiss", UNAVAILABLE, reason=embed_status["reason"],
                    model=embedder.MODEL_LABEL, dimension=embedder.DIMENSION)
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM images ORDER BY created_at ASC").fetchall()]

    def embed_for(image_id: str):
        if image_id == row["id"]:
            return embedder.embed_image(image)
        other = conn.execute("SELECT vault_path FROM images WHERE id = ?",
                             (image_id,)).fetchone()
        if other is None:
            raise KeyError(image_id)
        raw = crypt.read_encrypted(Path(other["vault_path"]))
        return embedder.embed_image(Image.open(io.BytesIO(raw)).convert("RGB"))

    sync = faiss_index.ensure_index([r["id"] for r in rows], embed_for)
    query = embedder.embed_image(image)
    hits = faiss_index.search(query, k=5, exclude_id=row["id"])
    names = {r["id"]: r["original_name"] for r in rows}
    # Never return an id that is no longer a registered image.
    results = [{"image_id": hit["image_id"], "name": names[hit["image_id"]],
                "score": hit["score"]} for hit in hits if hit["image_id"] in names]
    return make("faiss", OK, elapsed_ms=(time.perf_counter() - t0) * 1000,
                model=embedder.MODEL_LABEL, device=embed_status["device"],
                data={
                    "dimension": embedder.DIMENSION,
                    "indexed": sync["indexed"],
                    "index_sync": sync,
                    "results": results,
                    "note": ("FAISS cosine similarity between ResNet-18 image embeddings. "
                             "It is a separate score and is never merged with SHA-256 or "
                             "pHashing."),
                })


def _exif_component(source_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    info = forensics.extract(source_path)
    public = {k: v for k, v in info.items() if k != "raw_tags"}
    public["raw_tag_count"] = len(info.get("raw_tags", {}))
    return make("exif", OK, elapsed_ms=(time.perf_counter() - t0) * 1000,
                model="Pillow EXIF reader (existing wallet.forensics.extract)",
                device="cpu", data=public)


def _forensics_component(raw_bytes: bytes, image: Image.Image, workdir: Path,
                         exif: dict[str, Any] | None) -> dict[str, Any]:
    from integrations.sherloq_forensics import techniques
    return techniques.component(raw_bytes, image, workdir, exif=exif)


def _face_component(image: Image.Image, workdir: Path) -> dict[str, Any]:
    from integrations.insightface_detection import detector
    return detector.component(image, canvas_path=workdir / "faces.png")


def _deepfake_component(image: Image.Image, faces: list[dict[str, Any]]) -> dict[str, Any]:
    from integrations.self_blended import detector
    return detector.classify_faces(image, faces, threshold=DEEPFAKE_THRESHOLD)


def _localization_component(raw_bytes: bytes, image: Image.Image,
                            workdir: Path) -> dict[str, Any]:
    from integrations.catnet import localizer
    return localizer.localize(raw_bytes, image, workdir,
                              threshold=LOCALIZATION_THRESHOLD)


def _reverse_image_search_component(raw_bytes: bytes, image: Image.Image,
                                   consent: bool = False) -> dict[str, Any]:
    from integrations.reverse_image_search import client as reverse_image_search
    return reverse_image_search.component(raw_bytes, image=image, consent=consent)

def _provenance_component(raw_bytes: bytes, image: Image.Image,
                          workdir: Path) -> dict[str, Any]:
    from integrations.provenance import analyzer as provenance
    return provenance.component(raw_bytes, image, workdir)

def _ai_detection_component(image: Image.Image) -> dict[str, Any]:
    from integrations.ai_image_detector import detector as ai_detector
    return ai_detector.component(image)

def _ocr_component(image: Image.Image) -> dict[str, Any]:
    from integrations.ocr import engine as ocr_engine
    return ocr_engine.component(image)


def tool_status() -> dict[str, Any]:
    """Status of every integrated tool (used by the analysis pages)."""
    from integrations import detectra, detectra_openfake
    from integrations.catnet import localizer
    from integrations.community_forensics import detector as community_detector
    from integrations.faiss_search import embedder, index as faiss_index
    from integrations.insightface_detection import detector as face_det
    from integrations.ai_image_detector import detector as ai_detector
    from integrations.ocr import engine as ocr_engine
    from integrations.provenance import analyzer as provenance
    from integrations.reverse_image_search import client as reverse_image_search
    from integrations.self_blended import detector as sbi
    from integrations.sherloq_forensics import techniques
    reverse_status = reverse_image_search.status()
    return {
        "reverse_image_search": reverse_status,
        "provenance": provenance.status(),
        "google_web_detection": reverse_status,
        "web_detection": reverse_status,
        "sherloq": techniques.status(),
        "faiss": {"available": bool(embedder.status()["available"]
                                    and faiss_index.faiss_available()[0]),
                  "model": embedder.MODEL_LABEL,
                  "device": embedder.status().get("device", "cpu"),
                  "reason": embedder.status().get("reason")
                  or faiss_index.faiss_available()[1],
                  "index": faiss_index.state()},
        "insightface": face_det.model_status(),
        "self_blended": {k: v for k, v in sbi.status().items() if k != "weights"},
        "catnet": {k: v for k, v in localizer.status().items() if k != "weights"},
        "ai_generated_detection": ai_detector.status(),
        "community_ai_detection": community_detector.status(),
        "detectra_ai_detection": detectra.status(),
        "openfake_ai_detection": detectra_openfake.status(),
        "ocr": ocr_engine.status(),
    }


def analyze_image(
    image_id: str,
    *,
    enable_face: bool = True,
    enable_deepfake: bool = True,
    enable_localization: bool = True,
    enable_forensics: bool = True,
    enable_faiss: bool = True,
    enable_reverse_image_search: bool = True,
    enable_provenance: bool = True,
    enable_ai_detection: bool = True,
    enable_ocr: bool = True,
    reverse_search_consent: bool = False,
) -> dict[str, Any]:
    """Run the integrated pipeline for one registered image and persist the result."""
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        if row is None:
            raise KeyError(f"registered image {image_id} not found")
        row = dict(row)
        workdir = _workdir(image_id)
        generated_at = utc_now_iso()

        # ---------------------------------------------------------- decode once
        try:
            raw_bytes = crypt.read_encrypted(Path(row["vault_path"]))
            image = Image.open(io.BytesIO(raw_bytes))
            image.load()
            image = image.convert("RGB")
        except Exception as exc:
            result = {
                "image_id": image_id,
                "generated_at": generated_at,
                "overall": "failed",
                "image": {"id": image_id, "original_name": row["original_name"],
                          "mime": row["mime"], "size_bytes": row["size_bytes"],
                          "sha256": row["sha256"], "phash": row["phash"]},
                "components": [failed("decode", exc)],
            }
            analysis_results.save_result(conn, image_id, result)
            append_audit(conn, "system", "image.analysis_failed", {
                "image_id": image_id, "error": f"{type(exc).__name__}: {exc}"})
            return result

        # Keep a working copy of the original for path-based tools.  The
        # encrypted vault file is only read, never written.
        suffix = Path(row["original_name"]).suffix.lower()
        if suffix not in ALLOWED_EXT:
            suffix = ".jpg"
        for old in workdir.glob("source.*"):
            old.unlink(missing_ok=True)
        source_path = workdir / f"source{suffix}"
        source_path.write_bytes(raw_bytes)

        image_info = {
            "id": image_id,
            "original_name": row["original_name"],
            "mime": row["mime"],
            "size_bytes": row["size_bytes"],
            "width": image.width,
            "height": image.height,
            "created_at": row["created_at"],
            "sha256": row["sha256"],
            "phash": row["phash"],
            # recomputed with the existing hashing functions to prove the
            # decrypted bytes still match the registered fingerprints
            "sha256_recomputed": sha256_bytes(raw_bytes),
            "phash_recomputed": phash_hex(phash64(image)),
        }
        image_info["hashes_match"] = bool(
            image_info["sha256_recomputed"] == row["sha256"]
            and image_info["phash_recomputed"] == row["phash"])

        components: list[dict[str, Any]] = []

        components.append(_safe("existing_search",
                                lambda: _existing_search(conn, row, workdir)))

        if enable_faiss:
            components.append(_safe("faiss",
                                    lambda: _faiss_component(conn, row, image)))
        else:
            components.append(make("faiss", SKIPPED, reason="disabled for this run"))

        components.append(_safe("exif", lambda: _exif_component(source_path)))

        if enable_forensics:
            components.append(_safe(
                "forensics",
                lambda: _forensics_component(raw_bytes, image, workdir,
                                             next((c["data"] for c in components
                                                   if c["name"] == "exif" and c["state"] == OK),
                                                  None))))
        else:
            components.append(make("forensics", SKIPPED, reason="disabled for this run"))

        faces: list[dict[str, Any]] = []
        if enable_face:
            face_component = _safe("face_detection",
                                   lambda: _face_component(image, workdir))
            components.append(face_component)
            if face_component["state"] == OK:
                faces = face_component["data"].get("faces", [])
        else:
            face_component = make("face_detection", SKIPPED,
                                  reason="face detection is optional and was disabled")
            components.append(face_component)

        if enable_deepfake:
            if not enable_face:
                components.append(make("deepfake", SKIPPED,
                                       reason=("Self-Blended Images needs face regions; "
                                               "face detection is disabled for this run.")))
            elif face_component["state"] == OK and not faces:
                components.append(make("deepfake", NO_FACES,
                                       model="Self-Blended Images - EfficientNet-B4",
                                       reason=("No face region was detected, so the "
                                               "face deepfake classifier was not run.")))
            else:
                components.append(_safe("deepfake",
                                        lambda: _deepfake_component(image, faces)))
        else:
            components.append(make("deepfake", SKIPPED, reason="disabled for this run"))

        if enable_localization:
            components.append(_safe(
                "manipulation_localization",
                lambda: _localization_component(raw_bytes, image, workdir)))
        else:
            components.append(make("manipulation_localization", SKIPPED,
                                   reason="disabled for this run"))

        if enable_reverse_image_search:
            components.append(_safe(
                "reverse_image_search",
                lambda: _reverse_image_search_component(raw_bytes, image,
                                                       consent=reverse_search_consent)))
        else:
            components.append(make("reverse_image_search", SKIPPED,
                                   reason="disabled for this run"))

        if enable_provenance:
            components.append(_safe(
                "provenance",
                lambda: _provenance_component(raw_bytes, image, workdir)))
        else:
            components.append(make("provenance", SKIPPED,
                                   reason="disabled for this run"))

        if enable_ai_detection:
            from integrations import detectra, detectra_openfake
            from integrations.community_forensics import detector as community_detector

            components.append(_safe(
                "ai_generated_detection",
                lambda: _ai_detection_component(image)))
            components.append(_safe("community_ai_detection", lambda: community_detector.component(image)))
            components.append(_safe("detectra_ai_detection", lambda: detectra.component(image)))
            components.append(_safe("openfake_ai_detection", lambda: detectra_openfake.component(image)))
        else:
            components.append(make("ai_generated_detection", SKIPPED,
                                   reason="disabled for this run"))
            components.append(make("community_ai_detection", SKIPPED,
                                   reason="disabled for this run"))
            components.append(make("detectra_ai_detection", SKIPPED, reason="disabled for this run"))
            components.append(make("openfake_ai_detection", SKIPPED, reason="disabled for this run"))

        if enable_ocr:
            components.append(_safe(
                "ocr",
                lambda: _ocr_component(image)))
        else:
            components.append(make("ocr", SKIPPED,
                                   reason="disabled for this run"))

        component_map_for_assessment = {item["name"]: item for item in components}
        baseline = assess_existing(component_map_for_assessment)
        result = {
            "image_id": image_id,
            "generated_at": generated_at,
            "overall": summary_state(components),
            "image": image_info,
            "components": components,
            "ai_assessment": assess(component_map_for_assessment),
            "ai_ensemble": baseline,
            "ai_extended": assess_extended(component_map_for_assessment, baseline),
        }
        analysis_results.save_result(conn, image_id, result)
        append_audit(conn, "system", "image.analysis_completed", {
            "image_id": image_id,
            "overall": result["overall"],
            "components": {c["name"]: c["state"] for c in components},
        })
        return result
    finally:
        conn.close()


def component_map(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["name"]: c for c in result.get("components", [])}


def rebuild_faiss_index() -> dict[str, Any]:
    """Force a full FAISS rebuild from every registered image."""
    from integrations.faiss_search import embedder, index as faiss_index
    available, reason = faiss_index.faiss_available()
    if not available:
        return {"ok": False, "reason": reason}
    embed_status = embedder.status()
    if not embed_status["available"]:
        return {"ok": False, "reason": embed_status["reason"]}
    conn = connect()
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM images").fetchall()]
        mapping = {}
        for row in rows:
            raw = crypt.read_encrypted(Path(row["vault_path"]))
            mapping[row["id"]] = embedder.embed_image(
                Image.open(io.BytesIO(raw)).convert("RGB"))
        outcome = faiss_index.rebuild(mapping)
        append_audit(conn, "user", "analysis.faiss_rebuilt",
                     {"indexed": outcome["indexed"], "model": outcome["model"]})
        return {"ok": True, **outcome}
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        conn.close()
