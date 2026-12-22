"""Evidence package generation and the simulated NCCIA reporting handoff."""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any

from integrations import common

from .candidate_detection import PROVENANCE as CPU_FACE_PROVENANCE
from .config import REPORT_DIR, SCAN_DIR, SOURCE_BY_KEY, ensure_dirs, utc_now_iso
from .db import append_audit, audit_records, connect, verify_audit
from .detect import MODEL_PROVENANCE

NCCIA_CHANNEL = {
    "name": "National Cyber Crime Investigation Agency (NCCIA), Pakistan",
    "portal": "https://complaint.nccia.gov.pk/",
    "helpline": "1799",
    "email": "helpdesk@nccia.gov.pk",
}

LIMITATIONS = """Limitations of this package
--------------------------
1. Coverage: candidate sources are authorised, simulated datasets. This is not an
   exhaustive crawl of the surface web, social media, deep web or dark web.
2. Identity: an image match (exact SHA-256 or >= 60% perceptual similarity) is a
   project rule, not a verified identity match. False positives and false
   negatives are both expected; near-duplicates of unrelated content can pass.
3. Deepfake detection: the score is an indicator on a 0-100 scale. It is
   not a measurement of manipulated pixel percentage and does not prove either
   manipulation or authenticity.
4. Metadata: EXIF can be stripped or edited by platforms and by the uploader. It
   cannot establish who uploaded the image or where they are now.
5. No deanonymisation or tracking of individuals was performed, and no live
   restricted source was accessed.
6. Evidence images are retained byte for byte and can contain sensitive original
   metadata, including GPS. Keep this ZIP private and review it before sharing.
"""


def _public_image(row: dict[str, Any]) -> dict[str, Any]:
    """Drop local storage details before a row leaves the machine in a package."""
    return {k: v for k, v in row.items() if k not in ("vault_path", "notes")}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pack_analysis_artifacts(work: Path, image_id: str, stored: dict[str, Any]) -> list[str]:
    """Copy the visual evidence referenced by a saved analysis."""
    folder = (common.ANALYSIS_DIR / image_id).resolve()
    names = set()
    for component in stored.get("components", []):
        data = component.get("data") or {}
        names.update((data.get("artifacts") or {}).values())
        if data.get("artifact"):
            names.add(data["artifact"])

    included = []
    for name in sorted(names):
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() != ".png":
            continue
        source = (folder / name).resolve()
        if source.parent != folder or not source.is_file():
            continue
        relpath = Path("analysis") / image_id / name
        target = work / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        included.append(relpath.as_posix())
    return included


def build_package(scan_id: str) -> dict[str, Any]:
    ensure_dirs()
    conn = connect()
    work = None
    try:
        scan = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if scan is None:
            raise KeyError(f"scan {scan_id} not found")
        results = conn.execute(
            "SELECT * FROM results WHERE scan_id = ? ORDER BY exact_match DESC, similarity DESC",
            (scan_id,)).fetchall()
        images = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM images").fetchall()}
        verification = verify_audit(conn)
        audit = [dict(r) for r in audit_records(conn)]

        report_id = uuid.uuid4().hex[:12]
        package_path = REPORT_DIR / f"evidence_{scan_id[:8]}_{report_id}.zip"
        work = REPORT_DIR / f".tmp_{report_id}"
        if work.exists():
            shutil.rmtree(work)
        (work / "images").mkdir(parents=True)
        (work / "metadata").mkdir(parents=True)

        # Integrated analysis results (FAISS, SBI, CAT-Net, Sherloq-style
        # forensics, InsightFace) stored for the query images, when present.
        try:
            from analysis import analysis_results as _analysis_results
            analysis_by_image = {}
            for image_id in json.loads(scan["query_ids"]):
                stored = _analysis_results.load_result(conn, image_id)
                if stored:
                    analysis_by_image[image_id] = stored
        except Exception:
            analysis_by_image = {}

        source_status = json.loads(scan["timings"] or "{}").get("source_status")
        if source_status is None:
            unavailable = {row["source_key"] for row in results if row["status"] == "unavailable"}
            source_status = [
                {"key": key, "category": SOURCE_BY_KEY[key]["category"], "available": key not in unavailable}
                for key in json.loads(scan["scope"]) if key in SOURCE_BY_KEY
            ]
        manifest: dict[str, Any] = {
            "package_id": report_id,
            "generated_at": utc_now_iso(),
            "scan": dict(scan),
            "query_images": [_public_image(images[i])
                             for i in json.loads(scan["query_ids"]) if i in images],
            "analysis_results": analysis_by_image,
            "analysis_artifacts": {},
            "source_status": source_status,
            "results": [],
            "model_provenance": {**MODEL_PROVENANCE, CPU_FACE_PROVENANCE["model"]: CPU_FACE_PROVENANCE},
            "audit_verification": verification,
            "audit_head": verification["head"],
            "limitations": LIMITATIONS,
            "notice": ("Prepared for user review. Nothing is transmitted to NCCIA by this tool; "
                       "the operator must submit any complaint through the official channel."),
        }

        items = []
        for row in results:
            r = dict(row)
            meta = json.loads(r["metadata"] or "{}")
            entry = {
                "source_category": r["source_category"],
                "source_ref": r["source_ref"],
                "status": r["status"],
                "similarity_percent": r["similarity"],
                "exact_match": bool(r["exact_match"]),
                "candidate_sha256": r["candidate_sha256"],
                "candidate_phash": r["candidate_phash"],
                "deepfake_score": r["deepfake_score"],
                "deepfake_model": r["deepfake_model"],
                "deepfake_device": r["deepfake_device"],
                "deepfake_threshold": r["deepfake_threshold"],
                "deepfake_note": r["deepfake_note"],
                "collected_at": r["collected_at"],
                "evidence_sha256": r["evidence_sha256"],
                "metadata": {k: v for k, v in meta.items() if k != "gps_coords"},
                "metadata_flags": json.loads(r["metadata_flags"] or "[]"),
                "evidence_file": "",
            }
            src = Path(r["evidence_path"]) if r["evidence_path"] else None
            if r["status"] == "match":
                candidate_dir = (SCAN_DIR / scan_id / "candidates").resolve()
                if src is None or not src.resolve().is_relative_to(candidate_dir) or not src.is_file():
                    raise ValueError("Matched evidence is unavailable or outside this scan's candidate directory.")
                target = work / "images" / f"{len(items):02d}_{r['source_key']}_{src.name}"
                shutil.copyfile(src, target)
                if _sha256_file(target) != r["evidence_sha256"] or r["evidence_sha256"] != r["candidate_sha256"]:
                    raise ValueError("A matched image changed since the scan. Run a new scan before exporting evidence.")
                entry["evidence_file"] = f"images/{target.name}"
                items.append(entry)
                (work / "metadata" / f"{target.stem}.json").write_text(
                    json.dumps(entry, indent=2), encoding="utf-8")
            else:
                items.append(entry)
            manifest["results"].append(entry)

        if analysis_by_image:
            (work / "analysis").mkdir(parents=True, exist_ok=True)
            for image_id, stored in analysis_by_image.items():
                (work / "analysis" / f"{image_id}.json").write_text(
                    json.dumps(stored, indent=2, default=str), encoding="utf-8")
                manifest["analysis_artifacts"][image_id] = _pack_analysis_artifacts(
                    work, image_id, stored)

        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (work / "audit_chain.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        (work / "LIMITATIONS.txt").write_text(LIMITATIONS, encoding="utf-8")

        sums = []
        for path in sorted(work.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS.txt":
                sums.append(f"{_sha256_file(path)}  {path.relative_to(work).as_posix()}")
        (work / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

        with zipfile.ZipFile(package_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(work.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(work).as_posix())
        package_sha = _sha256_file(package_path)
        conn.execute(
            "INSERT INTO reports (id, scan_id, created_at, package_path, package_sha256)"
            " VALUES (?,?,?,?,?)",
            (report_id, scan_id, utc_now_iso(), str(package_path), package_sha))
        append_audit(conn, "user", "report.package_created", {
            "report_id": report_id, "scan_id": scan_id,
            "package_sha256": package_sha, "items": len(items),
        })
        conn.commit()
        return {"id": report_id, "path": str(package_path), "sha256": package_sha,
                "items": len(items), "manifest": manifest}
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        conn.close()


def register_handoff(report_id: str, consent: bool, complainant: str = "") -> dict[str, Any]:
    """Record a *simulated* complaint handoff. Nothing is transmitted."""
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if row is None:
            raise KeyError(f"report {report_id} not found")
        if not consent:
            raise PermissionError("user consent is required before the NCCIA handoff")
        ref = "SIM-NCCIA-" + uuid.uuid4().hex[:8].upper()
        now = utc_now_iso()
        conn.execute(
            "UPDATE reports SET consented = 1, submitted_at = ?, complaint_ref = ?, channel = ?"
            " WHERE id = ?",
            (now, ref, NCCIA_CHANNEL["portal"], report_id))
        append_audit(conn, "user", "report.nccia_handoff_simulated", {
            "report_id": report_id, "complaint_ref": ref, "channel": NCCIA_CHANNEL["portal"],
            "complainant": complainant or "(not supplied)", "simulated": True,
            "consent_recorded": True,
        })
        conn.commit()
        return {"complaint_ref": ref, "submitted_at": now, "channel": NCCIA_CHANNEL,
                "package_sha256": row["package_sha256"], "simulated": True}
    finally:
        conn.close()


def report_row(report_id: str) -> dict[str, Any] | None:
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
