"""SecureDigitalWallet - Flask application (CS426 Assignment 3)."""
from __future__ import annotations

import io
import json
import os
import shutil
import time
import uuid
import zipfile
from datetime import timedelta
from pathlib import Path

from flask import (Flask, Response, abort, flash, jsonify, redirect,
                   render_template, request, send_file, send_from_directory, url_for)
from PIL import Image

from analysis import analysis_orchestrator, analysis_results
from integrations.common import ANALYSIS_DIR
from wallet import auth, crypt, forensics, jobs, pipeline, sources
from wallet import report as report_mod
from wallet.config import (ALLOWED_MIME, DATA_DIR, MAX_UPLOAD_BYTES, SCAN_DIR,
                           SIMILARITY_THRESHOLD, SOURCES, SOURCE_BY_KEY,
                           VAULT_DIR, ensure_dirs)
from wallet.db import (append_audit, audit_records, connect, init_db,
                       recover_stuck_scans, tamper_for_demo, undo_tamper_demo,
                       verify_audit)
from wallet.detect import MODEL_PROVENANCE
from wallet.hashing import phash64, phash_hex, sha256_bytes
from wallet.runtime import cuda_status
from wallet.search import mpi_runtime

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.secret_key = auth.session_secret()
app.config.update(
    SESSION_COOKIE_NAME="sdw_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("WALLET_COOKIE_SECURE") == "1",
    PERMANENT_SESSION_LIFETIME=timedelta(seconds=auth.SESSION_MAX_AGE_SECONDS),
)

ensure_dirs()
init_db()
auth.bootstrap_from_env()
app.before_request(auth.require_login)

# A restart kills the in-memory job registry, so no thread can finish a scan that
# was running. Close those rows instead of showing "running" forever.
_startup_conn = connect()
try:
    _interrupted = recover_stuck_scans(_startup_conn)
finally:
    _startup_conn.close()
if _interrupted:
    app.logger.warning("%s scan(s) marked failed after restart", _interrupted)


@app.errorhandler(413)
def upload_too_large(_error):
    flash(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.", "error")
    return redirect(url_for("index"))


# -------------------------------------------------------------------- auth
@app.get("/setup")
def setup():
    if auth.is_configured():
        return redirect(url_for("login"))
    return render_template("setup.html")


@app.post("/setup")
def setup_submit():
    if auth.is_configured():
        return redirect(url_for("login"))
    password = request.form.get("password") or ""
    confirm = request.form.get("confirm") or ""
    if password != confirm:
        flash("The two passwords do not match.", "error")
        return redirect(url_for("setup"))
    if len(password) < auth.MIN_PASSWORD_LENGTH:
        flash(f"Use at least {auth.MIN_PASSWORD_LENGTH} characters.", "error")
        return redirect(url_for("setup"))
    auth.set_password(password)
    auth.login_session()
    conn = connect()
    try:
        append_audit(conn, "user", "auth.password_set", {"note": "single-user vault password created"})
    finally:
        conn.close()
    flash("Vault password saved. You are signed in.", "success")
    return redirect(url_for("index"))


@app.get("/login")
def login():
    if not auth.is_configured():
        return redirect(url_for("setup"))
    if session_authenticated():
        return redirect(url_for("index"))
    return render_template("login.html", next_url=auth.safe_next(request.args.get("next")))


def session_authenticated() -> bool:
    from flask import session
    return bool(session.get("authenticated"))


@app.post("/login")
def login_submit():
    if not auth.is_configured():
        return redirect(url_for("setup"))
    password = request.form.get("password") or ""
    target = auth.safe_next(request.form.get("next"))
    if not auth.verify_password(password):
        conn = connect()
        try:
            append_audit(conn, "user", "auth.login_failed", {"note": "wrong password"})
        finally:
            conn.close()
        flash("Wrong password.", "error")
        return redirect(url_for("login", next=target))
    auth.login_session()
    conn = connect()
    try:
        append_audit(conn, "user", "auth.login", {"note": "single-user session opened"})
    finally:
        conn.close()
    return redirect(target)


@app.post("/logout")
def logout():
    from flask import session
    session.clear()
    conn = connect()
    try:
        append_audit(conn, "user", "auth.logout", {"note": "session closed"})
    finally:
        conn.close()
    flash("Signed out.", "success")
    return redirect(url_for("login"))


# ------------------------------------------------------------------ helpers
def _images(conn):
    return [dict(r) for r in conn.execute(
        "SELECT * FROM images ORDER BY created_at DESC").fetchall()]


def _scans(conn, limit: int = 20):
    return [dict(r) for r in conn.execute(
        "SELECT * FROM scans ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()]


def _scan(conn, scan_id):
    row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
    return dict(row) if row else None


def _results(conn, scan_id):
    out = []
    for row in conn.execute(
            "SELECT * FROM results WHERE scan_id = ?"
            " ORDER BY CASE status WHEN 'match' THEN 0 ELSE 1 END,"
            " exact_match DESC, similarity DESC", (scan_id,)).fetchall():
        item = dict(row)
        item["metadata"] = json.loads(item["metadata"] or "{}")
        item["metadata_flags"] = json.loads(item["metadata_flags"] or "[]")
        out.append(item)
    return out


def _benchmark_files():
    folder = DATA_DIR / "benchmarks"
    if not folder.exists():
        return []
    reports = []
    for path in sorted(folder.glob("*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(report, dict):
            continue
        meta = report.get("meta") or {}
        if path.name.startswith(("kernel_check_", "cuda_detect_")):
            named_device = str(meta.get("device") or "").strip().lower() not in {"", "n/a", "unknown", "none"}
            if meta.get("mode") == "cuda-device" and not named_device:
                report = {
                    "title": "CUDA kernel shape check — execution unverified",
                    "generated_at": report.get("generated_at"),
                    "notes": ["No GPU was identified in this saved report. Device timings are withheld."],
                }
            elif named_device and (meta.get("mode") == "cuda-device" or meta.get("cuda available") is True):
                report["title"] += " · historical GPU result"
        reports.append(report)
    return reports


# -------------------------------------------------------------------- views
@app.route("/")
def index():
    conn = connect()
    try:
        images = _images(conn)
        scans = _scans(conn, 8)
        counts = {
            "images": len(images),
            "scans": conn.execute("SELECT COUNT(*) c FROM scans").fetchone()["c"],
            "matches": conn.execute(
                "SELECT COUNT(*) c FROM results WHERE status='match'").fetchone()["c"],
            "audit": conn.execute("SELECT COUNT(*) c FROM audit").fetchone()["c"],
        }
    finally:
        conn.close()
    return render_template("index.html", images=images, scans=scans, counts=counts,
                           device=cuda_status(), mpi=mpi_runtime(),
                           sources=sources.all_source_options())


@app.post("/upload")
def upload():
    file = request.files.get("image")
    if file is None or not file.filename:
        flash("Choose an image file to register.", "error")
        return redirect(url_for("index"))

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_MIME.values() and suffix != ".jpeg":
        flash("Only JPEG, PNG and WebP images are accepted.", "error")
        return redirect(url_for("index"))

    data = file.read()
    if not data:
        flash("The uploaded file is empty.", "error")
        return redirect(url_for("index"))
    if len(data) > MAX_UPLOAD_BYTES:
        flash(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.", "error")
        return redirect(url_for("index"))
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()
        mime = Image.MIME.get(probe.format or "", "")
        image_obj = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        flash("That file is not a decodable image.", "error")
        return redirect(url_for("index"))
    if mime not in ALLOWED_MIME:
        flash("Unsupported image format.", "error")
        return redirect(url_for("index"))

    sha256 = sha256_bytes(data)
    phash = phash64(image_obj)
    image_id = uuid.uuid4().hex[:12]

    conn = connect()
    try:
        dup = conn.execute("SELECT id, original_name FROM images WHERE sha256 = ?",
                           (sha256,)).fetchone()
        if dup:
            flash(f"Already registered as {dup['original_name']} ({dup['id']}).", "error")
            return redirect(url_for("index"))
        vault_path = crypt.store_encrypted(image_id, data, VAULT_DIR)
        conn.execute(
            "INSERT INTO images (id, original_name, mime, size_bytes, sha256, phash,"
            " created_at, vault_path) VALUES (?,?,?,?,?,?,?,?)",
            (image_id, Path(file.filename).name, mime, len(data), sha256,
             phash_hex(phash), sources.utc_now_iso(), str(vault_path)))
        append_audit(conn, "user", "image.registered", {
            "image_id": image_id, "name": Path(file.filename).name,
            "size_bytes": len(data), "sha256": sha256, "phash64": phash_hex(phash),
            "stored": "Fernet-encrypted vault",
        })
        conn.commit()
    finally:
        conn.close()

    flash(f"Registered {Path(file.filename).name} (image id {image_id}).", "success")
    return redirect(url_for("index"))


@app.post("/images/<image_id>/delete")
def delete_image(image_id):
    conn = connect()
    errors: list[str] = []
    cleanup: dict = {}
    try:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        if row is None:
            abort(404)
        row = dict(row)

        # 1. Remove the embedding from the persisted FAISS index.
        try:
            from integrations.faiss_search import index as faiss_index
            available, reason = faiss_index.faiss_available()
            if not available:
                cleanup["faiss"] = f"skipped: {reason}"
            else:
                index_state = faiss_index.state()
                if index_state.get("corrupted"):
                    cleanup["faiss"] = "skipped: index files are corrupted "
                    cleanup["faiss"] += f"({index_state.get('reason', '')})"
                elif not index_state.get("indexed") and index_state.get("reason"):
                    cleanup["faiss"] = "not indexed"
                else:
                    outcome = faiss_index.remove_image(image_id)
                    cleanup["faiss"] = "removed" if outcome.get("removed") else "not present"
        except Exception as exc:
            cleanup["faiss"] = "failed"
            errors.append(f"FAISS embedding: {type(exc).__name__}: {exc}")

        # 2. Delete the per-image analysis folder (JSON artifacts, heatmaps, ...).
        # A short retry handles transient Windows file locks from a recent download.
        try:
            base = Path(ANALYSIS_DIR).resolve()
            folder = (base / image_id).resolve()
            if base in folder.parents:
                if folder.exists():
                    for attempt in range(5):
                        try:
                            shutil.rmtree(folder)
                            break
                        except FileNotFoundError:
                            break
                        except OSError:
                            if attempt == 4:
                                raise
                            time.sleep(0.2)
                    cleanup["analysis_files"] = "removed"
                else:
                    cleanup["analysis_files"] = "not present"
            else:
                cleanup["analysis_files"] = "rejected: unsafe path"
                errors.append("Analysis folder path is outside the analysis directory")
        except Exception as exc:
            cleanup["analysis_files"] = "failed"
            errors.append(f"Analysis files: {type(exc).__name__}: {exc}")

        # 3. Delete the encrypted vault copy.
        try:
            vault_path = Path(row["vault_path"])
            existed = vault_path.exists()
            for attempt in range(5):
                try:
                    vault_path.unlink(missing_ok=True)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.2)
            cleanup["vault_file"] = "removed" if existed else "not present"
        except Exception as exc:
            cleanup["vault_file"] = "failed"
            errors.append(f"Vault file: {type(exc).__name__}: {exc}")

        # 4. Delete the analysis database record and the image record.
        try:
            try:
                conn.execute("DELETE FROM image_analysis WHERE image_id = ?", (image_id,))
            except Exception:
                pass  # table may not exist yet
            conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
            conn.commit()
            cleanup["database"] = "removed"
        except Exception as exc:
            conn.rollback()
            cleanup["database"] = "failed"
            errors.append(f"Database: {type(exc).__name__}: {exc}")

        complete = not errors
        append_audit(conn, "user", "image.deleted", {
            "image_id": image_id, "name": row["original_name"], "sha256": row["sha256"],
            "complete": complete, "cleanup": cleanup, "errors": errors})
    finally:
        conn.close()
    if errors:
        flash("Deletion incomplete: " + "; ".join(errors), "error")
    else:
        flash("Image, encrypted copy, analysis results and search embedding were deleted.",
              "success")
    return redirect(url_for("index"))


@app.get("/image/<image_id>/thumb.png")
def thumb(image_id):
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        abort(404)
    data = crypt.read_encrypted(Path(row["vault_path"]))
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((320, 320))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return Response(buf.getvalue(), mimetype="image/jpeg")


@app.get("/candidate/<scan_id>/<int:result_id>.png")
def candidate_preview(scan_id, result_id):
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM results WHERE id = ? AND scan_id = ?",
                           (result_id, scan_id)).fetchone()
    finally:
        conn.close()
    if row is None or not row["evidence_path"]:
        abort(404)
    path = Path(row["evidence_path"])
    if not path.exists():
        abort(404)
    img = Image.open(path).convert("RGB")
    img.thumbnail((320, 320))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return Response(buf.getvalue(), mimetype="image/jpeg")


@app.get("/scan")
def scan_form():
    conn = connect()
    try:
        images = _images(conn)
    finally:
        conn.close()
    return render_template("scan_form.html", images=images,
                           sources=sources.all_source_options(),
                           similarity_threshold=SIMILARITY_THRESHOLD,
                           mpi=mpi_runtime(), device=cuda_status())


@app.post("/scan")
def scan_start():
    conn = connect()
    try:
        images = _images(conn)
        if not images:
            flash("Register at least one image before scanning.", "error")
            return redirect(url_for("scan_form"))

        mode = "custom" if request.form.get("mode") == "custom" else "general"
        if mode == "general":
            scope = [s["key"] for s in SOURCES]
        else:
            scope = list(dict.fromkeys(request.form.getlist("sources")))
            if any(k not in SOURCE_BY_KEY or not SOURCE_BY_KEY[k]["available"] for k in scope):
                flash("Select only available sources listed in Custom Scan.", "error")
                return redirect(url_for("scan_form"))
            if not scope:
                flash("Custom Scan needs at least one selected source.", "error")
                return redirect(url_for("scan_form"))

        selected = [i for i in request.form.getlist("images") if i]
        valid_ids = {i["id"] for i in images}
        if any(i not in valid_ids for i in selected):
            flash("Select images that are registered in this vault.", "error")
            return redirect(url_for("scan_form"))
        query_ids = list(dict.fromkeys(selected)) or [i["id"] for i in images]

        try:
            ranks = max(1, min(8, int(request.form.get("ranks", "4"))))
        except ValueError:
            ranks = 4
        try:
            threshold = max(0.0, min(100.0, float(request.form.get("deepfake_threshold", "50"))))
        except ValueError:
            threshold = 50.0

        scan_id = uuid.uuid4().hex[:12]
        conn.execute(
            "INSERT INTO scans (id, mode, scope, ranks, transport, query_ids, status,"
            " started_at, deepfake_threshold) VALUES (?,?,?,?,?,?,?,?,?)",
            (scan_id, mode, json.dumps(scope), ranks, "pending",
             json.dumps(query_ids), "running", sources.utc_now_iso(), threshold))
        append_audit(conn, "user", "scan.started", {
            "scan_id": scan_id, "mode": mode, "scope": scope, "ranks": ranks,
            "deepfake_threshold": threshold, "query_ids": query_ids,
            "similarity_threshold": SIMILARITY_THRESHOLD,
        })
        conn.commit()
    finally:
        conn.close()

    jobs.create(scan_id, label="scan")
    pipeline.run_async(scan_id)
    return redirect(url_for("scan_view", scan_id=scan_id))


@app.get("/scan/<scan_id>")
def scan_view(scan_id):
    conn = connect()
    try:
        scan = _scan(conn, scan_id)
        if scan is None:
            abort(404)
        results = _results(conn, scan_id)
        images = {i["id"]: i for i in _images(conn)}
    finally:
        conn.close()
    job = jobs.get(scan_id)
    scope = json.loads(scan["scope"])
    if scan["status"] == "running" and (job is None or job["state"] == "running"):
        return render_template("progress.html", scan=scan, job=job, source_status=sources.source_status(scope))

    timings = json.loads(scan["timings"] or "{}")
    matches = [r for r in results if r["status"] == "match"]
    summary = {
        "exact": sum(1 for r in matches if r["exact_match"]),
        "near": sum(1 for r in matches if not r["exact_match"]),
        "flagged": sum(1 for r in matches
                       if r["deepfake_score"] is not None and r["deepfake_score"] >= r["deepfake_threshold"]),
        "unavailable": sum(1 for r in results if r["status"] == "unavailable"),
        "no_match": sum((timings.get("no_match") or {}).values()),
    }
    return render_template("results.html", scan=scan, results=matches,
                           unavailable=[r for r in results if r["status"] == "unavailable"],
                           summary=summary, timings=timings, images=images,
                           job=job, scope=scope,
                           similarity_threshold=SIMILARITY_THRESHOLD)


@app.get("/api/scan/<scan_id>/status")
def api_scan_status(scan_id):
    conn = connect()
    try:
        scan = _scan(conn, scan_id)
    finally:
        conn.close()
    if scan is None:
        abort(404)
    return jsonify({"job": jobs.get(scan_id), "scan": scan})


# -------------------------------------------------------------------- audit
@app.get("/audit")
def audit():
    conn = connect()
    try:
        records = [dict(r) for r in audit_records(conn)][::-1]
        verification = verify_audit(conn)
    finally:
        conn.close()
    return render_template("audit.html", records=records, verification=verification)


@app.post("/audit/verify")
def audit_verify():
    conn = connect()
    try:
        verification = verify_audit(conn)
    finally:
        conn.close()
    if verification["ok"]:
        flash(f"Integrity verified: {verification['records']} records, chain intact.", "success")
    else:
        flash(f"INTEGRITY FAILURE on record {verification['issues'][0]['id']}: "
              f"{verification['issues'][0]['problem']}", "error")
    return redirect(url_for("audit"))


@app.post("/audit/tamper")
def audit_tamper():
    conn = connect()
    try:
        changed = tamper_for_demo(conn)
        if changed:
            append_audit(conn, "user", "audit.tamper_demo", changed)
    finally:
        conn.close()
    flash("A stored audit payload was edited without re-hashing. Run verification to see the break.",
          "error" if changed else "info")
    return redirect(url_for("audit"))


@app.post("/audit/undo")
def audit_undo():
    conn = connect()
    try:
        fixed = undo_tamper_demo(conn)
    finally:
        conn.close()
    flash(f"Demo tamper reversed and {fixed} hash(es) re-sealed.", "success")
    return redirect(url_for("audit"))


# ------------------------------------------------------------------ reports
@app.post("/scan/<scan_id>/report")
def report_create(scan_id):
    try:
        package = report_mod.build_package(scan_id)
    except KeyError:
        abort(404)
    except Exception as exc:
        flash(f"Evidence package failed: {exc}", "error")
        return redirect(url_for("scan_view", scan_id=scan_id))
    flash(f"Evidence package built ({package['items']} evidence item(s)).", "success")
    return redirect(url_for("report_view", report_id=package["id"]))


@app.get("/report/<report_id>")
def report_view(report_id):
    row = report_mod.report_row(report_id)
    if row is None:
        abort(404)
    manifest = {}
    path = Path(row["package_path"])
    if path.exists():
        try:
            with zipfile.ZipFile(path) as zf:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        except Exception:
            manifest = {}
    return render_template("report.html", report=row, manifest=manifest,
                           channel=report_mod.NCCIA_CHANNEL,
                           limitations=report_mod.LIMITATIONS)


@app.get("/report/<report_id>/download")
def report_download(report_id):
    row = report_mod.report_row(report_id)
    if row is None:
        abort(404)
    path = Path(row["package_path"])
    if not path.exists():
        abort(404)
    return send_file(path, as_attachment=True, download_name=path.name)


@app.post("/report/<report_id>/handoff")
def report_handoff(report_id):
    consent = request.form.get("consent") == "on"
    complainant = (request.form.get("complainant") or "").strip()
    try:
        outcome = report_mod.register_handoff(report_id, consent, complainant)
    except PermissionError:
        flash("Consent is required before the NCCIA handoff step.", "error")
        return redirect(url_for("report_view", report_id=report_id))
    except KeyError:
        abort(404)
    return render_template("handoff.html", outcome=outcome,
                           report=report_mod.report_row(report_id))


@app.get("/benchmarks")
def benchmarks():
    return render_template("benchmarks.html", reports=_benchmark_files(),
                           device=cuda_status(), mpi=mpi_runtime())


# ------------------------------------------------- integrated image analysis
@app.get("/analysis")
def analysis_index():
    conn = connect()
    try:
        images = _images(conn)
        results = analysis_results.list_results(conn)
    finally:
        conn.close()
    return render_template("analysis_index.html", images=images, results=results,
                           tools=analysis_orchestrator.tool_status())


@app.post("/analysis/<image_id>/run")
def analysis_run(image_id):
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        abort(404)
    flags = {name: request.form.get(name) == "on" for name in
             ("enable_face", "enable_deepfake", "enable_localization",
              "enable_forensics", "enable_faiss",
              "enable_provenance",
              "enable_ai_detection", "enable_ocr")}
    try:
        analysis_orchestrator.analyze_image(image_id, **flags)
        flash("Integrated analysis finished. Results are shown below.", "success")
    except Exception as exc:
        flash(f"Integrated analysis failed: {type(exc).__name__}: {exc}", "error")
    return redirect(url_for("image_analysis", image_id=image_id))


@app.get("/image/<image_id>/analysis")
def image_analysis(image_id):
    conn = connect()
    try:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        if row is None:
            abort(404)
        result = analysis_results.load_result(conn, image_id)
    finally:
        conn.close()
    return render_template("analysis.html", image=dict(row), result=result,
                           components=analysis_orchestrator.component_map(result) if result else {})


@app.get("/analysis/<image_id>/google-lens/image")
def download_lens_image(image_id):
    conn = connect()
    try:
        image = conn.execute("SELECT mime, vault_path FROM images WHERE id = ?", (image_id,)).fetchone()
    finally:
        conn.close()
    if image is None or image["mime"] not in ALLOWED_MIME:
        abort(404)
    try:
        content = crypt.read_encrypted(Path(image["vault_path"]))
    except (OSError, ValueError):
        abort(404, "The vault image could not be opened.")
    response = send_file(io.BytesIO(content), mimetype=image["mime"], as_attachment=True,
                         download_name=f"vault-image-{image_id}{ALLOWED_MIME[image['mime']]}")
    response.headers["Cache-Control"] = "private, no-store"
    return response


@app.get("/analysis/<image_id>/artifact/<name>")
def analysis_artifact(image_id, name):
    conn = connect()
    try:
        owner = conn.execute("SELECT id FROM images WHERE id = ?", (image_id,)).fetchone()
    finally:
        conn.close()
    if owner is None:
        abort(404)
    folder = (Path(ANALYSIS_DIR) / image_id).resolve()
    target = (folder / name).resolve()
    if folder not in target.parents or not target.is_file():
        abort(404)
    return send_from_directory(str(folder), target.name)


@app.post("/analysis/faiss/rebuild")
def analysis_faiss_rebuild():
    outcome = analysis_orchestrator.rebuild_faiss_index()
    if outcome.get("ok"):
        flash(f"FAISS index rebuilt: {outcome.get('indexed', 0)} image embeddings.", "success")
    else:
        flash(f"FAISS index was not rebuilt: {outcome.get('reason', 'unavailable')}", "error")
    return redirect(url_for("analysis_index"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("WALLET_PORT", "5000")),
            debug=False, threaded=True)
