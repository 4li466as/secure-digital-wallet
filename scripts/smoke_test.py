"""End-to-end correctness check without a browser.

    python scripts/smoke_test.py

Exercises: upload -> SHA-256/pHash -> General Scan (1 rank, then 4 ranks) ->
Custom Scan (social only) -> deepfake scores -> metadata flags -> report package
-> consented simulated NCCIA handoff -> audit chain verification and tamper
detection. Uses a throw-away data directory so your real vault is untouched.
"""
from __future__ import annotations

import io
import hashlib
import json
import os
import secrets
import sys
import tempfile
import time
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import numpy as np                     # noqa: E402
from PIL import Image                  # noqa: E402

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        failures.append(label)


def _image_bytes(seed: int, size: int = 360) -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    arr = np.stack([
        (xx * 255 // size),
        (yy * 255 // size),
        ((np.sin(xx / 21.0) + 1) * 127).astype(np.uint8),
    ], axis=-1).astype(np.uint8)
    arr = np.clip(arr.astype(np.int16) + rng.integers(0, 30, arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, "JPEG", quality=92)
    return buf.getvalue()


def wait_for_scan(client, scan_id: str, timeout: float = 300.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/scan/{scan_id}/status")
        data = res.get_json()
        job = data.get("job") or {}
        if job.get("state") in ("done", "error"):
            return job
        time.sleep(0.4)
    return {"state": "timeout"}


def main() -> int:
    # Keep the test out of a configured vault and let spawned workers
    # import this script without running the server's restart recovery.
    os.environ["WALLET_DATA_DIR"] = tempfile.mkdtemp(prefix="wallet-smoke-")
    for name in ("WALLET_PASSWORD", "WALLET_SECRET_KEY", "WALLET_ANALYSIS_DIR", "WALLET_FAISS_DIR"):
        os.environ.pop(name, None)
    from app import app
    from wallet import auth
    from wallet.db import connect, verify_audit
    from wallet.search import mpi_runtime

    client = app.test_client()
    password = secrets.token_urlsafe(24)
    auth.set_password(password)
    res = client.post("/login", data={"password": password})
    assert res.status_code == 302, "smoke login failed"

    res = client.get("/")
    check("dashboard renders", res.status_code == 200)

    res = client.post("/upload", data={
        "image": (io.BytesIO(_image_bytes(11)), "smoke_a.jpg"),
    }, content_type="multipart/form-data", follow_redirects=True)
    check("upload accepted", res.status_code == 200 and b"Registered" in res.data)

    conn = connect()
    rows = conn.execute("SELECT * FROM images").fetchall()
    conn.close()
    check("image registered with hashes", len(rows) == 1
          and len(rows[0]["sha256"]) == 64 and len(rows[0]["phash"]) == 16,
          f"{len(rows)} image(s)")

    res = client.post("/upload", data={
        "image": (io.BytesIO(_image_bytes(99)), "smoke_b.jpg"),
    }, content_type="multipart/form-data", follow_redirects=True)
    check("second upload accepted", b"Registered" in res.data)

    # ---------------------------------------------------------------- general
    res = client.post("/scan", data={"mode": "general", "ranks": "1",
                                     "deepfake_threshold": "50"}, follow_redirects=False)
    scan_id = res.headers.get("Location", "").rstrip("/").split("/")[-1]
    check("scan created", res.status_code == 302 and len(scan_id) == 12, scan_id)
    job = wait_for_scan(client, scan_id)
    check("scan finished", job.get("state") == "done", job.get("error", ""))

    conn = connect()
    scan = conn.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
    results = conn.execute("SELECT * FROM results WHERE scan_id=?", (scan_id,)).fetchall()
    conn.close()
    matches = [r for r in results if r["status"] == "match"]
    exact = [r for r in matches if r["exact_match"]]
    near = [r for r in matches if not r["exact_match"]]
    timings = json.loads(scan["timings"])
    check("transport recorded", scan["transport"] in
          ("mpi-mpi4py", "simulated-ranks", "serial-single-process"), scan["transport"])
    check("corpus built", scan["corpus_size"] >= 30, f"{scan['corpus_size']} candidates")
    check("exact SHA-256 match found", len(exact) >= 2, f"{len(exact)} exact")
    check("near matches found (>=60%)", len(near) >= 4, f"{len(near)} near")
    check("all stored matches meet the SHA-256 or 60 percent rule",
          all(r["exact_match"] or r["similarity"] >= 60 for r in matches))
    check("face-free candidates are explicitly unassessed",
          all(r["deepfake_score"] is None and r["deepfake_note"] for r in exact))
    manifest_path = Path(os.environ["WALLET_DATA_DIR"]) / "scans" / scan_id / "corpus_manifest.json"
    corpus = json.loads(manifest_path.read_text(encoding="utf-8"))
    check("General Scan stages candidates in all four simulated categories",
          {item["source_category"] for item in corpus["candidates"]} ==
          {"Surface web", "Social media", "Deep web", "Dark web"})
    check("metadata flags recorded", any(json.loads(r["metadata_flags"]) for r in matches))
    check("missing-metadata case present",
          any("no EXIF metadata" in flag
              for r in matches for flag in json.loads(r["metadata_flags"])))
    check("no-match counts recorded", sum(timings["no_match"].values()) > 0,
          str(timings["no_match"]))
    check("unavailable source recorded",
          any(r["status"] == "unavailable" and r["source_key"] == "dark_feed" for r in results))

    # ----------------------------------------------------------- 4-rank run
    res = client.post("/scan", data={"mode": "general", "ranks": "4",
                                     "deepfake_threshold": "35"}, follow_redirects=False)
    scan4 = res.headers.get("Location", "").rstrip("/").split("/")[-1]
    job = wait_for_scan(client, scan4)
    check("4-rank scan finished", job.get("state") == "done", job.get("error", ""))
    conn = connect()
    row4 = conn.execute("SELECT * FROM scans WHERE id=?", (scan4,)).fetchone()
    t4 = json.loads(row4["timings"])
    conn.close()
    check("per-rank stats for 4 ranks", len(t4["rank_stats"]) == 4,
          str([r["candidates"] for r in t4["rank_stats"]]))
    check("rank workload is balanced",
          max(r["candidates"] for r in t4["rank_stats"]) -
          min(r["candidates"] for r in t4["rank_stats"]) <= 6)

    # ------------------------------------------------------------- custom scan
    res = client.post("/scan", data={"mode": "custom", "sources": "social", "ranks": "2",
                                     "images": rows[0]["id"], "deepfake_threshold": "0"}, follow_redirects=False)
    scan_custom = res.headers.get("Location", "").rstrip("/").split("/")[-1]
    job = wait_for_scan(client, scan_custom)
    conn = connect()
    custom_results = conn.execute(
        "SELECT * FROM results WHERE scan_id=? AND status='match'", (scan_custom,)).fetchall()
    custom_scan = conn.execute("SELECT * FROM scans WHERE id=?", (scan_custom,)).fetchone()
    conn.close()
    check("custom scan finished", job.get("state") == "done", job.get("error", ""))
    check("custom scope respected",
          bool(custom_results) and all(r["source_key"] == "social" for r in custom_results),
          f"{len(custom_results)} match(es)")
    expected_transport = "mpi-mpi4py" if mpi_runtime() else "simulated-ranks"
    check(f"custom selection, two ranks ({expected_transport}) and zero threshold retained",
          custom_scan["transport"] == expected_transport and custom_scan["ranks"] == 2
          and json.loads(custom_scan["query_ids"]) == [rows[0]["id"]]
          and all(r["deepfake_threshold"] == 0 for r in custom_results))

    res = client.post("/scan", data={"mode": "custom", "ranks": "2"},
                      follow_redirects=True)
    check("empty custom scope rejected", b"at least one selected source" in res.data)
    res = client.post("/scan", data={"mode": "custom", "sources": ["social", "invalid-source"]},
                      follow_redirects=True)
    check("mixed allowed and unknown source rejected", b"Select only available sources" in res.data)
    res = client.post("/scan", data={"mode": "general", "images": "unknown-id"}, follow_redirects=True)
    check("unknown image does not expand selection to the entire vault", b"registered in this vault" in res.data)

    # ---------------------------------------------------------------- package
    res = client.post(f"/scan/{scan_id}/report", follow_redirects=False)
    report_url = res.headers.get("Location", "")
    report_id = report_url.rstrip("/").split("/")[-1]
    check("evidence package created", res.status_code == 302 and len(report_id) == 12, report_id)

    conn = connect()
    report = conn.execute("SELECT * FROM reports WHERE id=?", (report_id,)).fetchone()
    conn.close()
    pkg = Path(report["package_path"])
    check("package file exists", pkg.exists(), str(pkg))
    with zipfile.ZipFile(pkg) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
        indexed = dict(line.split("  ", 1)[::-1]
                       for line in zf.read("SHA256SUMS.txt").decode().splitlines())
        check("evidence ZIP hashes cover every exported file",
              set(indexed) == set(names) - {"SHA256SUMS.txt"} and
              all(hashlib.sha256(zf.read(path)).hexdigest() == expected for path, expected in indexed.items()))
    check("package has images + manifest + hashes",
          any(n.startswith("images/") for n in names)
          and "manifest.json" in names and "SHA256SUMS.txt" in names
          and "LIMITATIONS.txt" in names and "audit_chain.json" in names,
          f"{len(names)} entries")
    check("manifest carries model provenance and limitations",
          bool(manifest.get("model_provenance")) and bool(manifest.get("limitations")))

    res = client.get(f"/report/{report_id}/download")
    check("package downloads", res.status_code == 200 and len(res.data) > 1000)

    candidate = Path(exact[0]["evidence_path"])
    original = candidate.read_bytes()
    try:
        candidate.write_bytes(original + b"\ncontrolled integrity test")
        rejected = client.post(f"/scan/{scan_id}/report", follow_redirects=True)
        check("changed evidence rejected before export", b"changed since the scan" in rejected.data)
    finally:
        candidate.write_bytes(original)

    # no consent -> refused
    res = client.post(f"/report/{report_id}/handoff", data={}, follow_redirects=True)
    check("handoff refused without consent", b"Consent is required" in res.data)
    check("official channel withheld before review consent", b"https://complaint.nccia.gov.pk/" not in res.data)

    res = client.post(f"/report/{report_id}/handoff",
                      data={"consent": "on", "complainant": "Smoke Test"},
                      follow_redirects=False)
    check("simulated handoff recorded and official channel shown",
          res.status_code == 200 and b"SIM-NCCIA" in res.data and b"https://complaint.nccia.gov.pk/" in res.data)

    # ------------------------------------------------------------------ audit
    conn = connect()
    verification = verify_audit(conn)
    conn.close()
    check("audit chain intact", verification["ok"], f"{verification['records']} records")

    client.post("/audit/tamper", follow_redirects=True)
    conn = connect()
    broken = verify_audit(conn)
    conn.close()
    check("tamper detected", not broken["ok"], str(broken["issues"][:1]))

    client.post("/audit/undo", follow_redirects=True)
    conn = connect()
    healed = verify_audit(conn)
    conn.close()
    check("chain restored", healed["ok"])

    # -------------------------------------------------------------- pages load
    for path in ("/", "/scan", "/audit", "/benchmarks", f"/scan/{scan_id}",
                 f"/scan/{scan_custom}", f"/report/{report_id}",
                 f"/image/{rows[0]['id']}/thumb.png"):
        res = client.get(path)
        check(f"GET {path}", res.status_code == 200, str(res.status_code))

    print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILURE(S): {failures}"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
