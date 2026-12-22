"""SQLite persistence and the hash-linked audit log.

Audit record hash = SHA-256(prev_hash | timestamp | actor | action | payload).
Changing any stored payload breaks every following record, which is what the
"tamper demo" on the audit page demonstrates.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any, Iterable

from .config import DB_PATH, ensure_dirs, utc_now_iso

GENESIS_HASH = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id            TEXT PRIMARY KEY,
    original_name TEXT NOT NULL,
    mime          TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    sha256        TEXT NOT NULL,
    phash         TEXT NOT NULL,          -- 64-bit hash stored as 16 hex chars
    created_at    TEXT NOT NULL,
    vault_path    TEXT NOT NULL,
    notes         TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS public_url_search (
    image_id      TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    provider      TEXT NOT NULL,
    request_id    TEXT UNIQUE NOT NULL,
    started       REAL NOT NULL,
    requested_at  TEXT NOT NULL,
    host          TEXT NOT NULL,
    url_sha256    TEXT NOT NULL,
    result_json   TEXT NOT NULL,
    PRIMARY KEY (image_id, provider)
);

CREATE TABLE IF NOT EXISTS reverse_search_monthly_usage (
    provider TEXT NOT NULL,
    month    TEXT NOT NULL,
    used     INTEGER NOT NULL CHECK (used >= 0),
    PRIMARY KEY (provider, month)
);

CREATE TABLE IF NOT EXISTS scans (
    id              TEXT PRIMARY KEY,
    mode            TEXT NOT NULL,        -- general | custom
    scope           TEXT NOT NULL,        -- json list of source keys
    ranks           INTEGER NOT NULL,
    transport       TEXT NOT NULL,        -- mpi-mpi4py | simulated-ranks
    query_ids       TEXT NOT NULL,        -- json list of image ids
    status          TEXT NOT NULL,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    corpus_size     INTEGER DEFAULT 0,
    match_count     INTEGER DEFAULT 0,
    deepfake_threshold REAL DEFAULT 50,
    timings         TEXT DEFAULT '{}',
    notes           TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id         TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    image_id        TEXT NOT NULL,
    status          TEXT NOT NULL,        -- match | no-match | unavailable
    source_category TEXT NOT NULL,
    source_key      TEXT NOT NULL,
    source_ref      TEXT NOT NULL,
    candidate_kind  TEXT DEFAULT '',
    candidate_sha256 TEXT DEFAULT '',
    candidate_phash TEXT DEFAULT '',
    similarity      REAL DEFAULT 0,
    exact_match     INTEGER DEFAULT 0,
    rank            INTEGER DEFAULT 0,
    scan_ms         REAL DEFAULT 0,
    deepfake_score  REAL,
    deepfake_model  TEXT DEFAULT '',
    deepfake_device TEXT DEFAULT '',
    deepfake_note   TEXT DEFAULT '',
    deepfake_threshold REAL DEFAULT 50,
    metadata        TEXT DEFAULT '{}',
    metadata_flags  TEXT DEFAULT '[]',
    evidence_sha256 TEXT DEFAULT '',
    collected_at    TEXT DEFAULT '',
    evidence_path   TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS audit (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    payload     TEXT NOT NULL,
    prev_hash   TEXT NOT NULL,
    record_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    id            TEXT PRIMARY KEY,
    scan_id       TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    package_path  TEXT NOT NULL,
    package_sha256 TEXT NOT NULL,
    consented     INTEGER DEFAULT 0,
    submitted_at  TEXT,
    complaint_ref TEXT DEFAULT '',
    channel       TEXT DEFAULT ''
);
"""


def connect() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    ensure_dirs()
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
        if conn.execute("SELECT COUNT(*) AS n FROM audit").fetchone()["n"] == 0:
            append_audit(conn, "system", "audit.genesis",
                         {"note": "SecureDigitalWallet audit chain initialised"})
            conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------- audit chain
def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _record_hash(prev_hash: str, ts: str, actor: str, action: str, payload_json: str) -> str:
    material = f"{prev_hash}|{ts}|{actor}|{action}|{payload_json}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def append_audit(conn: sqlite3.Connection, actor: str, action: str, payload: Any) -> dict:
    row = conn.execute(
        "SELECT record_hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
    prev = row["record_hash"] if row else GENESIS_HASH
    ts = utc_now_iso()
    payload_json = _canonical(payload)
    rec = _record_hash(prev, ts, actor, action, payload_json)
    cur = conn.execute(
        "INSERT INTO audit (ts, actor, action, payload, prev_hash, record_hash)"
        " VALUES (?,?,?,?,?,?)",
        (ts, actor, action, payload_json, prev, rec))
    conn.commit()
    return {"id": cur.lastrowid, "ts": ts, "actor": actor, "action": action,
            "payload": payload_json, "prev_hash": prev, "record_hash": rec}


def audit_records(conn: sqlite3.Connection) -> Iterable[sqlite3.Row]:
    return conn.execute("SELECT * FROM audit ORDER BY id ASC").fetchall()


def verify_audit(conn: sqlite3.Connection) -> dict:
    """Recompute the whole chain and report the first broken link."""
    rows = audit_records(conn)
    issues: list[dict] = []
    prev = GENESIS_HASH
    for row in rows:
        expected = _record_hash(prev, row["ts"], row["actor"], row["action"], row["payload"])
        if row["prev_hash"] != prev:
            issues.append({"id": row["id"], "problem": "prev_hash does not match previous record",
                           "expected_prev": prev, "stored_prev": row["prev_hash"]})
        if row["record_hash"] != expected:
            issues.append({"id": row["id"], "problem": "record_hash does not match recomputed hash",
                           "expected": expected, "stored": row["record_hash"]})
        prev = row["record_hash"]
    return {
        "ok": not issues,
        "records": len(rows),
        "verified_at": utc_now_iso(),
        "head": rows[-1]["record_hash"] if rows else GENESIS_HASH,
        "issues": issues,
    }


def recover_stuck_scans(conn: sqlite3.Connection) -> int:
    """Mark scans left in 'running' by a restart as failed.

    The job registry lives in memory, so after a restart no thread can finish a
    scan that was running. Without this, the UI would show 'running' forever.
    """
    rows = conn.execute("SELECT id, started_at FROM scans WHERE status = 'running'").fetchall()
    if not rows:
        return 0
    for row in rows:
        conn.execute("UPDATE scans SET status='failed', finished_at=?, notes=? WHERE id=?",
                     (utc_now_iso(), "interrupted by a server restart", row["id"]))
        append_audit(conn, "system", "scan.interrupted", {
            "scan_id": row["id"], "started_at": row["started_at"],
            "reason": "process restarted before the scan finished"})
    conn.commit()
    return len(rows)


def tamper_for_demo(conn: sqlite3.Connection) -> dict | None:
    """Deliberately modify a stored payload without recomputing its hash."""
    rows = conn.execute(
        "SELECT * FROM audit WHERE action NOT IN ('audit.genesis','audit.tamper_demo')"
        " ORDER BY id DESC LIMIT 1").fetchall()
    if not rows:
        return None
    row = rows[0]
    payload = json.loads(row["payload"])
    payload["tamper_demo"] = "payload edited after the fact (integrity demo)"
    conn.execute("UPDATE audit SET payload = ? WHERE id = ?",
                 (_canonical(payload), row["id"]))
    conn.commit()
    return {"id": row["id"], "action": row["action"]}


def undo_tamper_demo(conn: sqlite3.Connection) -> int:
    """Remove the demo marker and re-seal the chain hashes (demo convenience)."""
    rows = conn.execute("SELECT * FROM audit ORDER BY id ASC").fetchall()
    prev = GENESIS_HASH
    fixed = 0
    for row in rows:
        payload = json.loads(row["payload"])
        changed = False
        if "tamper_demo" in payload:
            payload.pop("tamper_demo")
            changed = True
        payload_json = _canonical(payload)
        rec = _record_hash(prev, row["ts"], row["actor"], row["action"], payload_json)
        if changed or rec != row["record_hash"] or row["prev_hash"] != prev:
            conn.execute("UPDATE audit SET payload=?, prev_hash=?, record_hash=? WHERE id=?",
                         (payload_json, prev, rec, row["id"]))
            fixed += 1
        prev = rec
    conn.commit()
    return fixed
