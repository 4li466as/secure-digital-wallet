"""Persistence for integrated analysis results.

A new table ``image_analysis`` is created next to the existing tables.  The
existing tables (images, scans, results, audit, reports) are not altered.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

from analysis.analysis_status import summary_state
from wallet.config import utc_now_iso

TABLE_SQL = """
CREATE TABLE IF NOT EXISTS image_analysis (
    image_id    TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    status      TEXT NOT NULL,
    result_json TEXT NOT NULL
);
"""


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(TABLE_SQL)
    conn.commit()


def save_result(conn: sqlite3.Connection, image_id: str, result: dict[str, Any]) -> None:
    ensure_table(conn)
    conn.execute(
        "INSERT INTO image_analysis (image_id, created_at, status, result_json)"
        " VALUES (?,?,?,?)"
        " ON CONFLICT(image_id) DO UPDATE SET"
        " created_at=excluded.created_at, status=excluded.status,"
        " result_json=excluded.result_json",
        (image_id, result.get("generated_at") or utc_now_iso(),
         result.get("overall", "completed"),
         json.dumps(result, default=str)))
    conn.commit()


def load_result(conn: sqlite3.Connection, image_id: str) -> dict[str, Any] | None:
    try:
        row = conn.execute(
            "SELECT * FROM image_analysis WHERE image_id = ?", (image_id,)).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None:
        return None
    try:
        result = json.loads(row["result_json"])
    except Exception:
        return None
    result.setdefault("generated_at", row["created_at"])
    result.setdefault("overall", row["status"])
    components = result.get("components", [])
    local_components = [component for component in components
                        if component.get("name") != "reverse_image_search"]
    if len(local_components) != len(components):
        result["components"] = local_components
        if result["overall"] == "partial":
            result["overall"] = summary_state(local_components)
    return result


def list_results(conn: sqlite3.Connection) -> dict[str, dict[str, str]]:
    try:
        rows = conn.execute(
            "SELECT image_id, created_at, status FROM image_analysis").fetchall()
    except sqlite3.OperationalError:
        return {}
    return {r["image_id"]: {"created_at": r["created_at"], "status": r["status"]}
            for r in rows}


def delete_result(conn: sqlite3.Connection, image_id: str) -> None:
    try:
        conn.execute("DELETE FROM image_analysis WHERE image_id = ?", (image_id,))
        conn.commit()
    except sqlite3.OperationalError:
        pass
