"""Separate, authenticated URL search so normal analyses do not consume API quotas."""
import hashlib
import json
import secrets
import time
from contextlib import closing
from urllib.parse import urlsplit

from flask import Blueprint, abort, flash, redirect, request, session, url_for

from integrations.reverse_image_search import monthly_usage, public_url as api
from wallet.config import utc_now_iso
from wallet.db import append_audit, connect

routes = Blueprint("url_search", __name__)


def history(conn, image_id):
    return [dict(provider="SearchApi", host=r["host"],
                 url_sha256=r["url_sha256"], requested_at=r["requested_at"],
                 **json.loads(r["result_json"]))
            for r in conn.execute("SELECT * FROM public_url_search WHERE image_id=? AND provider='searchapi'",
                                  (image_id,))]


def panel(conn, image_id):
    usage = monthly_usage.dashboard(conn)
    return dict(token=session.setdefault("url_search_token", secrets.token_urlsafe(32)),
                key_configured=bool(api.configured_key()), usage=usage,
                blocked=next(card["blocked"] for card in usage if card["provider"] == "searchapi"),
                history=history(conn, image_id))


def _start_search(conn, image_id, url):
    # Serialize checks for duplicate jobs. Provider quota is reserved at dispatch.
    conn.execute("BEGIN IMMEDIATE")
    if not conn.execute("SELECT 1 FROM images WHERE id=?", (image_id,)).fetchone():
        abort(404)
    digest = hashlib.sha256(url.encode()).hexdigest()
    old = conn.execute("SELECT * FROM public_url_search WHERE image_id=? AND provider='searchapi'",
                       (image_id,)).fetchone()
    if old:
        state = json.loads(old["result_json"])["state"]
        if state == "pending" and time.time() - old["started"] < 120:
            return None, "A search is already in progress. Refresh to see its result."
        if state == "ok" and old["url_sha256"] == digest and time.time() - old["started"] < 86400:
            return None, "Showing the saved result from the last 24 hours. No new request was made."
    blocked = next(card["blocked"] for card in monthly_usage.dashboard(conn)
                   if card["provider"] == "searchapi")
    if blocked:
        return None, blocked
    job = secrets.token_hex(16)
    conn.execute(
        "INSERT OR REPLACE INTO public_url_search "
        "(image_id, provider, request_id, started, requested_at, host, url_sha256, result_json) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (image_id, "searchapi", job, time.time(), utc_now_iso(), urlsplit(url).hostname, digest,
         json.dumps(dict(state="pending", results=[], reason="Request started. Refresh to check completion."))))
    append_audit(conn, "user", "reverse.searchapi.requested",
                 dict(image_id=image_id, request_id=job, url_sha256=digest, consent=True))
    return job, None


@routes.post("/analysis/<image_id>/url-search")
def submit(image_id):
    expected = session.get("url_search_token")
    token = request.form.get("url_search_token", "")
    if not expected or not token.isascii() or not secrets.compare_digest(token, expected):
        abort(403)
    back = url_for("image_analysis", image_id=image_id, _anchor="public-search")
    url = request.form.get("public_image_url", "").strip()
    consent = request.form.get("url_consent") == "on"
    if request.form.get("url_provider", "searchapi") != "searchapi":
        abort(400)
    if not consent or not api.public_url(url):
        flash("Enter a public image URL without credentials and confirm sharing with SearchApi.", "error")
        return redirect(url_for("image_analysis", image_id=image_id), 303)
    key = api.configured_key() or request.form.get("provider_key", "").strip()
    if not api.valid_key(key, url):
        flash(f"Enter a valid SearchApi key or set {api.KEY_VARIABLE} on the server.", "error")
        return redirect(url_for("image_analysis", image_id=image_id), 303)
    with closing(connect()) as conn:
        job, note = _start_search(conn, image_id, url)
    if not job:
        flash(note, "info")
        return redirect(url_for("image_analysis", image_id=image_id), 303)
    result = api.search(url, consent=consent, key=key)
    with closing(connect()) as conn:
        conn.execute("UPDATE public_url_search SET result_json=? WHERE request_id=?",
                     (json.dumps(result), job))
        append_audit(conn, "system", "reverse.searchapi.completed",
                     dict(image_id=image_id, request_id=job, state=result["state"],
                          count=len(result["results"]), http_status=result["http_status"]))
    return redirect(back, 303)
