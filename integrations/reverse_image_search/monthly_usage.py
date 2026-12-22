"""Persistent request budgets for the wallet's two metered providers."""
from contextlib import closing
from datetime import datetime, timezone
import os

import requests
from urllib3.exceptions import MaxRetryError, NewConnectionError

from wallet.db import connect

LIMITS = {
    "searchapi": ("SearchApi", "SEARCHAPI_MONTHLY_LIMIT", 100),
    "saucenao": ("SauceNAO", "SAUCENAO_MONTHLY_LIMIT", 100),
}


class MonthlyLimitBlocked(Exception):
    """The application stopped a request before contacting the provider."""


def _utc_now():
    return datetime.now(timezone.utc)


def _month(now):
    return now.date().replace(day=1).isoformat()


def _next_month(now):
    if now.month == 12:
        return now.date().replace(year=now.year + 1, month=1, day=1).isoformat()
    return now.date().replace(month=now.month + 1, day=1).isoformat()


def _limit(provider):
    _, variable, default = LIMITS[provider]
    raw = os.getenv(variable, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if 0 <= value <= 2**31 - 1 else None


def _blocked(provider, limit, used, reset):
    name, variable, _ = LIMITS[provider]
    if limit is None:
        return f"Set {variable} to enable {name} searches."
    if limit == 0:
        return f"{name} searches are disabled by {variable}."
    if used >= limit:
        return f"{name} monthly limit reached. Requests resume {reset} at 00:00 UTC."
    return ""


def dashboard(conn):
    now = _utc_now()
    reset = _next_month(now)
    totals = dict(conn.execute(
        "SELECT provider, used FROM reverse_search_monthly_usage WHERE month = ?",
        (_month(now),),
    ).fetchall())
    cards = []
    for provider, (name, _, _) in LIMITS.items():
        limit = _limit(provider)
        used = totals.get(provider, 0)
        percentage = used * 100 // limit if limit else None
        cards.append(dict(
            provider=provider, name=name, used=used, limit=limit,
            remaining=max(0, limit - used) if limit is not None else None,
            percentage=percentage, warning=bool(limit and 5 * used >= 4 * limit),
            reset=reset, blocked=_blocked(provider, limit, used, reset),
        ))
    return cards


def _reserve(provider):
    limit = _limit(provider)
    now = _utc_now()
    if limit is None or limit == 0:
        raise MonthlyLimitBlocked(_blocked(provider, limit, 0, _next_month(now)))
    with closing(connect()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        now = _utc_now()
        month = _month(now)
        cursor = conn.execute(
            """INSERT INTO reverse_search_monthly_usage (provider, month, used)
               VALUES (?, ?, 1)
               ON CONFLICT (provider, month) DO UPDATE SET used = used + 1
               WHERE used < ?""",
            (provider, month, limit),
        )
        if cursor.rowcount == 0:
            raise MonthlyLimitBlocked(_blocked(provider, limit, limit, _next_month(now)))
    return month


def _release(provider, month):
    with closing(connect()) as conn, conn:
        conn.execute(
            "UPDATE reverse_search_monthly_usage SET used = used - 1 WHERE provider = ? AND month = ?",
            (provider, month),
        )


def request(provider, method, endpoint, *, timeout, **kwargs):
    """Dispatch a prepared request once, counting errors that can follow transmission."""
    with requests.Session() as session:
        prepared = session.prepare_request(requests.Request(method, endpoint, **kwargs))
        settings = session.merge_environment_settings(prepared.url, {}, None, None, None)
        month = _reserve(provider)
        try:
            return session.send(prepared, timeout=timeout, allow_redirects=False, **settings)
        except requests.ConnectTimeout:
            _release(provider, month)
            raise
        except requests.ConnectionError as exc:
            failure = exc.args[0] if exc.args else None
            if isinstance(failure, MaxRetryError) and isinstance(failure.reason, NewConnectionError):
                _release(provider, month)
            raise
