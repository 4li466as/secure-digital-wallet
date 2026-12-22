"""Opt-in reverse searches by public URL only. Never fetch or upload vault bytes."""
from __future__ import annotations

import ipaddress
import os
import re
import time
from urllib.parse import parse_qsl, urlsplit

import requests

from . import monthly_usage

ENDPOINT = "https://www.searchapi.io/api/v1/search"
KEY_VARIABLE = "SEARCHAPI_API_KEY"


def configured_key():
    return os.getenv(KEY_VARIABLE, "").strip()


def public_url(value):
    """Accept ordinary public image links. The server never connects to this host."""
    if not isinstance(value, str) or len(value) > 2048 or re.search(r"[\s\\\x00-\x1f\x7f]", value):
        return False
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower().rstrip(".")
        if (parsed.scheme not in ("http", "https") or not host or parsed.username is not None
                or parsed.port not in (None, 80, 443) or parsed.fragment or "%" in host):
            return False
        if any(re.search(r"token|signature|credential|password|api[-_]?key|^sig$|^key$", key, re.I)
               for key, _ in parse_qsl(parsed.query, keep_blank_values=True)):
            return False
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return ("." in host and not host.endswith((".localhost", ".local", ".internal", ".lan", ".home"))
                    and bool(re.fullmatch(r"[a-z0-9.-]+\.[a-z][a-z0-9-]+", host.encode("idna").decode())))
        return ip.is_global and not ip.is_multicast
    except (ValueError, UnicodeError):
        return False


def _parse(payload, key):
    """Keep links and titles supplied by SearchApi."""
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError
    if not any(k in payload for k in ("organic_results", "visual_matches")):
        if (payload.get("search_metadata") or {}).get("status") != "Success":
            raise ValueError
    groups = [("Visual match", payload.get("visual_matches", [])),
              ("Web result", payload.get("organic_results", []))]

    rows, seen = [], set()
    for kind, items in groups:
        if not isinstance(items, list):
            raise ValueError
        for item in items:
            if not isinstance(item, dict):
                raise ValueError
            link = item.get("link")
            if not public_url(link) or link in seen or key in link:
                continue
            title = item.get("title")
            if not isinstance(title, str) or not title.strip() or key in title:
                title = urlsplit(link).hostname
            rows.append(dict(title=title[:250], source_url=link, match_type=kind))
            seen.add(link)
            if len(rows) == 30:
                return rows
    if not rows and any(items for _, items in groups):
        raise ValueError
    return rows


def valid_key(key, url):
    return bool(key and len(key) <= 512 and key.isascii() and key.isprintable()
                and not any(c.isspace() for c in key) and key not in url)


def search(url, *, consent, key=""):
    """One provider request at most. Never forward credentials on redirects or log response text."""
    if not consent or not public_url(url):
        raise ValueError("Consent is required to share a public image URL with SearchApi.")
    key = configured_key() or key.strip()
    if not valid_key(key, url):
        raise ValueError(f"Enter a valid SearchApi key or set {KEY_VARIABLE} on the server.")

    started = time.monotonic()
    result = dict(state="error", results=[], reason="", http_status=None)
    try:
        response = monthly_usage.request(
            "searchapi", "GET", ENDPOINT, timeout=(6, 60),
            params={"url": url, "engine": "google_reverse_image"},
            headers={"Accept": "application/json", "Authorization": "Bearer " + key},
        )
        status = response.status_code
        result["http_status"] = status
        if status == 200:
            rows = _parse(response.json(), key)
            result.update(state="ok", results=rows)
        elif status in (401, 403):
            result["reason"] = "Access refused. Check the API key and subscription for this endpoint."
        elif status in (402, 429):
            result["reason"] = "Quota or rate limit reached. Check the provider dashboard before retrying."
        elif status in (400, 404, 422):
            result["reason"] = "Request rejected. Check that the public URL points directly to an image."
        else:
            result["reason"] = "The provider did not complete the search. No automatic retry was made."
    except monthly_usage.MonthlyLimitBlocked as exc:
        result.update(state="unavailable", reason=str(exc))
    except requests.Timeout:
        result["reason"] = "The provider timed out. Check your usage before trying again."
    except requests.RequestException:
        result["reason"] = "Could not complete the provider request. Check your connection and account."
    except (ValueError, TypeError, AttributeError):
        result["reason"] = "The provider returned an error or an unexpected response."
    result["elapsed_ms"] = round(1000 * (time.monotonic() - started))
    return result
