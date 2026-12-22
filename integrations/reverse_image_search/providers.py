"""Multi-provider reverse image search (TraceLens-inspired).

Each provider is a plain function returning a list of result dicts with a
common schema. Bing, Yandex, Google Lens and TinEye have no adapters in this
project. No TraceLens source code is copied; the HTTP endpoints and
result normalization follow the upstream logic.
"""

from __future__ import annotations

import io
import re
from typing import Any

import requests

from . import monthly_usage

BROWSER_PROVIDERS = ("bing_visual", "yandex", "google_lens", "tineye")
NO_BROWSER_ADAPTER = "This project does not implement an adapter for this provider."


def _result(provider: str, url: str = "", title: str = "", thumb: str = "",
            match_type: str = "similar", score: float | None = None, confidence: float | None = None,
            text: str = "", metadata: dict | None = None) -> dict[str, Any]:
    return {
        "provider": provider,
        "source_url": url,
        "page_title": title,
        "thumbnail_url": thumb,
        "match_type": match_type,
        "similarity_score": round(float(score), 4) if score is not None else None,
        "confidence": round(float(confidence), 4) if confidence is not None else None,
        "extracted_text": text,
        "metadata": metadata or {"provider": provider},
    }


def iqdb_search(image_bytes: bytes, timeout: int = 30) -> list[dict[str, Any]]:
    results = []
    try:
        files = {"file": ("image.jpg", io.BytesIO(image_bytes), "image/jpeg")}
        resp = requests.post("https://iqdb.org/", files=files, timeout=timeout)
        resp.raise_for_status()
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(resp.text, "html.parser")
        for table in soup.find_all("table"):
            header = table.find("th")
            if not header:
                continue
            header_text = header.get_text(strip=True).lower()
            if header_text not in {"best match", "additional match", "possible match"}:
                continue
            links = table.find_all("a")
            for link in links:
                href = link.get("href", "")
                if not href or href.startswith("#"):
                    continue
                if href.startswith("//"):
                    href = "https:" + href
                score = re.search(r"(\d+(?:\.\d+)?)\s*%\s*similarity",
                                  table.get_text(" ", strip=True), re.I)
                similarity = float(score.group(1)) / 100.0 if score else None
                img_tag = link.find("img")
                title = img_tag.get("title", "") if img_tag else ""
                thumb = img_tag.get("src", "") if img_tag else ""
                if thumb.startswith("//"):
                    thumb = "https:" + thumb
                elif thumb.startswith("/"):
                    thumb = "https://iqdb.org" + thumb
                results.append(_result("iqdb", href, title or header_text, thumb,
                                       "similar", similarity, similarity * 0.75 if similarity is not None else None,
                                       metadata={"provider": "iqdb", "header": header_text}))
                break
    except Exception as exc:
        results.append(_result("iqdb", match_type="error", metadata={"provider": "iqdb", "error": str(exc)}))
    return results


def saucenao_search(image_bytes: bytes, api_key: str = "", timeout: int = 30) -> list[dict[str, Any]]:
    import os
    if not api_key:
        api_key = os.environ.get("SAUCENAO_API_KEY", "") or os.environ.get("SAUCENAO_KEY", "")
    api_key = api_key.strip()

    def clean(value):
        if api_key and isinstance(value, str):
            return value.replace(api_key, "[redacted]")
        return value

    results = []
    try:
        params = {"output_type": "2", "numres": "10", "db": "999"}
        files = {"file": ("image.jpg", io.BytesIO(image_bytes), "image/jpeg")}
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = monthly_usage.request(
            "saucenao", "POST", "https://saucenao.com/search.php", timeout=timeout,
            params=params, data={"api_key": api_key} if api_key else {},
            files=files, headers=headers,
        )
        resp.raise_for_status()
        if 300 <= resp.status_code < 400:
            raise requests.HTTPError(response=resp)
        data = resp.json()
        status = int(data.get("header", {}).get("status", 0))
        if status != 0:
            return [_result("saucenao", match_type="error",
                            metadata={"provider": "saucenao", "error": f"API status {status}"})]
        if "results" not in data:
            return results
        for item in data["results"]:
            header = item.get("header", {})
            rdata = item.get("data", {})
            raw_score = header.get("similarity")
            similarity = float(raw_score) / 100.0 if raw_score not in (None, "") else None
            thumb = header.get("thumbnail", "")
            source_url = ""
            ext_urls = rdata.get("ext_urls", [])
            if ext_urls:
                source_url = ext_urls[0]
            elif rdata.get("source"):
                source_url = rdata["source"]
            title_parts = []
            if rdata.get("title"):
                title_parts.append(rdata["title"])
            if rdata.get("member_name"):
                title_parts.append(f"by {rdata['member_name']}")
            if rdata.get("author_name"):
                title_parts.append(f"by {rdata['author_name']}")
            page_title = " ".join(title_parts) or header.get("index_name", "SauceNAO result")
            results.append(_result("saucenao", clean(source_url), clean(page_title), clean(thumb),
                                   "similar", similarity, similarity * 0.80 if similarity is not None else None,
                                   text=clean(rdata.get("material", "")),
                                   metadata={"provider": "saucenao",
                                             "index_id": clean(header.get("index_id")),
                                             "index_name": clean(header.get("index_name"))}))
    except monthly_usage.MonthlyLimitBlocked:
        raise
    except Exception as exc:
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            error = f"HTTP {exc.response.status_code}"
        elif isinstance(exc, requests.Timeout):
            error = "request timed out"
        elif isinstance(exc, requests.ConnectionError):
            error = "connection failed"
        else:
            error = f"provider response could not be processed ({type(exc).__name__})"
        results.append(_result("saucenao", match_type="error",
                               metadata={"provider": "saucenao", "error": error}))
    return results


def wikimedia_search(search_terms: list[str], timeout: int = 20) -> list[dict[str, Any]]:
    results = []
    seen = set()
    queries = list(search_terms or [])[:5]
    for query in queries:
        try:
            params = {
                "action": "query", "format": "json", "generator": "search",
                "gsrnamespace": "6", "gsrsearch": query, "gsrlimit": "5",
                "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": "300",
            }
            headers = {"User-Agent": "SecureDigitalWallet/1.0 (image investigation tool)"}
            resp = requests.get("https://commons.wikimedia.org/w/api.php", params=params,
                                headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("query", {}).get("pages", {})
            for _pid, page in pages.items():
                imageinfo = (page.get("imageinfo") or [{}])[0]
                page_url = imageinfo.get("descriptionurl", "")
                if page_url in seen:
                    continue
                seen.add(page_url)
                thumb_url = imageinfo.get("thumburl", "")
                title = page.get("title", "").replace("File:", "")
                extmeta = imageinfo.get("extmetadata", {}) or {}
                description = ""
                if extmeta.get("ImageDescription"):
                    import re, html
                    description = extmeta["ImageDescription"].get("value", "")
                    description = re.sub(r"<[^>]+>", "", html.unescape(description))
                results.append(_result("wikimedia", page_url, title, thumb_url,
                                       "entity", text=description[:500],
                                       metadata={"provider": "wikimedia", "search_query": query,
                                                 "mime": imageinfo.get("mime"),
                                                 "width": imageinfo.get("width"),
                                                 "height": imageinfo.get("height")}))
        except Exception as exc:
            results.append(_result("wikimedia", match_type="error",
                                   metadata={"provider": "wikimedia", "query": query, "error": str(exc)}))
    return results


def web_search_text(queries: list[str], timeout: int = 20) -> list[dict[str, Any]]:
    results = []
    seen = set()
    for query in (queries or [])[:3]:
        try:
            resp = requests.post("https://html.duckduckgo.com/html/",
                                 data={"q": query},
                                 headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
            resp.raise_for_status()
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(resp.text, "html.parser")
            if getattr(resp, "status_code", 200) == 202 or soup.select_one("#challenge-form, #anomaly-modal"):
                raise ValueError("Search provider returned a challenge instead of final results.")
            for link in soup.select(".result__a, .result__url")[:5]:
                href = link.get("href", "")
                if href.startswith("//"):
                    href = "https:" + href
                elif href.startswith("/"):
                    href = "https://html.duckduckgo.com" + href
                if not href or href in seen:
                    continue
                seen.add(href)
                title = link.get_text(strip=True)
                snippet_el = link.find_next(class_="result__snippet")
                snippet = snippet_el.get_text(strip=True) if snippet_el else ""
                results.append(_result("web_search", href, title or "Web search result", "",
                                       "text", text=snippet,
                                       metadata={"provider": "web_search", "search_query": query}))
        except Exception as exc:
            results.append(_result("web_search", match_type="error",
                                   metadata={"provider": "web_search", "query": query, "error": str(exc)}))
    return results


def _google_result_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for key, mtype in (("full_matching_images", "full"),
                       ("partial_matching_images", "partial"),
                       ("visually_similar_images", "visually_similar")):
        for item in data.get(key, []) or []:
            out.append(_result("google_web_detection",
                               url=item.get("url", "") or item.get("image_url", ""),
                               title=item.get("page_title", "") or item.get("title", ""),
                               match_type=mtype,
                               score=item.get("score"),
                               metadata={"provider": "google_web_detection",
                                         "category": item.get("match_category", mtype)}))
    for page in data.get("pages_with_matching_images", []) or []:
        out.append(_result("google_web_detection",
                           url=page.get("page_url", "") or page.get("url", ""),
                           title=page.get("page_title", "") or page.get("title", ""),
                           match_type="page_with_matching_image",
                           score=page.get("score"),
                           metadata={"provider": "google_web_detection",
                                     "full_matching_image_urls": page.get("full_matching_image_urls", []),
                                     "partial_matching_image_urls": page.get("partial_matching_image_urls", []),
                                     "similar_image_urls": page.get("similar_image_urls", [])}))
    return out


def provider_availability() -> dict[str, Any]:
    """Report which providers are usable in this environment."""
    import os
    avail = {
        "iqdb": {"available": True, "reason": ""},
        "saucenao": {"available": True, "reason": "API key optional; without key limited access"},
        "wikimedia": {"available": True, "reason": ""},
        "web_search": {"available": True, "reason": "DuckDuckGo HTML endpoint"},
        "google_web_detection": {"available": False, "reason": "credentials required"},
    }
    avail.update({name: {"available": False, "reason": NO_BROWSER_ADAPTER}
                  for name in BROWSER_PROVIDERS})
    try:
        from integrations.reverse_image_search.client import credentials_status
        cok, creason = credentials_status(discover=False)
        avail["google_web_detection"] = {"available": cok, "reason": creason}
    except Exception as exc:
        avail["google_web_detection"] = {"available": False, "reason": str(exc)}
    if not (os.environ.get("SAUCENAO_API_KEY") or os.environ.get("SAUCENAO_KEY")):
        avail["saucenao"]["reason"] = (
            "No API key configured. Set SAUCENAO_API_KEY (or SAUCENAO_KEY); "
            "without a key SauceNAO allows only limited low-rate access.")
    return avail


def run_multi_search(image_bytes: bytes, consent: bool = False,
                    search_terms: list[str] | None = None,
                    api_keys: dict | None = None) -> dict[str, Any]:
    if not consent:
        return {"providers": [], "results": [], "consent": False,
                "reason": "consent required"}
    api_keys = api_keys or {}
    all_results: list[dict[str, Any]] = []
    provider_status: list[dict[str, Any]] = []

    def _friendly(exc):
        text = f"{type(exc).__name__}: {exc}"
        low = text.lower()
        if "429" in low or "too many requests" in low:
            return f"rate limited by provider (HTTP 429): {text[:180]}"
        if "403" in low or "forbidden" in low:
            return f"provider refused the request (HTTP 403); check the API key: {text[:180]}"
        if "401" in low or "unauthorized" in low:
            return f"provider rejected the API key (HTTP 401): {text[:180]}"
        if "timed out" in low or "timeout" in low:
            return f"request timed out: {text[:180]}"
        if "connection" in low:
            return f"connection failed: {text[:180]}"
        return text[:300]

    def _retryable(msg):
        low = msg.lower()
        return ("429" in low or "too many requests" in low or "timed out" in low
                or "timeout" in low or "connection" in low
                or any(code in low for code in ("http 500", "http 502", "http 503", "http 504", " 500 ", " 502 ", " 503 ", " 504 ")))

    def _run(name, fn):
        import time
        t0 = time.perf_counter()
        last_reason = "unknown error"
        attempts = 0
        for attempt in range(3):
            attempts = attempt + 1
            try:
                res = fn()
                errors = [r for r in (res or []) if r.get("match_type") == "error"]
                good = [r for r in (res or []) if r.get("match_type") != "error"]
                if errors and not good:
                    detail = "; ".join(str((e.get("metadata") or {}).get("error", ""))
                                      for e in errors)[:300]
                    raise RuntimeError(detail or "provider returned an error")
                entry = {"provider": name, "state": "ok", "count": len(good),
                         "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                         "attempts": attempts}
                if errors:
                    entry["note"] = f"{len(errors)} partial error(s)"
                provider_status.append(entry)
                return good
            except monthly_usage.MonthlyLimitBlocked as exc:
                provider_status.append({"provider": name, "state": "unavailable", "count": 0,
                                        "reason": str(exc), "attempts": attempts - 1,
                                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)})
                return []
            except Exception as exc:
                last_reason = _friendly(exc)
                if attempt < 2 and _retryable(last_reason):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                break
        provider_status.append({"provider": name, "state": "error", "count": 0,
                                "reason": last_reason,
                                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                                "attempts": attempts})
        return []

    # IQDB
    all_results += _run("iqdb", lambda: iqdb_search(image_bytes))
    # SauceNAO (key from env or caller)
    sauce_key = api_keys.get("saucenao", "") or __import__("os").environ.get("SAUCENAO_API_KEY", "")
    all_results += _run("saucenao", lambda: saucenao_search(image_bytes, sauce_key))
    if not (sauce_key or __import__("os").environ.get("SAUCENAO_KEY")):
        provider_status[-1]["configuration"] = "Set SAUCENAO_API_KEY for authenticated access."
    # Google Web Detection (if creds)
    google_data = None
    try:
        from integrations.reverse_image_search.client import credentials_status, search
        cok, creason = credentials_status()
    except Exception as exc:
        cok, creason = False, str(exc)
    if cok:
        def google_rows():
            nonlocal google_data
            data = search(image_bytes)
            rows = _google_result_rows(data)
            google_data = data
            return rows

        all_results += _run("google_web_detection", google_rows)
    else:
        provider_status.append({"provider": "google_web_detection", "state": "unavailable",
                                "count": 0, "reason": creason or "credentials required"})
    # Wikimedia + web search (text-based, need terms)
    terms = search_terms or []
    if terms:
        all_results += _run("wikimedia", lambda: wikimedia_search(terms))
        all_results += _run("web_search", lambda: web_search_text(terms))

    for name in BROWSER_PROVIDERS:
        provider_status.append({"provider": name, "state": "unavailable",
                                "count": 0, "reason": NO_BROWSER_ADAPTER})

    # ranking/dedup by source_url
    seen = set()
    ranked = []
    for r in all_results:
        key = r.get("source_url") or (r.get("provider"), r.get("page_title"))
        if key in seen:
            continue
        seen.add(key)
        ranked.append(r)
    ranked.sort(key=lambda r: (r.get("confidence") or 0.0), reverse=True)

    return {
        "consent": True,
        "providers": provider_status,
        "results": ranked,
        "count": len(ranked),
        "google_web_detection": google_data,
        "variants_note": "Image variants (resized/cropped/grayscale/sharpened) can be searched separately.",
    }
