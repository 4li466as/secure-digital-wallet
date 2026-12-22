"""Google Cloud Vision Web Detection (reverse image search).

Uses the official ``google-cloud-vision`` Python client to run Web Detection on
the uploaded image bytes.  Only publicly available web matches are retrieved;
no private image is uploaded unless the operator configures credentials and
runs the analysis.

Credentials (any one):
  * ``GOOGLE_APPLICATION_CREDENTIALS`` / ``WALLET_GOOGLE_APPLICATION_CREDENTIALS``
    pointing at a service-account JSON file.
  * ``GOOGLE_CLOUD_VISION_CREDENTIALS_JSON`` / ``GOOGLE_SERVICE_ACCOUNT_JSON``
    containing the service-account JSON.
  * ``GOOGLE_API_KEY`` / ``GOOGLE_CLOUD_VISION_API_KEY`` for an API key.
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any

from PIL import Image

from analysis.analysis_status import OK, UNAVAILABLE, make

MODEL_LABEL = "TraceLens-style multi-provider reverse image search"
COMPONENT_NAME = "reverse_image_search"


# ---------------------------------------------------------------- credentials
def dependency_status() -> tuple[bool, str]:
    try:
        import google.cloud.vision  # noqa: F401
    except Exception as exc:
        return False, f"google-cloud-vision is not installed: {type(exc).__name__}: {exc}"
    return True, ""


_CRED_VARS = (
    "GOOGLE_APPLICATION_CREDENTIALS",
    "WALLET_GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_WEB_DETECTION_CREDENTIALS",
    "GOOGLE_CLOUD_VISION_CREDENTIALS",
)
_JSON_VARS = (
    "GOOGLE_CLOUD_VISION_CREDENTIALS_JSON",
    "GOOGLE_SERVICE_ACCOUNT_JSON",
    "GOOGLE_APPLICATION_CREDENTIALS_JSON",
)
_API_KEY_VARS = (
    "GOOGLE_API_KEY",
    "GOOGLE_CLOUD_VISION_API_KEY",
    "WALLET_GOOGLE_API_KEY",
)


def _api_key() -> str:
    for var in _API_KEY_VARS:
        value = os.environ.get(var, "").strip()
        if value:
            return value
    return ""


def _service_account_info() -> Any:
    for var in _JSON_VARS:
        raw = os.environ.get(var, "").strip()
        if raw:
            try:
                return json.loads(raw)
            except Exception:
                pass
    for var in _CRED_VARS:
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        if raw.startswith("{"):
            try:
                return json.loads(raw)
            except Exception:
                continue
        path = Path(raw)
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                # Treat as a credential file path handled by the client library.
                return None
    return None


def credentials_status(*, discover: bool = True) -> tuple[bool, str]:
    if _api_key():
        return True, ""
    info = _service_account_info()
    if isinstance(info, dict):
        return True, ""
    for var in _CRED_VARS:
        raw = os.environ.get(var, "").strip()
        if raw and not raw.startswith("{") and Path(raw).is_file():
            return True, ""
    if not discover:
        # google.auth.default may contact a metadata server. Page rendering
        # must stay local, even on an offline laptop or a cloud host.
        return False, (
            "No explicit Google credentials found. Configure GOOGLE_API_KEY or "
            "GOOGLE_APPLICATION_CREDENTIALS. Automatic credential discovery runs "
            "only for a consented search. Other providers work independently."
        )
    try:
        import google.auth

        creds, _project = google.auth.default()
        if creds is not None:
            return True, ""
    except Exception:
        pass
    return False, (
        "Google Cloud Vision credentials are not configured. Set GOOGLE_API_KEY "
        "(or GOOGLE_CLOUD_VISION_API_KEY / WALLET_GOOGLE_API_KEY) to an API key "
        "with the Cloud Vision API enabled, or set GOOGLE_APPLICATION_CREDENTIALS "
        "to the path of a service-account JSON file. "
        "Setup steps: docs/REVERSE_IMAGE_SEARCH_SETUP.md."
    )


def status() -> dict[str, Any]:
    ok, reason = dependency_status()
    if not ok:
        return {"available": False, "model": MODEL_LABEL, "device": "cloud",
                "reason": reason}
    cok, creason = credentials_status(discover=False)
    if not cok:
        return {"available": False, "model": MODEL_LABEL, "device": "cloud",
                "reason": creason}
    return {"available": True, "model": MODEL_LABEL, "device": "cloud", "reason": ""}


model_status = status


# ------------------------------------------------------------------- client
_CLIENT = None
_CLIENT_ERROR = ""


def _client():
    global _CLIENT, _CLIENT_ERROR
    if _CLIENT is not None:
        return _CLIENT
    ok, reason = dependency_status()
    if not ok:
        raise RuntimeError(reason)
    cok, creason = credentials_status()
    if not cok:
        raise RuntimeError(creason)
    from google.cloud import vision

    api_key = _api_key()
    info = _service_account_info()
    try:
        if api_key:
            _CLIENT = vision.ImageAnnotatorClient(
                client_options={"api_key": api_key})
        elif isinstance(info, dict):
            from google.oauth2 import service_account

            creds = service_account.Credentials.from_service_account_info(info)
            _CLIENT = vision.ImageAnnotatorClient(credentials=creds)
        else:
            _CLIENT = vision.ImageAnnotatorClient()
        _CLIENT_ERROR = ""
        return _CLIENT
    except Exception as exc:
        _CLIENT_ERROR = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(_CLIENT_ERROR) from exc


def _as_bytes(raw_bytes: Any) -> bytes:
    if isinstance(raw_bytes, (bytes, bytearray)):
        return bytes(raw_bytes)
    if isinstance(raw_bytes, (str, Path)):
        return Path(raw_bytes).read_bytes()
    if isinstance(raw_bytes, Image.Image):
        buf = io.BytesIO()
        raw_bytes.save(buf, "PNG")
        return buf.getvalue()
    # file-like
    if hasattr(raw_bytes, "read"):
        data = raw_bytes.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        return bytes(data)
    raise TypeError(f"unsupported image input: {type(raw_bytes)!r}")


def _text(value: Any) -> str:
    if value is None:
        return ""
    try:
        return str(value)
    except Exception:
        return ""


def _web_image(item: Any, category: str) -> dict[str, Any]:
    url = _text(getattr(item, "url", ""))
    score = getattr(item, "score", None) or None
    return {
        "image_url": url,
        "url": url,
        "page_url": "",
        "webpage_url": "",
        "page_title": "",
        "title": "",
        "match_category": category,
        "category": category,
        "web_entity_description": "",
        "entity_description": "",
        "score": score,
    }


def _page_images(items: Any, category: str) -> list[str]:
    out: list[str] = []
    for item in (items or []):
        url = _text(getattr(item, "url", ""))
        if url:
            out.append(url)
    return out


def _web_page(page: Any) -> dict[str, Any]:
    url = _text(getattr(page, "url", ""))
    title = _text(getattr(page, "page_title", ""))
    full_urls = _page_images(getattr(page, "full_matching_images", []), "full")
    partial_urls = _page_images(getattr(page, "partial_matching_images", []), "partial")
    similar_urls = _page_images(getattr(page, "similar_images", []), "visually_similar")
    return {
        "image_url": full_urls[0] if full_urls else (similar_urls[0] if similar_urls else ""),
        "url": url,
        "page_url": url,
        "webpage_url": url,
        "page_title": title,
        "title": title,
        "match_category": "page_with_matching_image",
        "category": "page_with_matching_image",
        "web_entity_description": "",
        "entity_description": "",
        "full_matching_image_urls": full_urls,
        "partial_matching_image_urls": partial_urls,
        "similar_image_urls": similar_urls,
        "score": getattr(page, "score", None) or None,
    }


def _normalize(web_detection: Any) -> dict[str, Any]:
    full = [_web_image(item, "full") for item in
            getattr(web_detection, "full_matching_images", []) or []]
    partial = [_web_image(item, "partial") for item in
               getattr(web_detection, "partial_matching_images", []) or []]
    similar = [_web_image(item, "visually_similar") for item in
               getattr(web_detection, "visually_similar_images", []) or []]
    pages = [_web_page(page) for page in
             getattr(web_detection, "pages_with_matching_images", []) or []]
    entities = []
    for entity in getattr(web_detection, "web_entities", []) or []:
        description = _text(getattr(entity, "description", ""))
        entities.append({
            "entity_id": _text(getattr(entity, "entity_id", "")),
            "description": description,
            "web_entity_description": description,
            "entity_description": description,
            "score": getattr(entity, "score", None),
        })
    labels = getattr(web_detection, "best_guess_labels", None)
    best_guess = _text(getattr(labels[0], "label", "")) if labels else ""
    return {
        "full_matching_images": full,
        "partial_matching_images": partial,
        "visually_similar_images": similar,
        "pages_with_matching_images": pages,
        "web_entities": entities,
        "related_web_entities": entities,
        "best_guess_label": best_guess,
        "counts": {
            "full_matching_images": len(full),
            "partial_matching_images": len(partial),
            "visually_similar_images": len(similar),
            "pages_with_matching_images": len(pages),
            "web_entities": len(entities),
        },
    }


def search(raw_bytes: Any, *, image: Any = None, timeout: int = 30) -> dict[str, Any]:
    """Run Web Detection on ``raw_bytes`` and return a normalized result dict."""
    data_bytes = _as_bytes(raw_bytes if raw_bytes is not None else image)
    client = _client()
    from google.cloud import vision

    vision_image = vision.Image(content=data_bytes)
    try:
        response = client.web_detection(image=vision_image, timeout=timeout)
    except Exception as exc:
        # Translate common Google API errors into messages an operator can act on.
        code = getattr(exc, "code", None)
        name = type(exc).__name__
        text = str(exc)
        if code == 403 or "PERMISSION_DENIED" in text or "Permission denied" in text:
            raise RuntimeError(
                "Google Cloud Vision refused the request (HTTP 403). Check that the "
                "Cloud Vision API is enabled for the project, that billing is active, "
                "and that the API key or service account is allowed to call it. "
                f"Original error: {text.splitlines()[0]}") from exc
        if code == 429 or "RESOURCE_EXHAUSTED" in text:
            raise RuntimeError("Google Cloud Vision rate limit reached (HTTP 429). "
                               "Wait and retry.") from exc
        if name in ("DeadlineExceeded", "RetryError") or "timed out" in text.lower():
            raise RuntimeError(f"Google Cloud Vision timed out after {timeout} s.") from exc
        raise
    if getattr(response, "error", None) and getattr(response.error, "message", ""):
        raise RuntimeError(response.error.message)
    web_detection = getattr(response, "web_detection", None)
    if web_detection is None:
        web_detection = getattr(response, "webDetection", None)
    return _normalize(web_detection)


# Aliases for callers that use different names.
run = search
run_all = search
detect_web = search
web_detection = search
analyze = search
reverse_image_search = search


def component(raw_bytes: Any = None, image: Any = None, workdir: Any = None,
              consent: bool = False, **kwargs: Any) -> dict[str, Any]:
    """Return a status component for the orchestrator.

    Privacy: image bytes are only sent to external providers when ``consent``
    is True.  Without consent the component reports ``unavailable`` with a
    clear reason and performs no network call.
    """
    t0 = time.perf_counter()
    if not consent:
        return make(COMPONENT_NAME, UNAVAILABLE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cloud",
                    reason=("User consent is required before sending the image to "
                            "external reverse-image-search providers."))
    st = status()
    if not st["available"] and not dependency_status()[0]:
        # The other providers (IQDB, SauceNAO, ...) do not need google-cloud-vision.
        st = {"available": False, "reason": st["reason"]}
    try:
        from .features import extract_features, image_variants, perceptual_hashes
        from .providers import run_multi_search
        from PIL import Image as _Image
        img = image
        if img is None and raw_bytes is not None:
            img = _Image.open(io.BytesIO(_as_bytes(raw_bytes))).convert("RGB")
        hashes = perceptual_hashes(img) if img is not None else {}
        features = extract_features(img) if img is not None else {}
        # variants are described, not re-searched automatically (privacy/cost)
        variant_names = list(image_variants(img).keys()) if img is not None else []
        # search terms from OCR + metadata
        terms = []
        ocr = features.get("ocr_text", "") if features else ""
        if ocr:
            terms.append(ocr[:80])
        multi = run_multi_search(_as_bytes(raw_bytes if raw_bytes is not None else image),
                                 consent=True, search_terms=terms)
        providers = list(multi.get("providers", []))
        if not any(p.get("provider") == "google_web_detection" for p in providers):
            providers.append({"provider": "google_web_detection", "state": "unavailable",
                              "count": 0, "reason": st.get("reason", "credentials required")})
        data = {
            "hashes": hashes,
            "features": features,
            "image_variants": variant_names,
            "providers": providers,
            "results": multi.get("results", []),
            "result_count": multi.get("count", 0),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "note": ("Multi-provider reverse image search (TraceLens-inspired). "
                     "Each provider reports its own status. Results are ranked "
                     "by the application's ranking score and de-duplicated by source URL. "
                     "Text matches have no visual similarity score. A match does not establish the original source."),
        }
        if multi.get("google_web_detection") is not None:
            data["google_web_detection"] = multi["google_web_detection"]
        succeeded = any(provider.get("state") == "ok" for provider in providers)
        return make(COMPONENT_NAME, OK if succeeded else UNAVAILABLE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    reason="" if succeeded else "No reverse-image-search provider completed the request.",
                    model=MODEL_LABEL, device="cloud", data=data)
    except Exception as exc:
        return make(COMPONENT_NAME, UNAVAILABLE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cloud",
                    reason=f"{type(exc).__name__}: {exc}")
