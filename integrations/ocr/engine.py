"""OCR integration using EasyOCR.

EasyOCR is a genuine open-source OCR engine (JaidedAI, Apache-2.0) that runs
on CPU and supports GPU when available.  It returns recognized text together
with bounding-box coordinates and confidence.  Rotated text is handled by
EasyOCR's orientation support where the model detects it.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from analysis.analysis_status import OK, UNAVAILABLE, make
from integrations import common

MODEL_LABEL = "EasyOCR (English)"
_LOCK = threading.Lock()
_READER = None
_READER_ERROR = ""


def dependency_status() -> tuple[bool, str]:
    try:
        import easyocr  # noqa: F401
        import numpy  # noqa: F401
    except Exception as exc:
        return False, f"easyocr not importable: {type(exc).__name__}: {exc}"
    return True, ""


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _reader():
    global _READER, _READER_ERROR
    with _LOCK:
        if _READER is not None:
            return _READER, ""
        if _READER_ERROR:
            return None, _READER_ERROR
        ok, reason = dependency_status()
        if not ok:
            _READER_ERROR = reason
            return None, reason
        try:
            import easyocr
            gpu = _device() == "cuda"
            _READER = easyocr.Reader(["en"], gpu=gpu, verbose=False)
            return _READER, ""
        except Exception as exc:
            _READER_ERROR = f"EasyOCR could not be initialized ({type(exc).__name__}: {exc})"
            return None, _READER_ERROR


def status() -> dict[str, Any]:
    ok, reason = dependency_status()
    if not ok:
        return {"available": False, "model": MODEL_LABEL, "device": "", "reason": reason}
    reader, error = _reader()
    if reader is None:
        return {"available": False, "model": MODEL_LABEL, "device": "", "reason": error}
    return {"available": True, "model": MODEL_LABEL, "device": _device(), "reason": ""}


def run(image: Image.Image) -> dict[str, Any]:
    """Return recognized text regions with coordinates."""
    t0 = time.perf_counter()
    st = status()
    if not st["available"]:
        return make("ocr", UNAVAILABLE, model=MODEL_LABEL, reason=st["reason"])
    reader, error = _reader()
    if reader is None:
        return make("ocr", UNAVAILABLE, model=MODEL_LABEL, reason=error)
    try:
        import numpy as np
        arr = np.asarray(image.convert("RGB"))
        results = reader.readtext(arr, detail=1, paragraph=False)
    except Exception as exc:
        return make("ocr", UNAVAILABLE, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device=st["device"],
                    reason=f"{type(exc).__name__}: {exc}")
    regions = []
    full_text_parts = []
    for bbox, text, conf in results:
        # bbox is list of 4 [x,y] points
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        regions.append({
            "text": text,
            "confidence": round(float(conf), 4),
            "bbox": [[int(p[0]), int(p[1])] for p in bbox],
            "x": int(min(xs)), "y": int(min(ys)),
            "width": int(max(xs) - min(xs)),
            "height": int(max(ys) - min(ys)),
        })
        full_text_parts.append(text)
    full_text = "\n".join(full_text_parts)
    return make("ocr", OK, elapsed_ms=(time.perf_counter() - t0) * 1000,
                model=MODEL_LABEL, device=st["device"],
                data={
                    "text": full_text,
                    "regions": regions,
                    "region_count": len(regions),
                    "note": ("EasyOCR returns bounding boxes and confidence per region. "
                             "No text found is reported as an empty result, not an error."),
                })


def component(image: Image.Image) -> dict[str, Any]:
    return run(image)
