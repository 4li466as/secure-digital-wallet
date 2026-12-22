"""Face-region detection through InsightFace (SCRFD on ONNX Runtime).

Only the ``detection`` model of the InsightFace ``buffalo_l`` pack is loaded.
Recognition / identity embedding models are never loaded, and no identity
recognition or tracking is performed.  The feature is optional: when
InsightFace is not installed or the model pack is missing, ``status()``
reports ``available: False`` with the reason.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from analysis.analysis_status import OK, UNAVAILABLE, make
from integrations import common

_MODEL = "InsightFace buffalo_l - SCRFD detector only (no identity recognition)"
_LOCK = threading.Lock()
_APP = None
_LOAD_ERROR = ""
_LOADED_ROOT = ""


def _faceanalysis_class():
    try:
        from insightface.app import FaceAnalysis
        return FaceAnalysis
    except Exception as exc:
        global _LOAD_ERROR
        _LOAD_ERROR = f"insightface is not importable: {type(exc).__name__}: {exc}"
        return None


def _get_app():
    """Return the cached FaceAnalysis instance, or None with _LOAD_ERROR set."""
    global _APP, _LOAD_ERROR, _LOADED_ROOT
    root = str(common.insightface_root())
    with _LOCK:
        if _APP is not None and _LOADED_ROOT == root:
            return _APP
        FaceAnalysis = _faceanalysis_class()
        if FaceAnalysis is None:
            return None
        try:
            app = FaceAnalysis(name="buffalo_l", root=root,
                               providers=["CPUExecutionProvider"],
                               allowed_modules=["detection"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
        except Exception as exc:
            _LOAD_ERROR = (
                "InsightFace buffalo_l could not be loaded "
                f"(model pack expected under {root}): {type(exc).__name__}: {exc}")
            return None
        _APP, _LOADED_ROOT, _LOAD_ERROR = app, root, ""
        return _APP


def model_status() -> dict[str, Any]:
    root = common.insightface_root()
    if not _face_pack_present(root):
        return {"available": False, "model": _MODEL, "device": "cpu",
                "reason": ("InsightFace buffalo_l model pack is not present under "
                           f"{root} (set INSIGHTFACE_ROOT to a folder that holds "
                           "models/buffalo_l, or let InsightFace download it once)."),
                "root": str(root)}
    app = _get_app()
    if app is None:
        return {"available": False, "model": _MODEL, "device": "cpu",
                "reason": _LOAD_ERROR or "InsightFace could not be initialised",
                "root": str(root)}
    return {"available": True, "model": _MODEL, "device": "cpu",
            "reason": "", "root": str(root)}


def _face_pack_present(root) -> bool:
    from pathlib import Path
    base = Path(root) / "models" / "buffalo_l"
    return base.is_dir() and any(base.glob("det_*.onnx"))


def detect(image: Image.Image) -> dict[str, Any]:
    """Detect face regions.  Raises RuntimeError when the model is unavailable."""
    t0 = time.perf_counter()
    app = _get_app()
    if app is None:
        raise RuntimeError(_LOAD_ERROR or "InsightFace is unavailable")
    rgb = image.convert("RGB")
    bgr = np.asarray(rgb)[:, :, ::-1].copy()
    height, width = bgr.shape[:2]
    found = app.get(bgr)
    faces: list[dict[str, Any]] = []
    for face in found:
        x0, y0, x1, y1 = [int(round(float(v))) for v in face.bbox[:4]]
        x0 = max(0, min(width - 1, x0))
        y0 = max(0, min(height - 1, y0))
        x1 = max(0, min(width, x1))
        y1 = max(0, min(height, y1))
        if x1 <= x0 or y1 <= y0:
            continue
        faces.append({
            "bbox": [x0, y0, x1, y1],
            "det_score": round(float(face.det_score), 4),
            "area_fraction": round(((x1 - x0) * (y1 - y0)) / float(width * height), 4),
        })
    faces.sort(key=lambda f: f["area_fraction"], reverse=True)
    elapsed = (time.perf_counter() - t0) * 1000
    return {"faces": faces, "count": len(faces), "elapsed_ms": round(elapsed, 1),
            "width": width, "height": height}


def draw_faces(image: Image.Image, faces: list[dict[str, Any]]) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width = max(2, canvas.width // 200)
    for idx, face in enumerate(faces):
        x0, y0, x1, y1 = face["bbox"]
        draw.rectangle([x0, y0, x1, y1], outline=(255, 64, 64), width=width)
        label = f"face {idx + 1} ({face.get('det_score', 0):.2f})"
        text_y = max(0, y0 - 14)
        draw.rectangle([x0, text_y, x0 + 8 * len(label), text_y + 14], fill=(0, 0, 0))
        draw.text((x0 + 2, text_y + 1), label, fill=(255, 255, 255))
    return canvas


def component(image: Image.Image, canvas_path=None) -> dict[str, Any]:
    """Run face detection and return a status component for the orchestrator."""
    t0 = time.perf_counter()
    status = model_status()
    if not status["available"]:
        return make("face_detection", UNAVAILABLE, reason=status["reason"],
                    model=_MODEL, device="cpu")
    try:
        outcome = detect(image)
    except Exception as exc:
        return make("face_detection", UNAVAILABLE, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    reason=f"{type(exc).__name__}: {exc}", model=_MODEL, device="cpu")
    data: dict[str, Any] = {
        "count": outcome["count"],
        "faces": outcome["faces"],
        "width": outcome["width"],
        "height": outcome["height"],
        "identity_recognition": "not used (detection model only)",
    }
    if canvas_path is not None and outcome["count"]:
        draw_faces(image, outcome["faces"]).save(canvas_path)
        data["artifact"] = canvas_path.name
    elapsed = (time.perf_counter() - t0) * 1000
    return make("face_detection", OK, elapsed_ms=elapsed, model=_MODEL, device="cpu", data=data)
