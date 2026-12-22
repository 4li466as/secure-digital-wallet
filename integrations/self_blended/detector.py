"""Self-Blended Images deepfake classifier (mapooon/SelfBlendedImages).

Architecture: the ``Detector`` of the SBI repository is an EfficientNet-B4
backbone (``efficientnet_pytorch``, ``num_classes=2``) followed by a softmax
over [real, fake].  This adapter rebuilds that exact architecture and loads a
checkpoint supplied by the operator (the official FFraw / FFc23 weights).  The
SBI code and weights are licensed for academic non-commercial research only,
so they are not bundled in this project; the adapter reports ``unavailable``
when the checkpoint is missing or does not match the architecture.  It never
scores an image with an untrained model.

Pre-processing follows ``src/inference/inference_image.py`` and
``src/inference/preprocess.py`` (``extract_face`` + ``crop_face``, phase
``test``) of the SBI repository:

* every detected face box is expanded by w/8 and h/8 on each side with the
  same integer bounds and +1 clamp as ``crop_face``;
* the crop is resized to 380x380 (PIL bilinear; upstream calls
  ``cv2.resize`` with its default bilinear interpolation);
* RGB pixels are scaled to [0, 1] by ``/ 255``; there is no per-channel
  mean/std normalisation in the official inference either;
* all detected faces are scored and the image-level fakeness is the maximum
  face probability (same rule as ``inference_image.py``).  The face-size
  filter (area >= half of the largest face) exists only in the video helper
  ``extract_frames``, not in single-image inference, so it is not applied
  here.

Intentional adapter differences: InsightFace provides the face boxes instead
of RetinaFace, and the architecture is built with ``EfficientNet.from_name``
(the checkpoint is loaded strictly and replaces all weights; no ImageNet
download is needed).  These do not change the tensor size, values or score
aggregation.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from analysis.analysis_status import NO_FACES, OK, UNAVAILABLE, make
from integrations import common

MODEL_LABEL = "Self-Blended Images - EfficientNet-B4 (FFraw checkpoint)"
IMAGE_SIZE = 380

_LOCK = threading.Lock()
_MODEL = None
_MODEL_PATH = ""
_MODEL_ERROR = ""


def dependency_status() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        from efficientnet_pytorch import EfficientNet  # noqa: F401
    except Exception as exc:
        return False, f"torch / efficientnet_pytorch not importable: {type(exc).__name__}: {exc}"
    return True, ""


def _build_detector(torch, EfficientNet):
    class Detector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = EfficientNet.from_name("efficientnet-b4", num_classes=2)

        def forward(self, x):
            return self.net(x)

    return Detector()


def status(weights_path: Path | str | None = None, *, force_cpu: bool = False) -> dict[str, Any]:
    """Report whether the real SBI model can be used."""
    path = Path(weights_path) if weights_path else common.sbi_weights_path()
    ok, reason = dependency_status()
    if not ok:
        return {"available": False, "model": MODEL_LABEL, "device": "", "reason": reason,
                "weights": str(path)}
    if not path.is_file():
        return {"available": False, "model": MODEL_LABEL, "device": "",
                "reason": ("Self-Blended Images checkpoint not found at "
                           f"{path}. Download the official FFraw.tar / FFc23.tar "
                           "from the SelfBlendedImages repository and place it "
                           "there (or set SBI_WEIGHTS_PATH)."),
                "weights": str(path)}
    model, device, error = _load_model(path, force_cpu=force_cpu)
    if model is None:
        return {"available": False, "model": MODEL_LABEL, "device": "", "reason": error,
                "weights": str(path)}
    return {"available": True, "model": MODEL_LABEL, "device": device, "reason": "",
            "weights": str(path)}


def _load_model(path: Path, *, force_cpu: bool = False):
    """Load and cache the SBI Detector.  Returns (model, device, error)."""
    global _MODEL, _MODEL_PATH, _MODEL_ERROR
    key = (str(Path(path).resolve()), force_cpu)
    with _LOCK:
        if _MODEL is not None and _MODEL_PATH == key:
            return _MODEL, _device_of(_MODEL), ""
        if _MODEL_ERROR and _MODEL_PATH == key:
            return None, "", _MODEL_ERROR
        ok, reason = dependency_status()
        if not ok:
            _MODEL_PATH, _MODEL_ERROR = key, reason
            return None, "", reason
        try:
            import torch
            from efficientnet_pytorch import EfficientNet
            detector = _build_detector(torch, EfficientNet)
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
            detector.load_state_dict(state, strict=True)
            detector.eval()
            device = "cuda" if not force_cpu and torch.cuda.is_available() else "cpu"
            detector.to(device)
            _MODEL, _MODEL_PATH, _MODEL_ERROR = detector, key, ""
            return detector, device, ""
        except Exception as exc:
            _MODEL, _MODEL_PATH = None, key
            _MODEL_ERROR = (
                "Self-Blended Images checkpoint could not be loaded "
                f"({type(exc).__name__}: {exc})")
            return None, "", _MODEL_ERROR


def _device_of(model) -> str:
    try:
        import torch
        for p in model.parameters():
            return "cuda" if p.is_cuda else "cpu"
    except Exception:
        pass
    return "cpu"


def crop_face(image: Image.Image, bbox: Sequence[int], size: int = IMAGE_SIZE) -> Image.Image:
    """Crop a face box the same way the SBI preprocessing crops it."""
    width, height = image.size
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    w, h = x1 - x0, y1 - y0
    # bbox margin is w/4, then *0.5 for the test phase -> w/8 and h/8.
    x0n = max(0, int(x0 - w / 8.0))
    y0n = max(0, int(y0 - h / 8.0))
    x1n = min(width, int(x1 + w / 8.0) + 1)
    y1n = min(height, int(y1 + h / 8.0) + 1)
    if x1n <= x0n or y1n <= y0n:
        x0n, y0n, x1n, y1n = max(0, int(x0)), max(0, int(y0)), min(width, int(x1)), min(height, int(y1))
    return image.crop((x0n, y0n, x1n, y1n)).resize((size, size), Image.BILINEAR)


def _batch_tensor(torch, crops: list[Image.Image]):
    arrays = []
    for crop in crops:
        arr = np.asarray(crop.convert("RGB"), dtype=np.float32) / 255.0
        arrays.append(arr.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(arrays, axis=0))


def _score_crops(crops: list[Image.Image], path: Path | None = None, *, force_cpu: bool = False):
    model, device, error = _load_model(path or common.sbi_weights_path(), force_cpu=force_cpu)
    if model is None:
        raise RuntimeError(error)
    import torch
    with torch.no_grad():
        batch = _batch_tensor(torch, crops).to(device)
        probs = torch.softmax(model(batch), dim=1)[:, 1].float().cpu().numpy()
    return [float(p) for p in probs], device


def classify_faces(
    image: Image.Image,
    faces: Sequence[dict[str, Any]],
    *,
    threshold: float = 0.5,
    weights_path: Path | None = None,
) -> dict[str, Any]:
    """Classify the detected face regions of one image.  Returns a component."""
    t0 = time.perf_counter()
    st = status(weights_path)
    if not st["available"]:
        return make("deepfake", UNAVAILABLE, model=MODEL_LABEL, device="",
                    reason=st["reason"])
    if not faces:
        return make("deepfake", NO_FACES, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device=st["device"],
                    reason=("Self-Blended Images is a face classifier and no face region "
                            "was detected in this image (or face detection is disabled)."),
                    data={"faces": [], "label": "not assessed", "fakeness": None,
                          "threshold": threshold})
    crops = [crop_face(image, f["bbox"]) for f in faces]
    try:
        probs, device = _score_crops(crops, weights_path)
    except Exception as exc:
        return make("deepfake", UNAVAILABLE, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device=st["device"],
                    reason=f"{type(exc).__name__}: {exc}")
    return _component_from_probs(faces, probs, threshold, device,
                                 (time.perf_counter() - t0) * 1000)


def classify_batch(
    items: Sequence[dict[str, Any]],
    *,
    threshold: float = 0.5,
    weights_path: Path | None = None,
    force_cpu: bool = False,
) -> list[dict[str, Any]]:
    """Classify face crops for several images in one forward pass.

    Each item is ``{"id": str, "image": PIL.Image, "faces": [...]}``.  Images
    without faces (or with an unavailable model) get their own component.
    """
    t0 = time.perf_counter()
    st = status(weights_path, force_cpu=force_cpu)
    results: dict[str, dict[str, Any]] = {}
    if not st["available"]:
        for item in items:
            results[item["id"]] = make("deepfake", UNAVAILABLE, model=MODEL_LABEL,
                                       reason=st["reason"])
        return [results[item["id"]] for item in items]
    crops: list[Image.Image] = []
    owners: list[tuple[str, int]] = []
    for item in items:
        if not item.get("faces"):
            results[item["id"]] = make("deepfake", NO_FACES, model=MODEL_LABEL,
                                       device=st["device"],
                                       reason=("Self-Blended Images is a face classifier "
                                               "and no face region was detected."),
                                       data={"faces": [], "label": "not assessed",
                                             "fakeness": None, "threshold": threshold})
            continue
        for idx, face in enumerate(item["faces"]):
            crops.append(crop_face(item["image"], face["bbox"]))
            owners.append((item["id"], idx))
    if crops:
        try:
            probs, device = _score_crops(crops, weights_path, force_cpu=force_cpu)
        except Exception as exc:
            err = make("deepfake", UNAVAILABLE, model=MODEL_LABEL, reason=str(exc))
            for item in items:
                results.setdefault(item["id"], err)
        else:
            grouped: dict[str, dict[int, float]] = {}
            for (item_id, idx), prob in zip(owners, probs):
                grouped.setdefault(item_id, {})[idx] = prob
            elapsed = (time.perf_counter() - t0) * 1000
            for item in items:
                if item["id"] in results:
                    continue
                face_probs = grouped.get(item["id"], {})
                results[item["id"]] = _component_from_probs(
                    item["faces"], [face_probs.get(i, 0.0) for i in range(len(item["faces"]))],
                    threshold, device, elapsed)
    return [results[item["id"]] for item in items]


def _component_from_probs(faces, probs, threshold, device, elapsed_ms) -> dict[str, Any]:
    per_face = []
    for face, prob in zip(faces, probs):
        per_face.append({
            "bbox": list(face.get("bbox", [])),
            "fakeness": round(float(prob), 4),
            "label": "fake" if prob >= threshold else "real",
        })
    top = max(probs) if probs else 0.0
    label = "fake" if top >= threshold else "real"
    confidence = top if label == "fake" else 1.0 - top
    return make(
        "deepfake", OK, elapsed_ms=elapsed_ms, model=MODEL_LABEL, device=device,
        data={
            "label": label,
            "fakeness": round(top, 4),
            "confidence": round(float(confidence), 4),
            "threshold": threshold,
            "faces": per_face,
            "meaning": ("fakeness is the model probability (0-1) that the most suspicious "
                        "detected face is manipulated; it is model output, not proof."),
            "preprocessing": ("SBI test-time crop: bbox expanded by w/8 and h/8, resized "
                              "to 380x380 (bilinear), RGB scaled to [0, 1] by /255; all "
                              "detected faces scored, image score is the maximum."),
            "caveat": ("The SBI checkpoint used here was trained on face-swap deepfakes "
                       "(FaceForensics++). Scores on faces outside that domain are not "
                       "validated."),
        },
    )
