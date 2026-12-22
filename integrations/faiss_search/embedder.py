"""Image embeddings for FAISS search.

Uses a torchvision ResNet-18 pretrained on ImageNet-1K (torchvision's
official weights) as a feature extractor: the 512-d global-average-pooled
features are L2-normalised, so the FAISS inner-product score equals cosine
similarity.  If torch / torchvision / the weights are not available the
embedder reports unavailable instead of returning random features.
"""
from __future__ import annotations

import threading
from typing import Any, Sequence

import numpy as np
from PIL import Image

from integrations import common

MODEL_LABEL = "torchvision ResNet-18 (ImageNet-1K), 512-d pooled features, L2-normalised"
DIMENSION = 512
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

_LOCK = threading.Lock()
_MODEL = None
_MODEL_ERROR = ""
_MODEL_DEVICE = ""


def _load():
    global _MODEL, _MODEL_ERROR, _MODEL_DEVICE
    with _LOCK:
        if _MODEL is not None:
            return _MODEL, _MODEL_DEVICE, ""
        if _MODEL_ERROR:
            return None, "", _MODEL_ERROR
        try:
            import torch
            import torchvision
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            net = torchvision.models.resnet18(weights=weights)
            net.fc = torch.nn.Identity()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            net = net.to(device).eval()
            _MODEL, _MODEL_DEVICE = net, device
            return _MODEL, _MODEL_DEVICE, ""
        except Exception as exc:
            _MODEL_ERROR = (
                "torchvision ResNet-18 weights could not be loaded "
                f"({type(exc).__name__}: {exc}). The weights are downloaded once "
                "from download.pytorch.org into the torch cache.")
            return None, "", _MODEL_ERROR


def status() -> dict[str, Any]:
    model, device, error = _load()
    return {"available": model is not None, "model": MODEL_LABEL,
            "dimension": DIMENSION, "device": device or "cpu", "reason": error}


def embed_images(images: Sequence[Image.Image]) -> np.ndarray:
    """Return (N, 512) float32 L2-normalised embeddings."""
    model, device, error = _load()
    if model is None:
        raise RuntimeError(error)
    if not images:
        return np.zeros((0, DIMENSION), dtype=np.float32)
    import torch
    mean = np.array(_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(_STD, dtype=np.float32).reshape(3, 1, 1)
    batch = []
    for image in images:
        rgb = image.convert("RGB")
        # standard evaluation transform: resize short side to 256, center crop 224
        scale = 256.0 / min(rgb.size)
        resized = rgb.resize((max(256, int(round(rgb.width * scale))),
                              max(256, int(round(rgb.height * scale)))), Image.BILINEAR)
        left = (resized.width - 224) // 2
        top = (resized.height - 224) // 2
        crop = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
        batch.append((arr - mean) / std)
    tensor = torch.from_numpy(np.stack(batch, axis=0)).to(device)
    with torch.no_grad():
        features = model(tensor).float().cpu().numpy()
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (features / norms).astype(np.float32)


def embed_image(image: Image.Image) -> np.ndarray:
    return embed_images([image])[0]
