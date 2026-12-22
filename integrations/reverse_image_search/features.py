"""Image variants, hashes and feature extraction for reverse image search.

Adapted from TraceLens (MIT) feature_extraction service, reimplemented in
Python with Pillow/OpenCV/NumPy.  No TraceLens source code is copied.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

MODEL_LABEL = "TraceLens-style image variants, hashes and features"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def perceptual_hashes(image: Image.Image) -> dict[str, str]:
    """Compute pHash (DCT), dHash and aHash as hex strings."""
    g = image.convert("L")
    # aHash
    small = g.resize((8, 8), Image.BILINEAR)
    avg = float(np.mean(np.asarray(small)))
    ahash = "".join("1" if float(v) >= avg else "0"
                    for v in np.asarray(small).flatten())
    # dHash
    dh = g.resize((9, 8), Image.BILINEAR)
    arr = np.asarray(dh)
    dhash = "".join("1" if arr[r, c] > arr[r, c + 1] else "0"
                    for r in range(8) for c in range(8))
    # pHash: use existing project hashing if available
    try:
        from wallet.hashing import phash_hex, phash64
        phash = phash_hex(phash64(image))
    except Exception:
        # fallback: simple DCT-less average
        phash = ahash
    def _hex(b: str) -> str:
        # convert 64-bit binary string to 16 hex chars
        v = int(b, 2) if len(b) == 64 else 0
        return f"{v:016x}"
    return {"phash": phash, "dhash": _hex(dhash), "ahash": _hex(ahash)}


def image_variants(image: Image.Image) -> dict[str, Image.Image]:
    """Generate TraceLens-style variants: resized, cropped, grayscale, sharpened."""
    variants: dict[str, Image.Image] = {}
    base = image.convert("RGB")
    w, h = base.size
    variants["original"] = base
    # resized (50%)
    variants["resized"] = base.resize((max(1, w // 2), max(1, h // 2)), Image.BILINEAR)
    # center crop 80%
    cw, ch = int(w * 0.8), int(h * 0.8)
    left, top = (w - cw) // 2, (h - ch) // 2
    variants["cropped"] = base.crop((left, top, left + cw, top + ch))
    variants["grayscale"] = ImageOps.grayscale(base).convert("RGB")
    variants["sharpened"] = base.filter(ImageFilter.SHARPEN)
    return variants


def color_histogram(image: Image.Image, bins: int = 8) -> list[float]:
    arr = np.asarray(image.convert("RGB"))
    hist = []
    for c in range(3):
        h, _ = np.histogram(arr[:, :, c], bins=bins, range=(0, 256))
        hist.extend((h / max(1, h.sum())).tolist())
    return [round(float(x), 4) for x in hist]


def ocr_text(image: Image.Image) -> str:
    """OCR via EasyOCR if available; otherwise empty string."""
    try:
        from integrations.ocr.engine import status, run
    except Exception:
        return ""
    try:
        st = status()
        if not st.get("available"):
            return ""
        res = run(image)
        return (res.get("data", {}) or {}).get("text", "") or ""
    except Exception:
        return ""


def orb_descriptor_count(image: Image.Image) -> int:
    try:
        import cv2
    except Exception:
        return 0
    try:
        gray = np.asarray(image.convert("L"))
        orb = cv2.ORB_create()
        kp, _ = orb.detectAndCompute(gray, None)
        return len(kp) if kp else 0
    except Exception:
        return 0


def extract_features(image: Image.Image) -> dict[str, Any]:
    return {
        "dimensions": f"{image.width}x{image.height}",
        "color_histogram": color_histogram(image),
        "orb_descriptor_count": orb_descriptor_count(image),
        "ocr_text": ocr_text(image),
    }
