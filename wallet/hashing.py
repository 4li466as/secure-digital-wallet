"""Cryptographic + perceptual fingerprints.

SHA-256  -> exact byte-level identity.
pHash-64 -> DCT based perceptual hash, compared with Hamming distance so that
            recompressed / resized / slightly recoloured copies still match.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

ImageInput = Union[str, Path, bytes, Image.Image]

_PHASH_SIDE = 32          # DCT working resolution
_PHASH_BLOCK = 8          # low-frequency block -> 8x8 = 64 bits


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    return np.cos(np.pi * (2 * x + 1) * k / (2.0 * n))


_DCT = _dct_matrix(_PHASH_SIDE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, Path], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_image(src: ImageInput) -> Image.Image:
    """Decode any supported input into an RGB PIL image."""
    if isinstance(src, Image.Image):
        return src.convert("RGB")
    if isinstance(src, bytes):
        return Image.open(io.BytesIO(src)).convert("RGB")
    if isinstance(src, (str, Path)):
        return Image.open(src).convert("RGB")
    if isinstance(src, np.ndarray):
        return Image.fromarray(src).convert("RGB")
    raise TypeError(f"unsupported image input: {type(src)!r}")


def phash64(src: ImageInput) -> int:
    """Return a 64-bit perceptual hash as a Python int."""
    img = load_image(src).convert("L").resize((_PHASH_SIDE, _PHASH_SIDE), Image.LANCZOS)
    pixels = np.asarray(img, dtype=np.float64)
    coeffs = _DCT @ pixels @ _DCT.T
    low = coeffs[:_PHASH_BLOCK, :_PHASH_BLOCK].ravel()   # 64 coefficients
    median = np.median(low[1:])                          # ignore DC term
    bits = low > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def phash_hex(value: int) -> str:
    return f"{value & 0xFFFFFFFFFFFFFFFF:016x}"


def hamming(a: int, b: int) -> int:
    return bin((a ^ b) & 0xFFFFFFFFFFFFFFFF).count("1")


def similarity_percent(a: int, b: int) -> float:
    """similarity = 100 * (1 - hamming/64)"""
    return 100.0 * (1.0 - hamming(a, b) / 64.0)
