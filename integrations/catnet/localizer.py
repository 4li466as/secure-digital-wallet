"""CAT-Net manipulation localization (mjkwon2021/CAT-Net).

The official CAT-Net inference script is tied to Python 3.6 / PyTorch 1.1 and
needs the ``jpegio`` C extension.  This adapter keeps the real CAT-Net network
(``integrations/catnet/_vendor/network_CAT.py``, unchanged copy from
mjkwon2021/CAT-Net; HRNet-derived parts MIT, CAT-Net modifications
Apache-2.0, see ``ATTRIBUTION.md``) and the official CAT-Net v2 checkpoint
(``CAT_full_v2.pth.tar``, CC-BY-4.0, not bundled),
and rebuilds only the surrounding inference code for a modern CPU runtime:

* RGB image -> padded to a multiple of 8, scaled to [-1, 1] as in
  ``AbstractDataset._create_tensor``.
* 21-channel DCT volume -> histogram of the quantized luminance DCT
  coefficients (0, +/-1 ... +/-19, >=20 / <=-20), identical to the official
  encoding.  ``jpegio`` has no Windows wheel, so the DCT coefficients are
  computed from the decoded pixels with the JPEG luminance table instead of
  being read from the JPEG bitstream.
* Output -> softmax(fake) probability map, heatmap PNG, overlay PNG and
  suspicious-region boxes.  It runs on CPU, independently of the project's
  CUDA kernel.
"""
from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from analysis.analysis_status import OK, UNAVAILABLE, make
from integrations import common

MODEL_LABEL = "CAT-Net v2 (CAT_full_v2.pth.tar, HRNet-W48 RGB + DCT streams)"
MAX_SIDE = 512          # CPU inference bound; the network is fully convolutional
PROB_THRESHOLD = 0.5

# Official CAT-Net "full" configuration (experiments/CAT_full.yaml -> MODEL.EXTRA)
_EXTRA = {
    "FINAL_CONV_KERNEL": 1,
    "STAGE1": {"NUM_MODULES": 1, "NUM_RANCHES": 1, "BLOCK": "BOTTLENECK",
               "NUM_BLOCKS": [4], "NUM_CHANNELS": [64], "FUSE_METHOD": "SUM"},
    "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC",
               "NUM_BLOCKS": [4, 4], "NUM_CHANNELS": [48, 96], "FUSE_METHOD": "SUM"},
    "STAGE3": {"NUM_MODULES": 4, "NUM_BRANCHES": 3, "BLOCK": "BASIC",
               "NUM_BLOCKS": [4, 4, 4], "NUM_CHANNELS": [48, 96, 192], "FUSE_METHOD": "SUM"},
    "STAGE4": {"NUM_MODULES": 3, "NUM_BRANCHES": 4, "BLOCK": "BASIC",
               "NUM_BLOCKS": [4, 4, 4, 4], "NUM_CHANNELS": [48, 96, 192, 384],
               "FUSE_METHOD": "SUM"},
    "DC_STAGE3": {"NUM_MODULES": 3, "NUM_BRANCHES": 2, "BLOCK": "BASIC",
                  "NUM_BLOCKS": [4, 4], "NUM_CHANNELS": [96, 192], "FUSE_METHOD": "SUM"},
    "DC_STAGE4": {"NUM_MODULES": 2, "NUM_BRANCHES": 3, "BLOCK": "BASIC",
                  "NUM_BLOCKS": [4, 4, 4], "NUM_CHANNELS": [96, 192, 384],
                  "FUSE_METHOD": "SUM"},
    "STAGE5": {"NUM_MODULES": 1, "NUM_BRANCHES": 4, "BLOCK": "BASIC",
               "NUM_BLOCKS": [4, 4, 4, 4], "NUM_CHANNELS": [24, 48, 96, 192],
               "FUSE_METHOD": "SUM"},
}

# Standard JPEG luminance quantization table (ITU-T T.81 Annex K), used only
# when an image carries no quantization table.
_STD_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

# JPEG zig-zag order: index -> (row, col)
_ZIGZAG = [
    (0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2),
    (2, 1), (3, 0), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4), (0, 5),
    (1, 4), (2, 3), (3, 2), (4, 1), (5, 0), (6, 0), (5, 1), (4, 2),
    (3, 3), (2, 4), (1, 5), (0, 6), (0, 7), (1, 6), (2, 5), (3, 4),
    (4, 3), (5, 2), (6, 1), (7, 0), (7, 1), (6, 2), (5, 3), (4, 4),
    (3, 5), (2, 6), (1, 7), (2, 7), (3, 6), (4, 5), (5, 4), (6, 3),
    (7, 2), (7, 3), (6, 4), (5, 5), (4, 6), (3, 7), (4, 7), (5, 6),
    (6, 5), (7, 4), (7, 5), (6, 6), (5, 7), (6, 7), (7, 6), (7, 7),
]

_DCT8 = np.zeros((8, 8), dtype=np.float32)
for _k in range(8):
    for _n in range(8):
        _alpha = np.sqrt(1.0 / 8.0) if _k == 0 else np.sqrt(2.0 / 8.0)
        _DCT8[_k, _n] = _alpha * np.cos(np.pi * (2 * _n + 1) * _k / 16.0)

class _AttrDict(dict):
    """dict that also allows attribute access (yacs-style config access)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _attrdict(value):
    if isinstance(value, dict):
        return _AttrDict({k: _attrdict(v) for k, v in value.items()})
    return value


_LOCK = threading.Lock()
_MODEL = None
_MODEL_PATH = ""
_MODEL_ERROR = ""


def _cv2():
    """Import OpenCV on demand so a missing cv2 never crashes the app."""
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError(
            f"OpenCV (cv2) is not installed: {type(exc).__name__}: {exc}") from exc
    return cv2


def _dependency_status() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
    except Exception as exc:
        return False, f"torch not importable: {type(exc).__name__}: {exc}"
    try:
        import cv2  # noqa: F401
    except Exception as exc:
        return False, f"OpenCV (cv2) is not installed: {type(exc).__name__}: {exc}"
    try:
        import torch.nn.functional as F
        if not hasattr(F, "upsample"):
            # The CAT-Net code calls F.upsample; PyTorch 2.x renamed it.
            F.upsample = lambda input, size=None, mode="bilinear", **kw: F.interpolate(
                input, size=size, mode=mode, align_corners=False if mode == "bilinear" else None)
    except Exception:
        pass
    return True, ""


def _load_model(path: Path):
    global _MODEL, _MODEL_PATH, _MODEL_ERROR
    key = str(Path(path).resolve())
    with _LOCK:
        if _MODEL is not None and _MODEL_PATH == key:
            return _MODEL, ""
        if _MODEL_ERROR and _MODEL_PATH == key:
            return None, _MODEL_ERROR
        ok, reason = _dependency_status()
        if not ok:
            _MODEL_PATH, _MODEL_ERROR = key, reason
            return None, reason
        try:
            import torch
            from integrations.catnet._vendor import network_CAT
            config = SimpleNamespace(MODEL=SimpleNamespace(EXTRA=_attrdict(_EXTRA)),
                                     DATASET=SimpleNamespace(NUM_CLASSES=2))
            model = network_CAT.CAT_Net(config)
            checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
            state = checkpoint
            if isinstance(checkpoint, dict):
                for name in ("state_dict", "model", "model_state_dict"):
                    if name in checkpoint and isinstance(checkpoint[name], dict):
                        state = checkpoint[name]
                        break
            state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
            result = model.load_state_dict(state, strict=False)
            missing = [k for k in result.missing_keys if "num_batches_tracked" not in k]
            unexpected = list(result.unexpected_keys)
            if missing or unexpected:
                raise RuntimeError(
                    f"checkpoint does not match CAT-Net architecture "
                    f"({len(missing)} missing, {len(unexpected)} unexpected weights)")
            model.eval()
            _MODEL, _MODEL_PATH, _MODEL_ERROR = model, key, ""
            return model, ""
        except Exception as exc:
            _MODEL, _MODEL_PATH = None, key
            _MODEL_ERROR = f"CAT-Net checkpoint could not be loaded ({type(exc).__name__}: {exc})"
            return None, _MODEL_ERROR


def status(weights_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(weights_path) if weights_path else common.catnet_weights_path()
    ok, reason = _dependency_status()
    if not ok:
        return {"available": False, "model": MODEL_LABEL, "device": "cpu",
                "reason": reason, "weights": str(path)}
    if not path.is_file():
        return {"available": False, "model": MODEL_LABEL, "device": "cpu",
                "reason": ("CAT-Net v2 checkpoint not found at "
                           f"{path}. Place CAT_full_v2.pth.tar from the CAT-Net "
                           "repository there (or set CATNET_WEIGHTS_PATH)."),
                "weights": str(path)}
    model, error = _load_model(path)
    if model is None:
        return {"available": False, "model": MODEL_LABEL, "device": "cpu",
                "reason": error, "weights": str(path)}
    return {"available": True, "model": MODEL_LABEL, "device": "cpu",
            "reason": "", "weights": str(path)}


# ------------------------------------------------------------- preprocessing
def _luma_qtable(jpeg_image: Image.Image) -> np.ndarray:
    tables = getattr(jpeg_image, "quantization", None) or {}
    values = tables.get(0) or (next(iter(tables.values())) if tables else None)
    if not values or len(values) < 64:
        return _STD_LUMA.copy()
    matrix = np.zeros((8, 8), dtype=np.float32)
    for idx, (r, c) in enumerate(_ZIGZAG):
        matrix[r, c] = float(values[idx])
    matrix[matrix <= 0] = 1.0
    return matrix


def _to_jpeg_bytes(image: Image.Image, raw_bytes: bytes, resized: bool) -> bytes:
    if not resized and raw_bytes[:2] == b"\xff\xd8":
        return raw_bytes
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=100, subsampling=0)
    return buffer.getvalue()


def preprocess(image: Image.Image, raw_bytes: bytes) -> dict[str, Any]:
    """Build the CAT-Net input tensor (24 x H x W) and the luminance qtable."""
    import torch

    original_size = image.size
    rgb_image = image.convert("RGB")
    resized = max(rgb_image.size) > MAX_SIDE
    if resized:
        scale = MAX_SIDE / float(max(rgb_image.size))
        new_size = (max(8, int(round(rgb_image.width * scale)) // 8 * 8 or 8),
                    max(8, int(round(rgb_image.height * scale)) // 8 * 8 or 8))
        rgb_image = rgb_image.resize(new_size, Image.LANCZOS)

    jpeg_bytes = _to_jpeg_bytes(rgb_image, raw_bytes, resized)
    jpeg_image = Image.open(io.BytesIO(jpeg_bytes))
    jpeg_image.load()
    qtable = _luma_qtable(jpeg_image)
    rgb = np.asarray(jpeg_image.convert("RGB"), dtype=np.float32)
    luma = np.asarray(jpeg_image.convert("YCbCr"), dtype=np.float32)[:, :, 0]
    h, w = luma.shape
    H = -(-h // 8) * 8
    W = -(-w // 8) * 8

    # RGB padded with 127 (same value the official code pads with).
    rgb_pad = np.full((H, W, 3), 127.0, dtype=np.float32)
    rgb_pad[:h, :w, :] = rgb
    rgb_tensor = torch.from_numpy(((rgb_pad.transpose(2, 0, 1) - 127.5) / 127.5).astype(np.float32))

    # Quantized luminance DCT coefficients, one 8x8 block per pixel grid cell.
    luma_pad = np.full((H, W), 128.0, dtype=np.float32)
    luma_pad[:h, :w] = luma
    shifted = luma_pad - 128.0
    blocks = shifted.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)   # (bh, bw, 8, 8)
    coeffs = np.einsum("ij,abjk,lk->abil", _DCT8, blocks, _DCT8, optimize=True)
    quantized = np.round(coeffs / qtable[None, None, :, :])
    dct_map = np.zeros((H // 8, W // 8, 8, 8), dtype=np.float32)
    dct_map[:, :, :, :] = quantized
    coef_view = dct_map.transpose(0, 2, 1, 3).reshape(H, W)
    # Padding cells are zero coefficients, exactly like the official zero padding.
    mask = np.zeros((H, W), dtype=bool)
    mask[:h, :w] = True
    coef_view = np.where(mask, coef_view, 0.0)

    T = 20
    volume = np.zeros((T + 1, H, W), dtype=np.float32)
    volume[0] = (coef_view == 0).astype(np.float32)
    for i in range(1, T):
        volume[i] = ((coef_view == i) | (coef_view == -i)).astype(np.float32)
    volume[T] = ((coef_view >= T) | (coef_view <= -T)).astype(np.float32)

    tensor = torch.cat([rgb_tensor, torch.from_numpy(volume)], dim=0).unsqueeze(0)
    qtable_tensor = torch.from_numpy(qtable.astype(np.float32)).unsqueeze(0)
    return {
        "tensor": tensor,
        "qtable": qtable_tensor,
        "size": (h, w),
        "original_size": original_size,
        "resized": resized,
    }


# --------------------------------------------------------------- inference
def _heatmap_bytes(prob: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    return cv2.cvtColor(cv2.applyColorMap((np.clip(prob, 0, 1) * 255).astype(np.uint8),
                                          cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def _regions(prob: np.ndarray, width: int, height: int) -> list[dict[str, Any]]:
    mask = (prob >= PROB_THRESHOLD).astype(np.uint8)
    if not mask.any():
        return []
    cv2 = _cv2()
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(64, int(0.0005 * width * height))
    found = []
    for label in range(1, count):
        x, y, w, h, area = [int(v) for v in stats[label]]
        if area < min_area:
            continue
        region_mask = mask[y:y + h, x:x + w].astype(bool)
        mean_prob = float(prob[y:y + h, x:x + w][region_mask].mean())
        found.append({
            "bbox": [x, y, x + w, y + h],
            "area_px": area,
            "area_fraction": round(area / float(width * height), 4),
            "mean_probability": round(mean_prob, 4),
        })
    found.sort(key=lambda r: r["area_px"], reverse=True)
    return found[:5]


def localize(
    raw_bytes: bytes,
    image: Image.Image,
    workdir: Path,
    *,
    weights_path: Path | str | None = None,
    threshold: float = PROB_THRESHOLD,
) -> dict[str, Any]:
    """Run CAT-Net on one image, save heatmap + overlay, return a component."""
    t0 = time.perf_counter()
    st = status(weights_path)
    if not st["available"]:
        return make("manipulation_localization", UNAVAILABLE, model=MODEL_LABEL,
                    device="cpu", reason=st["reason"])
    model, error = _load_model(Path(weights_path) if weights_path else common.catnet_weights_path())
    if model is None:
        return make("manipulation_localization", UNAVAILABLE, model=MODEL_LABEL,
                    device="cpu", reason=error)
    try:
        import torch
        t_pre = time.perf_counter()
        prepared = preprocess(image, raw_bytes)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000
        t_inf = time.perf_counter()
        with torch.no_grad():
            logits = model(prepared["tensor"], prepared["qtable"])
            if logits.dim() != 4 or logits.shape[1] < 2:
                raise RuntimeError(f"unexpected CAT-Net output shape {tuple(logits.shape)}")
            prob = torch.softmax(logits, dim=1)[0, 1].float().cpu().numpy()
        inference_ms = (time.perf_counter() - t_inf) * 1000
        h, w = prepared["size"]
        prob = prob[:h, :w]
        orig_w, orig_h = prepared["original_size"]
        cv2 = _cv2()
        prob_full = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        heat = _heatmap_bytes(prob_full)
        base = np.asarray(image.convert("RGB"), dtype=np.float32)
        overlay = np.clip(0.45 * base + 0.55 * heat.astype(np.float32), 0, 255).astype(np.uint8)
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        heatmap_path = workdir / "catnet_heatmap.png"
        overlay_path = workdir / "catnet_overlay.png"
        Image.fromarray(heat).save(heatmap_path)
        Image.fromarray(overlay).save(overlay_path)
        regions = _regions(prob_full, orig_w, orig_h)
        data = {
            "max_probability": round(float(prob_full.max()), 4),
            "mean_probability": round(float(prob_full.mean()), 4),
            "suspicious_area_fraction": round(float((prob_full >= threshold).mean()), 4),
            "threshold": threshold,
            "regions": regions,
            "artifacts": {"heatmap": heatmap_path.name, "overlay": overlay_path.name},
            "original_size": [orig_w, orig_h],
            "inference_resized": prepared["resized"],
            "preprocess_ms": round(preprocess_ms, 1),
            "inference_ms": round(inference_ms, 1),
            "note": ("CAT-Net predicts a pixel-level manipulation probability from RGB and "
                     "JPEG compression artefacts. Highlighted regions are model predictions "
                     "for an analyst to review, not verified evidence."),
            "preprocess_note": ("Luminance DCT coefficients are computed from the decoded "
                                "pixels with the JPEG quantization table because the official "
                                "jpegio reader has no Windows wheel."),
        }
        return make("manipulation_localization", OK,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cpu", data=data)
    except Exception as exc:
        return make("manipulation_localization", UNAVAILABLE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cpu",
                    reason=f"{type(exc).__name__}: {exc}")
