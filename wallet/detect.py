"""GPU deepfake detection: CUDA preprocessing kernel + classifier inference.

Two preprocessing implementations exist:

* ``cuda``  - a Numba CUDA kernel that batches bilinear resize (256->224) and
              ImageNet normalisation on the device. Grid/block configuration,
              host<->device transfers and synchronised timings are recorded.
* ``cpu``   - the identical maths in NumPy, used to measure the CPU baseline
              and to keep the app usable on machines without an NVIDIA GPU.

Inference backends
------------------
* ``torch-cuda`` / ``torch-cpu``: a pretrained checkpoint supplied through the
  DEEPFAKE_MODEL_PATH environment variable (provenance must be documented by
  the operator, see README). Binary deepfake head -> sigmoid -> 0-100 %.
* ``baseline-spectral-v1``: a deterministic, *untrained* spectral baseline that
  ships with the demo. It is explicitly labelled as a placeholder so no result
  is ever presented as a validated model output.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .config import CUDA_PREPROCESS_SIZE, DEEPFAKE_ARCH, DEEPFAKE_MODEL_PATH
from .hashing import load_image

STAGE_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_PROVENANCE = {
    "baseline-spectral-v1": {
        "name": "baseline-spectral-v1",
        "kind": "untrained heuristic baseline (placeholder)",
        "provenance": "Bundled with this project. No training data, no published weights.",
        "input": "RGB 224x224, ImageNet mean/std normalised",
        "output": "0-100 score from a fixed logistic function of high-frequency residual energy",
        "caveat": ("This is NOT a pretrained deepfake classifier. It exists so the pipeline and "
                   "GPU path can be demonstrated end-to-end without downloading weights."),
    },
    "resnet18-deepfake": {
        "name": "resnet18 binary deepfake head",
        "kind": "pretrained classifier (operator supplied)",
        "provenance": f"Checkpoint loaded from DEEPFAKE_MODEL_PATH ({DEEPFAKE_MODEL_PATH or 'unset'}); "
                      f"architecture={DEEPFAKE_ARCH}",
        "input": "RGB 224x224, ImageNet mean/std normalised",
        "output": "sigmoid(logit) * 100",
        "caveat": "Accuracy depends entirely on the supplied checkpoint and its training corpus.",
    },
}


# --------------------------------------------------------------------- device
def cuda_available() -> bool:
    # Numba's simulator makes cuda.is_available() return True on a CPU-only host.
    # Never let that be reported as GPU execution.
    if os.environ.get("NUMBA_ENABLE_CUDASIM", "").strip() not in ("", "0", "false", "False"):
        return False
    try:
        from numba import cuda
        return bool(cuda.is_available())
    except Exception:
        return False


def cuda_device_info() -> dict[str, Any]:
    if not cuda_available():
        return {"available": False, "name": "n/a", "note": "numba CUDA device not available"}
    from numba import cuda
    try:
        dev = cuda.get_current_device()
        name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
        return {
            "available": True,
            "name": name,
            "compute_capability": f"{dev.compute_capability[0]}.{dev.compute_capability[1]}",
            "multiprocessors": getattr(dev, "MULTIPROCESSOR_COUNT", None),
            "max_threads_per_block": getattr(dev, "MAX_THREADS_PER_BLOCK", None),
        }
    except Exception as exc:  # pragma: no cover - driver issues only
        return {"available": True, "name": "unknown", "note": str(exc)}


# -------------------------------------------------------------- CUDA kernel
_KERNEL = None
# `cuda` must be a module-level name: the numba CUDA simulator swaps this exact
# global for its fake module while a kernel runs. A function-local import would
# hide it from that swap and break simulated runs.
cuda = None


def _get_kernel():
    global _KERNEL, cuda
    if _KERNEL is not None:
        return _KERNEL
    if cuda is None:
        from numba import cuda as _cuda_module
        cuda = _cuda_module

    @cuda.jit
    def resize_normalize(src, dst, out_h, out_w, mean, std):
        idx = cuda.grid(1)
        per_image = out_h * out_w
        total = src.shape[0] * per_image
        if idx >= total:
            return
        img = idx // per_image
        rem = idx - img * per_image
        oy = rem // out_w
        ox = rem - oy * out_w

        in_h = src.shape[1]
        in_w = src.shape[2]
        sy = (oy + 0.5) * in_h / out_h - 0.5
        sx = (ox + 0.5) * in_w / out_w - 0.5
        y0 = int(math.floor(sy))
        x0 = int(math.floor(sx))
        y1 = y0 + 1
        x1 = x0 + 1
        if y0 < 0:
            y0 = 0
        if x0 < 0:
            x0 = 0
        if y1 > in_h - 1:
            y1 = in_h - 1
        if x1 > in_w - 1:
            x1 = in_w - 1
        wy = sy - math.floor(sy)
        wx = sx - math.floor(sx)
        if y0 > in_h - 1:
            y0 = in_h - 1
        if x0 > in_w - 1:
            x0 = in_w - 1

        for c in range(3):
            v00 = src[img, y0, x0, c]
            v01 = src[img, y0, x1, c]
            v10 = src[img, y1, x0, c]
            v11 = src[img, y1, x1, c]
            top = v00 * (1.0 - wx) + v01 * wx
            bottom = v10 * (1.0 - wx) + v11 * wx
            value = (top * (1.0 - wy) + bottom * wy) / 255.0
            dst[img, c, oy, ox] = (value - mean[c]) / std[c]

    _KERNEL = resize_normalize
    return _KERNEL


def _stage(path: str) -> np.ndarray | None:
    """Decode + letterbox to a fixed staging size so a batch can be stacked."""
    try:
        img = load_image(path).resize((STAGE_SIZE, STAGE_SIZE), Image.LANCZOS)
        return np.asarray(img, dtype=np.uint8)
    except Exception:
        return None


def _normalize_cpu(batch_u8: np.ndarray) -> np.ndarray:
    out = np.empty((batch_u8.shape[0], 3, CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE),
                   dtype=np.float32)
    for i in range(batch_u8.shape[0]):
        img = Image.fromarray(batch_u8[i], "RGB").resize(
            (CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        out[i] = arr.transpose(2, 0, 1)
    return out


def _normalize_cuda(batch_u8: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Returns (NCHW float32 array, kernel evidence dict). Requires a GPU."""
    from numba import cuda

    kernel = _get_kernel()
    n = batch_u8.shape[0]
    threads = 256
    per_image = CUDA_PREPROCESS_SIZE * CUDA_PREPROCESS_SIZE
    blocks = math.ceil(n * per_image / threads)
    t0 = time.perf_counter()
    d_src = cuda.to_device(batch_u8)
    h2d = time.perf_counter() - t0

    d_dst = cuda.device_array((n, 3, CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE), dtype=np.float32)
    d_mean = cuda.to_device(np.array(IMAGENET_MEAN, dtype=np.float32))
    d_std = cuda.to_device(np.array(IMAGENET_STD, dtype=np.float32))

    t1 = time.perf_counter()
    kernel[blocks, threads](d_src, d_dst, CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE, d_mean, d_std)
    cuda.synchronize()          # the device object has no .synchronize() in numba-cuda
    kernel_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    host = d_dst.copy_to_host()
    cuda.synchronize()
    d2h = time.perf_counter() - t2

    return host, {
        "device": cuda_device_info().get("name", "unknown"),
        "grid_blocks": blocks,
        "block_threads": threads,
        "threads_total": blocks * threads,
        "h2d_ms": round(h2d * 1000, 3),
        "kernel_ms": round(kernel_s * 1000, 3),
        "d2h_ms": round(d2h * 1000, 3),
        "synchronised": True,
    }


# --------------------------------------------------------------- inference
def _spectral_scores(normalised: np.ndarray) -> np.ndarray:
    """Deterministic placeholder score (0-100) from high-frequency residual energy."""
    gray = normalised.mean(axis=1)
    gx = np.diff(gray, axis=2)
    gy = np.diff(gray, axis=1)
    energy = (gx ** 2).mean(axis=(1, 2)) + (gy ** 2).mean(axis=(1, 2))
    total = (gray ** 2).mean(axis=(1, 2)) + 1e-9
    ratio = np.clip(energy / total, 1e-12, None)
    z = 2.2 * (np.log10(ratio) + 3.5)          # centre on ~0.03 % HF energy
    scores = 100.0 / (1.0 + np.exp(-z))
    return np.clip(scores, 0.5, 99.5)


def _torch_model():
    path = DEEPFAKE_MODEL_PATH
    if not path or not os.path.exists(path):
        return None
    try:
        import torch
        import torchvision
    except Exception:
        return None
    builder = getattr(torchvision.models, DEEPFAKE_ARCH, None)
    if builder is None:
        return None
    model = builder(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, 1)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def _torch_scores(normalised: np.ndarray) -> tuple[np.ndarray | None, str, str]:
    model = _torch_model()
    if model is None:
        return None, "", ""
    try:
        import torch
    except Exception:
        return None, "", ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    with torch.no_grad():
        tensor = torch.from_numpy(normalised).to(device)
        logits = model(tensor).squeeze(-1)
        probs = torch.sigmoid(logits).float().cpu().numpy()
    return probs * 100.0, "resnet18-deepfake", f"torch-{device}"


def detect_batch(paths: Sequence[str], threshold: float,
                 force_cpu: bool = False) -> dict[str, Any]:
    """Run preprocessing + inference over every qualifying candidate."""
    t_all = time.perf_counter()
    staged: list[np.ndarray] = []
    kept: list[str] = []
    unsupported: list[str] = []
    for path in paths:
        arr = _stage(path)
        if arr is None:
            unsupported.append(path)
            continue
        staged.append(arr)
        kept.append(path)

    result: dict[str, Any] = {
        "backend": "baseline-spectral-v1",
        "model_name": "baseline-spectral-v1",
        "device": "cpu",
        "threshold": float(threshold),
        "kernel": {"executed": False},
        "timings_ms": {},
        "unsupported": unsupported,
        "scores": [],
        "provenance": MODEL_PROVENANCE["baseline-spectral-v1"],
        "notes": [],
    }

    if not staged:
        result["notes"].append("No decodable images were supplied to the detector.")
        return result

    batch = np.stack(staged, axis=0)
    t_pre = time.perf_counter()
    kernel_evidence: dict[str, Any] = {}
    mode = "cpu"
    if not force_cpu and cuda_available():
        normalised, kernel_evidence = _normalize_cuda(batch)
        mode = "cuda"
    else:
        normalised = _normalize_cpu(batch)
        kernel_evidence = {"executed": False,
                          "reason": "CUDA device unavailable; NumPy path used"}
    preprocess_ms = (time.perf_counter() - t_pre) * 1000

    t_inf = time.perf_counter()
    probs, model_name, device = _torch_scores(normalised)
    if probs is None:
        probs = _spectral_scores(normalised)
        model_name, device = "baseline-spectral-v1", f"cpu-{mode}-preprocess"
        result["notes"].append(
            "No pretrained checkpoint configured (DEEPFAKE_MODEL_PATH); using the bundled "
            "untrained spectral baseline. Scores are placeholders, not validated model output.")
    inference_ms = (time.perf_counter() - t_inf) * 1000

    result["backend"] = model_name
    result["model_name"] = model_name
    result["device"] = device
    result["provenance"] = MODEL_PROVENANCE.get(model_name, MODEL_PROVENANCE["baseline-spectral-v1"])
    result["kernel"] = {"executed": mode == "cuda", **kernel_evidence}
    result["timings_ms"] = {
        "preprocess": round(preprocess_ms, 3),
        "inference": round(inference_ms, 3),
        "total": round((time.perf_counter() - t_all) * 1000, 3),
    }
    for path, score in zip(kept, probs.tolist()):
        result["scores"].append({
            "path": path,
            "score": round(float(score), 2),
            "flagged": float(score) >= float(threshold),
            "decision": ("flagged as likely manipulated" if float(score) >= float(threshold)
                         else "not flagged by the current threshold"),
        })
    if unsupported:
        result["notes"].append(f"{len(unsupported)} candidate(s) could not be decoded and were skipped.")
    return result
