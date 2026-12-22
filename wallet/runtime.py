"""Runtime reporting for the optional CUDA preprocessing path."""
from .detect import cuda_device_info

CUDA_UNAVAILABLE = "CUDA unavailable — no compatible NVIDIA GPU detected."


def cuda_status():
    device = cuda_device_info()
    if not device["available"] or device["name"].strip().lower() in {"", "n/a", "unknown"}:
        return {"available": False, "name": "", "note": CUDA_UNAVAILABLE}
    return device
