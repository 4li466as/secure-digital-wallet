"""Check the CUDA kernel shape and its maths without an NVIDIA GPU.

What this script does
---------------------
1. Builds a small batch of 256x256 staging images.
2. Computes the launch configuration exactly as the GPU code does
   (threads per block 256, blocks = ceil(N * 224 * 224 / 256)).
3. Runs `wallet.detect`'s `resize_normalize` kernel and compares the result
   with the NumPy reference path.

On a machine with an NVIDIA GPU the kernel runs on the device, and the report is
real GPU evidence. On a machine without one, Numba's CUDA simulator runs the same
kernel in Python on the CPU. That run proves the kernel compiles and its maths is
correct. It is **not** GPU evidence, and the report says so in the title and in
the notes.

Usage:
    python scripts/kernel_check.py --images 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BENCH = ROOT / "data" / "benchmarks"

import numpy as np  # noqa: E402

from wallet import detect  # noqa: E402
from wallet.config import CUDA_PREPROCESS_SIZE  # noqa: E402
THREADS = 256


def reference_bilinear(batch: np.ndarray, out_h: int, out_w: int,
                       mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """NumPy copy of the kernel maths, written line for line from the kernel.

    PIL's BILINEAR resize is a different resampler (it averages over the source
    footprint), so it cannot be used as an exact reference for a point-sampled
    bilinear downscale.
    """
    n, in_h, in_w, _ = batch.shape
    ys = (np.arange(out_h) + 0.5) * in_h / out_h - 0.5
    xs = (np.arange(out_w) + 0.5) * in_w / out_w - 0.5
    fy = np.floor(ys)
    fx = np.floor(xs)
    y0 = np.clip(fy.astype(np.int64), 0, in_h - 1)
    x0 = np.clip(fx.astype(np.int64), 0, in_w - 1)
    y1 = np.clip(fy.astype(np.int64) + 1, 0, in_h - 1)
    x1 = np.clip(fx.astype(np.int64) + 1, 0, in_w - 1)
    wy = (ys - fy)[None, :, None]
    wx = (xs - fx)[None, None, :]

    out = np.empty((n, 3, out_h, out_w), dtype=np.float32)
    for c in range(3):
        src = batch[:, :, :, c].astype(np.float32)
        v00 = src[:, y0][:, :, x0]
        v01 = src[:, y0][:, :, x1]
        v10 = src[:, y1][:, :, x0]
        v11 = src[:, y1][:, :, x1]
        top = v00 * (1.0 - wx) + v01 * wx
        bottom = v10 * (1.0 - wx) + v11 * wx
        value = (top * (1.0 - wy) + bottom * wy) / 255.0
        out[:, c] = (value - mean[c]) / std[c]
    return out


def load_batch(count: int) -> tuple[np.ndarray, str]:
    folder = BENCH / "corpus" / "candidates"
    paths = sorted(folder.glob("*.jpg"))[:count]
    staged = []
    for path in paths:
        arr = detect._stage(str(path))
        if arr is not None:
            staged.append(arr)
    if not staged:
        return (np.zeros((count, detect.STAGE_SIZE, detect.STAGE_SIZE, 3), dtype=np.uint8),
                "synthetic zeros (corpus images not found)")
    return np.stack(staged, axis=0), f"{len(staged)} images from data/benchmarks/corpus/candidates"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=2)
    args = ap.parse_args()

    # Probe the GPU in a child process, so a missing driver cannot poison this
    # process. Without a device, select the simulator before numba.cuda loads.
    probe = subprocess.run(
        [sys.executable, "-c", "from numba import cuda; print(cuda.is_available())"],
        capture_output=True, text=True, timeout=180,
    )
    real_gpu = probe.returncode == 0 and probe.stdout.strip().endswith("True")
    if not real_gpu:
        os.environ["NUMBA_ENABLE_CUDASIM"] = "1"

    batch, source = load_batch(args.images)
    n = batch.shape[0]
    per_image = CUDA_PREPROCESS_SIZE * CUDA_PREPROCESS_SIZE
    threads = THREADS
    blocks = int(np.ceil(n * per_image / threads))

    print("=" * 72)
    print("CUDA kernel check")
    print("=" * 72)
    print(f"images            : {n} ({source})")
    print(f"staging size      : {detect.STAGE_SIZE}x{detect.STAGE_SIZE} -> {CUDA_PREPROCESS_SIZE}x{CUDA_PREPROCESS_SIZE}")
    print(f"elements total    : {n * per_image}")
    print(f"threads per block : {threads}")
    print(f"blocks (grid)     : {blocks}")
    print(f"threads total     : {blocks * threads}")
    if real_gpu:
        print(f"device            : {detect.cuda_device_info().get('name')}")
        print("mode              : REAL GPU EXECUTION")
    else:
        print("device            : none (no NVIDIA GPU on this host)")
        print("mode              : Numba CUDA SIMULATOR on the CPU")
        print()
        print("  !! This is a CPU simulation, not GPU evidence. It shows that the")
        print("  !! kernel compiles and that its maths matches the NumPy path.")
        print("  !! Run the same script on a CUDA machine for real GPU evidence.")
    print("-" * 72)

    kernel = detect._get_kernel()
    dst = np.zeros((n, 3, CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE), dtype=np.float32)
    mean = np.array(detect.IMAGENET_MEAN, dtype=np.float32)
    std = np.array(detect.IMAGENET_STD, dtype=np.float32)
    # A GPU launch is asynchronous: without a synchronise call the timer would
    # read the launch time, not the kernel time.
    sync = getattr(detect.cuda, "synchronize", None) or (lambda: None)

    # The first launch compiles the kernel (seconds on a real GPU). Discard it,
    # so the reported time is one steady-state launch of the same batch.
    kernel[blocks, threads](batch, dst, CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE, mean, std)
    sync()

    t0 = time.perf_counter()
    kernel[blocks, threads](batch, dst, CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE, mean, std)
    sync()
    kernel_s = time.perf_counter() - t0

    reference = reference_bilinear(batch, CUDA_PREPROCESS_SIZE, CUDA_PREPROCESS_SIZE, mean, std)
    diff = np.abs(dst - reference)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    ok = max_diff < 1e-4

    print(f"kernel time       : {kernel_s * 1000:.1f} ms ({'device' if real_gpu else 'simulated'})")
    print(f"max |kernel-ref|  : {max_diff:.6f}")
    print(f"mean|kernel-ref|  : {mean_diff:.6f}")
    print(f"result            : {'PASS - kernel maths matches the reference' if ok else 'FAIL - values differ'}")
    print("=" * 72)

    title = ("CUDA kernel shape check (REAL GPU execution)" if real_gpu
             else "CUDA kernel shape check (CPU simulation - NOT GPU evidence)")
    mode = "cuda-device" if real_gpu else "cuda-simulator-cpu"
    report = {
        "title": title,
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "meta": {
            "images": n,
            "staging": f"{detect.STAGE_SIZE}->{CUDA_PREPROCESS_SIZE}",
            "threads per block": threads,
            "grid blocks": blocks,
            "mode": mode,
            "device": detect.cuda_device_info().get("name", "n/a"),
        },
        "columns": ["item", "value"],
        "rows": [
            ["images per batch", n],
            ["elements per image", per_image],
            ["threads per block", threads],
            ["grid blocks", blocks],
            ["threads launched", blocks * threads],
            [f"kernel time (ms, {'device' if real_gpu else 'simulated'})",
             f"{kernel_s * 1000:.1f}"],
            ["max abs diff vs NumPy reference", f"{max_diff:.6f}"],
            ["kernel maths", "matches reference" if ok else "MISMATCH"],
        ],
        "notes": [
            ("Real GPU execution with Numba CUDA." if real_gpu else
             "CPU simulation with Numba's CUDA simulator. This is NOT GPU evidence: it proves the "
             "kernel compiles and computes the same values as NumPy, nothing about GPU speed."),
            "The time is one steady-state launch after a warm-up launch that absorbs the JIT compile, "
            "synchronised before the timer stops.",
            "Launch configuration is computed by the same formula the GPU path uses: "
            f"blocks = ceil(N x {CUDA_PREPROCESS_SIZE} x {CUDA_PREPROCESS_SIZE} / {threads}).",
            "For the assignment's CUDA criterion, run scripts/bench_cuda.py on a machine with an "
            "NVIDIA GPU (for example Google Colab with a T4) and capture the kernel evidence block.",
        ],
    }

    BENCH.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = BENCH / f"kernel_check_{stamp}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report written: {out.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
