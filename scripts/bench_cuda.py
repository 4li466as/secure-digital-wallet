"""CUDA detection benchmark: CPU vs GPU preprocessing and inference (requirement 8).

    python scripts/bench_cuda.py --trials 5 --images 24

Reports per-batch median times for the NumPy preprocessing path and the Numba
CUDA kernel path, including H2D / kernel / D2H transfer costs with synchronised
GPU timing. On a machine without an NVIDIA GPU the CPU path is measured and the
GPU columns are reported as unavailable rather than estimated.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402

from wallet.config import DATA_DIR, DEEPFAKE_THRESHOLD  # noqa: E402
from wallet.detect import (cuda_available, cuda_device_info, detect_batch,
                           MODEL_PROVENANCE)

BENCH_DIR = DATA_DIR / "benchmarks"


def _make_images(count: int, folder: Path) -> list[str]:
    rng = np.random.default_rng(7)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        size = int(rng.integers(320, 720))
        arr = (rng.random((size, size, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr, "RGB").save(folder / f"img_{i:02d}.jpg", "JPEG", quality=88)
        paths.append(str(folder / f"img_{i:02d}.jpg"))
    return paths


def _run(paths: list[str], force_cpu: bool, trials: int) -> dict:
    pre, inf, total = [], [], []
    kernel = {}
    for _ in range(trials):
        out = detect_batch(paths, DEEPFAKE_THRESHOLD, force_cpu=force_cpu)
        pre.append(out["timings_ms"]["preprocess"])
        inf.append(out["timings_ms"]["inference"])
        total.append(out["timings_ms"]["total"])
        kernel = out["kernel"]
    return {
        "preprocess": statistics.median(pre),
        "inference": statistics.median(inf),
        "total": statistics.median(total),
        "kernel": kernel,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--images", type=int, default=24)
    args = parser.parse_args()

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    paths = _make_images(args.images, BENCH_DIR / "cuda_images")
    device = cuda_device_info()
    print(f"images: {len(paths)} · CUDA available: {cuda_available()} · device: {device.get('name')}")

    cpu = _run(paths, force_cpu=True, trials=args.trials)
    gpu = _run(paths, force_cpu=False, trials=args.trials) if cuda_available() else None

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rows = [
        ["CPU (NumPy)", f"{cpu['preprocess']:.2f}", f"{cpu['inference']:.2f}",
         f"{cpu['total']:.2f}", "n/a", "n/a"],
    ]
    if gpu is not None:
        speedup = cpu["total"] / gpu["total"] if gpu["total"] else 0.0
        kernel = gpu["kernel"]
        rows.append([
            f"GPU ({device.get('name', 'CUDA')})",
            f"{gpu['preprocess']:.2f}",
            f"{gpu['inference']:.2f}",
            f"{gpu['total']:.2f}",
            f"{speedup:.2f}",
            (f"grid {kernel.get('grid_blocks')} x {kernel.get('block_threads')} thr, "
             f"kernel {kernel.get('kernel_ms')} ms, H2D {kernel.get('h2d_ms')} ms, "
             f"D2H {kernel.get('d2h_ms')} ms"),
        ])

    columns = ["path", "preprocess median (ms)", "inference median (ms)",
               "total median (ms)", "speedup vs CPU", "kernel evidence"]
    print("\n" + " | ".join(columns))
    for row in rows:
        print(" | ".join(str(c) for c in row))

    notes = [
        f"Inference backend: {MODEL_PROVENANCE['baseline-spectral-v1']['name']} "
        f"({MODEL_PROVENANCE['baseline-spectral-v1']['kind']}).",
        "GPU timing is synchronised after the preprocessing kernel and after the device-to-host copy.",
    ]
    if gpu is None:
        notes.append("No NVIDIA GPU detected on this host: GPU columns are unavailable, not estimated. "
                     "Repeat this script on the CUDA lab machine for the CPU-vs-GPU comparison.")
    else:
        notes.append("Transfer costs (H2D/D2H) are included in the GPU total.")

    report = {
        "title": "CUDA deepfake preprocessing/inference benchmark",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "meta": {
            "trials": args.trials,
            "images per batch": len(paths),
            "resize target": 224,
            "device": device.get("name", "n/a"),
            "cuda available": cuda_available(),
        },
        "columns": columns,
        "rows": rows,
        "notes": notes,
    }
    (BENCH_DIR / f"cuda_detect_{ts}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(BENCH_DIR / f"cuda_detect_{ts}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        writer.writerows(rows)
    print(f"\nreport written: {BENCH_DIR / f'cuda_detect_{ts}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
