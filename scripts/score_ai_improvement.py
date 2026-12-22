"""Run one pinned detector per process and record warm CPU and peak RSS."""
import argparse
import ctypes
import json
from pathlib import Path
import statistics
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_ai_detection import AUDIT, OUT as OLD, Candidate, Baseline, sha256
from integrations.ai_detector_candidates import MODELS, OnnxDetector

OUT = ROOT / "docs/ai_detection_improvement"


def memory_mib():
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "rss", "peak_paged", "paged", "peak_nonpaged",
                                                     "nonpaged", "pagefile", "peak_pagefile")]

        values = Counters()
        values.cb = ctypes.sizeof(values)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        if not kernel.K32GetProcessMemoryInfo(wintypes.HANDLE(kernel.GetCurrentProcess()),
                                              ctypes.byref(values), values.cb):
            raise ctypes.WinError()
        return values.peak / 1024 ** 2
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024)


def cohort(split):
    if split == "fit":
        return [dict(r, path=f"docs/real_world_audit/images/{r['filename']}")
                for r in json.loads((AUDIT / "dataset.json").read_text(encoding="utf-8"))
                if r["category"] in {"ai", "camera"}]
    path = OLD / "test_manifest.json" if split == "validation" else OUT / f"{split}_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("ufd", "community", "tamarillo", "umm", *MODELS))
    parser.add_argument("split", choices=("fit", "validation", "final", "robustness"))
    args = parser.parse_args()
    records = cohort(args.split)
    before = memory_mib()
    start = time.perf_counter()
    if args.model == "ufd":
        import torch

        torch.set_num_threads(4)
        runner = Baseline(False)
    elif args.model in MODELS:
        runner = OnnxDetector(args.model)
    else:
        import torch

        torch.set_num_threads(4)
        runner = Candidate(args.model)
    load = time.perf_counter() - start
    rows = []
    for index, record in enumerate(records):
        path = ROOT / record["path"]
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Image bytes changed: {record['id']}")
        with Image.open(path) as original:
            image = original.convert("RGB")
        if index == 0:
            runner.predict(image)
        start = time.perf_counter()
        value, details = runner.predict(image)
        rows.append(dict(id=record["id"], sha256=record["sha256"], score=value,
                         truth=int(record["label"] == "ai"), generator=record.get("generator"),
                         variant=record.get("variant"), ms=(time.perf_counter() - start) * 1000, **details))
        if (index + 1) % 25 == 0:
            print(args.model, args.split, index + 1, flush=True)
    output = dict(model=args.model, split=args.split, provenance=runner.provenance, rows=rows,
                  median_ms=statistics.median(row["ms"] for row in rows), load_s=load,
                  peak_rss_mib=memory_mib(), startup_peak_rss_mib=before)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"scores_{args.split}_{args.model}.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(args.model, args.split, len(rows), round(output["median_ms"], 1), round(output["peak_rss_mib"]), flush=True)


if __name__ == "__main__":
    main()
