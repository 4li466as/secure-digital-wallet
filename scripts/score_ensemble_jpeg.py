"""Score identical JPEG transcodes with the unchanged production detectors."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
INPUT = ROOT / "docs/ai_detection_improvement"
OUTPUT = ROOT / "docs/ai_ensemble"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("ufd", "community", "detectra"))
    args = parser.parse_args()
    import torch
    from integrations import detectra
    from integrations.ai_image_detector import detector as ufd
    from integrations.community_forensics import detector as community

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        raise RuntimeError("The benchmark expects CPU-only execution.")
    component = {"ufd": ufd.component, "community": community.component, "detectra": detectra.component}[args.model]
    manifest = {r["id"]: r for r in json.loads((INPUT / "final_manifest.json").read_text(encoding="utf-8"))}
    parents = [manifest[r["parent_id"]] for r in json.loads((INPUT / "robustness_manifest.json").read_text(encoding="utf-8"))
               if r["variant"] == "jpeg_q55"]
    if len(parents) != len({r["sha256"] for r in parents}) or len(parents) != 24:
        raise ValueError("Unexpected robustness parent cohort.")
    results = []
    for i, row in enumerate(parents):
        raw = (ROOT / row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed parent {row['id']}")
        with Image.open(io.BytesIO(raw)) as source:
            rgb = source.convert("RGB")
        if i == 0:
            component(rgb)
        for quality in (None, 85, 55, 30):
            if quality is None:
                sample = rgb
            else:
                buffer = io.BytesIO()
                rgb.save(buffer, "JPEG", quality=quality, subsampling=2)
                raw = buffer.getvalue()
                with Image.open(io.BytesIO(raw)) as encoded:
                    sample = encoded.convert("RGB")
            start = time.perf_counter()
            result = component(sample)
            elapsed = (time.perf_counter() - start) * 1000
            if result["state"] != "ok" or result["device"] != "cpu":
                raise RuntimeError(result)
            data = result["data"]
            results.append(dict(id=row["id"], parent_sha256=row["sha256"],
                                encoded_sha256=hashlib.sha256(raw).hexdigest(), encoded_bytes=len(raw),
                                quality=quality, truth=int(row["label"] == "ai"), ms=elapsed,
                                score=data["fake_probability"], label=data["label"],
                                checkpoint_sha256=data["checkpoint_sha256"]))
        if (i + 1) % 6 == 0:
            print(args.model, i + 1, "parents", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / f"jpeg_{args.model}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
