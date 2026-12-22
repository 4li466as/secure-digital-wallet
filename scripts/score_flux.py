"""CPU benchmark for the pinned candidates. Run each model in its own process."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integrations.ai_detector_candidates import hash_asset
from integrations.common import MODELS_DIR
from scripts.score_ai_improvement import cohort, memory_mib

OUT = ROOT / "docs/flux_detection"
SPECIALIST = {
    "repo": "ash12321/flux-detector-vit",
    "revision": "3c555862a5e2e0d464f471dadcdf527d3469b27c",
    "processor": "google/vit-base-patch16-224@3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
    "sha256": "e99aeebf97d6084a6de1a24cbe3b7660b48ed390b1bea7c62ebfbf11e5de8ee8",
    "config": "bc2c85bb3f46ea09a79c52821f14ed4ab56516feb5cb000f36c8658101b24e75",
    "processor_sha256": "90d1ae427c27d2b9dcb01f6a62ba96aa67aac2de1697c59cd212055b5035c4a2",
}


def load_model(name):
    if name == "ufd":
        import torch
        from integrations.ai_image_detector import detector

        torch.set_num_threads(4)
        def baseline(image):
            result = detector.component(image)
            if result["state"] != "ok" or result["device"] != "cpu":
                raise RuntimeError("Expected the original UFD model on CPU")
            return result["data"]["fake_probability"]
        return baseline, dict(sha256=hash_asset(detector.default_weights_path()))
    if name == "specialist":
        import torch
        from transformers import ViTForImageClassification, ViTImageProcessor

        directory = MODELS_DIR / "flux_vit"
        for filename, key in [("model.safetensors", "sha256"), ("config.json", "config"),
                              ("preprocessor_config.json", "processor_sha256")]:
            if hash_asset(directory / filename) != SPECIALIST[key]:
                raise ValueError(f"Unexpected specialist file {filename}")
        torch.set_num_threads(4)
        model = ViTForImageClassification.from_pretrained(directory, local_files_only=True,
                                                        use_safetensors=True).cpu().eval()
        processor = ViTImageProcessor.from_pretrained(directory, local_files_only=True)

        @torch.inference_mode()
        def specialist(image):
            tensor = processor(images=image, return_tensors="pt")
            logits = model(**tensor).logits
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError("Invalid specialist logits")
            return float(logits.softmax(dim=1)[0, 1])
        return specialist, SPECIALIST
    if name == "community":
        from integrations.community_forensics import detector
        return (lambda im: detector.detect(im)["fake_probability"]), dict(
            repo=detector.MODEL_REPO, revision=detector.MODEL_REVISION, sha256=detector.ASSETS["onnx/model.onnx"])
    if name == "detectra":
        from integrations import detectra
        runner = detectra._ready()
    elif name == "openfake":
        from integrations import detectra_openfake
        runner = detectra_openfake._ready()
    else:
        raise ValueError(f"Unknown detector {name}")
    if runner.model.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("Expected CPU inference")
    return (lambda im: runner.predict(im)[0]), runner.provenance


def records(split):
    if split in ("fit", "final"):
        return cohort(split)
    if split.endswith("_people"):
        # Alternate crops of the same Commons source, identified by visual review.
        excluded = {"people_009", "people_011", "people_016", "people_027", "people_030"}
        return [x for x in records("people") if x["split"] == split.removesuffix("_people")
                and x["id"] not in excluded]
    return json.loads((OUT / f"{split}.json").read_text(encoding="utf-8"))


def run(name, splits):
    start = time.perf_counter()
    predict, metadata = load_model(name)
    load_time = time.perf_counter() - start
    for split in splits:
        rows = []
        for i, item in enumerate(records(split)):
            path = ROOT / item["path"]
            if hash_asset(path) != item["sha256"]:
                raise ValueError(f"Changed input {item['id']}")
            with Image.open(path) as im:
                rgb = im.convert("RGB")
            if i == 0:
                predict(rgb)
            start = time.perf_counter()
            score = predict(rgb)
            ms = 1000 * (time.perf_counter() - start)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid score")
            rows.append(dict(id=item["id"], sha256=item["sha256"], score=score, ms=ms))
            if (i + 1) % 40 == 0:
                print(name, split, i + 1, flush=True)
        output = dict(model=name, split=split, device="cpu", provenance=metadata, load_s=load_time,
                      peak_mib=memory_mib(), median_ms=statistics.median(r["ms"] for r in rows), rows=rows)
        (OUT / f"{split}_{name}.json").write_text(json.dumps(output, indent=2))
        print(name, split, len(rows), round(output["median_ms"], 1), round(output["peak_mib"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["ufd", "community", "detectra", "openfake", "specialist"])
    parser.add_argument("splits", nargs="+", choices=["fit", "validation", "replication", "final", "views",
                                                     "validation_people", "replication_people"])
    args = parser.parse_args()
    run(args.model, args.splits)
