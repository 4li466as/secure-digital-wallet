"""Evaluate frozen detection checkpoints at their fixed 0.5 operating point."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_ai_detector import metrics

AUDIT = ROOT / "docs/real_world_audit"
OUT = AUDIT / "ai_model_evaluation"
SOURCES = {
    "tamarillo": ("Tamarillo/ai-image-forensics-guard-tiny", "6a94ce6b3cd5b76529a024044bb6d4e287dc82bb"),
    "community": ("buildborderless/CommunityForensics-DeepfakeDet-ViT", "ac6ee457bea904a373065754107451793b56db00"),
    "umm": ("umm-maybe/AI-image-detector", "c7e223baf11bc40528af364ba7bdea030ef42f9e"),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Candidate:
    def __init__(self, name):
        from huggingface_hub import hf_hub_download
        from transformers import CLIPImageProcessor, ViTImageProcessor, AutoModelForImageClassification

        repo, revision = SOURCES[name]
        path = Path(hf_hub_download(repo, "config.json", revision=revision, local_files_only=True)).parent
        self.name = name
        self.config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.processor = (CLIPImageProcessor if name == "community" else ViTImageProcessor).from_pretrained(path)
        if name == "umm":
            self.model = AutoModelForImageClassification.from_pretrained(path, trust_remote_code=False).eval()
            checkpoint = path / "pytorch_model.bin"
        else:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            checkpoint = path / "onnx/model.onnx"
            self.model = ort.InferenceSession(str(checkpoint), opts, providers=["CPUExecutionProvider"])
        self.provenance = dict(repo=repo, revision=revision, artifact=checkpoint.relative_to(path).as_posix(),
                               sha256=sha256(checkpoint), bytes=checkpoint.stat().st_size,
                               processor_sha256=sha256(path / "preprocessor_config.json"), device="cpu")

    def predict(self, image):
        if self.name == "umm":
            import torch

            with torch.inference_mode():
                logits = self.model(**self.processor(image, return_tensors="pt")).logits[0].numpy()
        else:
            values = self.processor(image, return_tensors="np")["pixel_values"]
            logits = self.model.run(None, {"pixel_values": values})[0][0]
        if self.name == "community":
            p = math.exp(-float(np.logaddexp(0.0, -logits[0])))
        else:
            classes = self.config["id2label"]
            idx = next(int(k) for k, v in classes.items() if v.lower() == "artificial")
            relative = np.exp(logits - logits.max())
            p = float(relative[idx] / relative.sum())
        return p, {"logits": logits.tolist()}


class Baseline:
    def __init__(self, native_crop):
        import torch
        from huggingface_hub import hf_hub_download
        from integrations.ai_image_detector import detector
        from torchvision.transforms import CenterCrop, Normalize, ToTensor, Compose

        checkpoint = detector.default_weights_path()
        loaded, reason = detector._load_model(checkpoint)
        if loaded is None:
            raise RuntimeError(reason)
        self.model, self.processor, self.weight, self.bias, device = loaded
        if device != "cpu":
            raise RuntimeError("This benchmark requires CPU inference")
        self.torch = torch
        image_processor = self.processor.image_processor
        self.pixel_transform = Compose([
            CenterCrop(224), ToTensor(), Normalize(image_processor.image_mean, image_processor.image_std)
        ]) if native_crop else None
        backbone = Path(hf_hub_download("openai/clip-vit-large-patch14", "model.safetensors",
                                        local_files_only=True))
        self.provenance = dict(artifact=checkpoint.name, sha256=sha256(checkpoint), device=device,
                               clip_revision=backbone.parent.name, clip_sha256=sha256(backbone),
                               head_shape=list(self.weight.shape),
                               head_l2_norm=float(self.weight.norm()), bias=self.bias.item(),
                               processor=self.processor.image_processor.to_dict())

    def predict(self, image):
        torch = self.torch
        pixels = (self.pixel_transform(image).unsqueeze(0) if self.pixel_transform
                  else self.processor(images=image, return_tensors="pt")["pixel_values"])
        with torch.inference_mode():
            raw = self.model.get_image_features(pixel_values=pixels)
            projected = raw.pooler_output if hasattr(raw, "pooler_output") else raw
            if hasattr(raw, "last_hidden_state"):
                pooled = self.model.vision_model.post_layernorm(raw.last_hidden_state[:, 0])
            else:
                pooled = self.model.vision_model(pixel_values=pixels).pooler_output
            independently_projected = self.model.visual_projection(pooled)
            logit = torch.nn.functional.linear(projected, self.weight, self.bias).item()
            naive = torch.nn.functional.linear(
                torch.nn.functional.normalize(projected), self.weight, self.bias).item()
        return math.exp(-float(np.logaddexp(0.0, -logit))), dict(
            logit=logit, normalized_feature_counterfactual_logit=naive,
            projection_max_error=float((projected - independently_projected).abs().max()))


def evaluate(rows):
    outcomes = [int(r["probability"] >= 0.5) for r in rows]
    scores = [r["probability"] for r in rows]
    result = metrics([r["truth"] for r in rows], outcomes, scores)
    if result["tp"] + result["fp"] + result["fn"]:
        result["f1"] = round(2 * result["tp"] / (2 * result["tp"] + result["fp"] + result["fn"]), 4)
    result["median_ms"] = round(statistics.median(r["ms"] for r in rows), 1)
    return result


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("ufd", "ufd_native", *SOURCES))
    parser.add_argument("split", choices=("validation", "test"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    if args.split == "validation":
        manifest = [dict(record, path=f"docs/real_world_audit/images/{record['filename']}")
                    for record in json.loads((AUDIT / "dataset.json").read_text(encoding="utf-8"))
                    if record["category"] in {"ai", "camera"}]
    else:
        manifest = json.loads((OUT / "test_manifest.json").read_text(encoding="utf-8"))
    warmed = time.perf_counter()
    runner = Baseline(args.model == "ufd_native") if args.model.startswith("ufd") else Candidate(args.model)
    load_seconds = time.perf_counter() - warmed
    results = []
    for i, record in enumerate(manifest, 1):
        path = ROOT / record["path"]
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Image bytes changed for {record['id']}")
        with Image.open(path) as original:
            fmt, image = original.format, original.convert("RGB")
        if i == 1:
            runner.predict(image)
        start = time.perf_counter()
        score, details = runner.predict(image)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid score for {record['id']}")
        results.append(dict(record, truth=int(record["label"] == "ai"), format=fmt, probability=score,
                            ms=(time.perf_counter() - start) * 1000, **details))
        if i % 15 == 0:
            print(args.model, args.split, i, flush=True)
    generators = sorted({r["generator"] for r in results if r.get("generator")})
    result = dict(model=args.model, split=args.split, threshold=0.5, provenance=runner.provenance,
                  load_seconds=load_seconds, overall=evaluate(results),
                  by_generator={name: evaluate([r for r in results if r.get("generator") == name])
                                for name in generators}, rows=results)
    (OUT / f"{args.split}_{args.model}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["overall"]), flush=True)


if __name__ == "__main__":
    main()
