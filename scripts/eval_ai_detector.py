"""Evaluate AI-image detectors on a labelled image set.

This script does not replace the detector used by the app. It is an audit tool
that reports accuracy, precision, recall, F1, false-positive rate and
false-negative rate on labelled AI and genuine images.

Ground truth: an image in the "ai" folder must be labelled 1 (AI-generated),
an image in the "real" folder must be labelled 0 (genuine photograph).
The manifest written by ``scripts/fetch_eval_dataset.py`` records the origin
of every image; the full manifest is copied into the JSON report.

Detectors:
  ufd     UniversalFakeDetect (the app baseline, integrations.ai_image_detector)
  hf      Any Hugging Face image-classification model (--model-id), e.g.
          Tamarillo/ai-image-forensics-guard-tiny (Apache-2.0)
          umm-maybe/AI-image-detector (CC-BY-4.0)

Decision threshold is 0.5 for every detector by default; --threshold changes
it for an analysis run only. The app baseline is not changed.

Usage:
  python scripts/eval_ai_detector.py --manifest data/eval_dataset/manifest.json \
      --detector ufd --out docs/eval/ufd_results.json
  python scripts/eval_ai_detector.py --manifest data/eval_dataset/manifest.json \
      --detector hf --model-id Tamarillo/ai-image-forensics-guard-tiny \
      --out docs/eval/tamarillo_tiny_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FAKE_HINTS = ("fake", "artificial", "ai", "generated", "synthetic", "machine", "dall")
REAL_HINTS = ("real", "human", "natural", "photo", "authentic", "camera")


def load_items(args) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if args.manifest:
        manifest_path = Path(args.manifest)
        root = manifest_path.parent
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
        for r in records:
            kind = r.get("kind")
            if kind not in ("ai", "real"):
                continue
            path = root / kind / r["file"]
            if path.is_file():
                items.append({"path": path, "label": 1 if kind == "ai" else 0,
                              "kind": kind, "meta": r})
        return items
    for kind, folder in (("ai", args.ai_dir), ("real", args.real_dir)):
        if not folder:
            continue
        for path in sorted(Path(folder).glob("*")):
            if path.suffix.lower() in IMAGE_EXTS:
                items.append({"path": path, "label": 1 if kind == "ai" else 0,
                              "kind": kind, "meta": {"file": path.name}})
    return items


class UFDRunner:
    name = "UniversalFakeDetect (app baseline, CLIP ViT-L/14 linear probe)"

    def __init__(self, threshold: float, weights: str | None = None):
        from integrations.ai_image_detector import detector
        self.detector = detector
        self.threshold = threshold
        self.weights = weights

    def predict(self, image: Image.Image) -> tuple[float, str]:
        r = self.detector.detect(image, weights_path=self.weights)
        return float(r["fake_probability"]), r["model"]


class HFRunner:
    def __init__(self, model_id: str, threshold: float):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.torch = torch
        self.model_id = model_id
        self.threshold = threshold
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.eval()
        self.name = f"Hugging Face {model_id}"
        self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        self.fake_idx = self._find_label(FAKE_HINTS, exclude=REAL_HINTS)
        if self.fake_idx is None:
            raise SystemExit(f"Cannot identify the AI-generated class in {self.id2label}. "
                             "Use a model whose labels name the two classes.")

    def _find_label(self, hints, exclude=()):
        for idx, label in self.id2label.items():
            low = label.lower()
            if any(h in low for h in hints) and not any(x in low for x in exclude):
                return idx
        return None

    def predict(self, image: Image.Image) -> tuple[float, str]:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
            probs = self.torch.softmax(logits, dim=-1)[0]
        return float(probs[self.fake_idx].item()), self.name


def roc_auc(y_true: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def metrics(y_true: list[int], y_pred: list[int], scores: list[float]) -> dict[str, Any]:
    tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)
    n = len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and (precision + recall) else None)
    return {
        "n": n,
        "ai_images": sum(y_true),
        "genuine_images": n - sum(y_true),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round((tp + tn) / n, 4) if n else None,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) else None,
        "false_negative_rate": round(fn / (fn + tp), 4) if (fn + tp) else None,
        "roc_auc": round(auc, 4) if (auc := roc_auc(y_true, scores)) is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="manifest.json from fetch_eval_dataset.py")
    ap.add_argument("--ai-dir")
    ap.add_argument("--real-dir")
    ap.add_argument("--detector", choices=["ufd", "hf"], default="ufd")
    ap.add_argument("--model-id", help="Hugging Face model id (for --detector hf)")
    ap.add_argument("--weights", help="UFD weights path (default: bundled)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="evaluate at most N images per class")
    ap.add_argument("--out", help="write JSON result here")
    args = ap.parse_args()
    if args.detector == "hf" and not args.model_id:
        ap.error("--model-id is required with --detector hf")

    items = load_items(args)
    if args.limit:
        kept_ai = kept_real = 0
        filtered = []
        for it in items:
            if it["label"] == 1 and kept_ai < args.limit:
                kept_ai += 1
                filtered.append(it)
            elif it["label"] == 0 and kept_real < args.limit:
                kept_real += 1
                filtered.append(it)
        items = filtered
    if not items:
        raise SystemExit("No images found. Check --manifest or --ai-dir/--real-dir.")

    runner = (UFDRunner(args.threshold, args.weights) if args.detector == "ufd"
              else HFRunner(args.model_id, args.threshold))
    print(f"detector: {runner.name}")
    print(f"images: {len(items)} ({sum(1 for i in items if i['label'] == 1)} AI, "
          f"{sum(1 for i in items if i['label'] == 0)} genuine)")

    y_true: list[int] = []
    y_pred: list[int] = []
    scores: list[float] = []
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, it in enumerate(items, 1):
        t_img = time.perf_counter()
        try:
            with Image.open(it["path"]) as im:
                image = im.convert("RGB")
            prob, model_name = runner.predict(image)
        except Exception as exc:
            rows.append({"file": str(it["path"]), "kind": it["kind"],
                         "label": it["label"], "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{idx}/{len(items)}] ERROR {it['path'].name}: {exc}")
            continue
        label = 1 if prob >= args.threshold else 0
        ok = label == it["label"]
        y_true.append(it["label"])
        y_pred.append(label)
        scores.append(prob)
        rows.append({
            "file": Path(it["path"]).name,
            "kind": it["kind"],
            "label": it["label"],
            "fake_probability": round(prob, 6),
            "predicted": "ai" if label else "real",
            "correct": ok,
            "ms": round((time.perf_counter() - t_img) * 1000, 1),
            "title": (it.get("meta") or {}).get("title", ""),
            "source_page": (it.get("meta") or {}).get("source_page", ""),
        })
        print(f"[{idx}/{len(items)}] {it['kind']:4s} {it['path'].name:14s} "
              f"p_fake={prob:.4f} pred={'ai' if label else 'real'} "
              f"{'OK' if ok else 'WRONG'}")

    total_s = time.perf_counter() - t0
    m = metrics(y_true, y_pred, scores)
    result = {
        "detector": runner.name,
        "model_id": getattr(runner, "model_id", None),
        "threshold": args.threshold,
        "dataset_manifest": args.manifest,
        "dataset_manifest_records": [
            {k: it.get("meta", {}).get(k) for k in
             ("file", "kind", "title", "source_page", "original_url", "license")}
            for it in items
        ] if args.manifest else None,
        "elapsed_s": round(total_s, 1),
        "ms_per_image": round(total_s / max(1, len(rows)) * 1000, 1),
        "metrics": m,
        "rows": rows,
    }
    print("\nMETRICS:")
    print(json.dumps(m, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"written: {out}")


if __name__ == "__main__":
    main()
