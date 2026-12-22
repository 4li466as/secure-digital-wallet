"""Assess matched face images with the same pretrained SBI adapter as image analysis."""
from pathlib import Path
import time

from PIL import Image, ImageOps

from integrations.insightface_detection import detector as face_detector
from integrations.self_blended import detector as sbi

PROVENANCE = {
    "model": sbi.MODEL_LABEL,
    "source": "https://github.com/mapooon/SelfBlendedImages",
    "face_region_detector": "InsightFace SCRFD on CPU",
    "input": "Expanded face crops, 380 × 380 RGB, scaled to [0,1]",
    "output": "Maximum detected face manipulation score as a percentage",
    "scope": "Face-swap signals. Images without detected faces are unassessed.",
}


def assess(paths, threshold):
    started = time.perf_counter()
    scores = {}
    prepare_seconds = 0.0
    assess_seconds = 0.0
    model = sbi.status(force_cpu=True) if paths else {"available": False}
    face_model = face_detector.model_status() if model["available"] else {}
    unavailable = next((item["reason"] for item in (model, face_model)
                        if item and not item["available"] and item.get("reason")), "")

    for offset in range(0, len(paths), 8):
        loaded = []
        prep_start = time.perf_counter()
        for path in paths[offset:offset + 8]:
            if unavailable:
                scores[path] = {"path": path, "score": None, "decision": "Model unavailable. Check CPU model setup."}
                continue
            try:
                with Image.open(Path(path)) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
            except (OSError, ValueError):
                scores[path] = {"path": path, "score": None, "decision": "Unsupported image or decode failed."}
                continue
            try:
                faces = face_detector.detect(image)["faces"]
            except Exception:
                scores[path] = {"path": path, "score": None, "decision": "Face detection failed. Image unassessed."}
                continue
            loaded.append({"id": path, "image": image, "faces": faces})
        prepare_seconds += time.perf_counter() - prep_start

        if loaded:
            infer_start = time.perf_counter()
            assessed = sbi.classify_batch(loaded, threshold=threshold / 100, force_cpu=True)
            assess_seconds += time.perf_counter() - infer_start
            for item, result in zip(loaded, assessed):
                path = item["id"]
                value = result["data"].get("fakeness") if result["state"] == "ok" else None
                decision = {
                    "fake": "Face manipulation signal at or above the threshold.",
                    "real": "Face manipulation signal below the threshold.",
                }.get(result["data"].get("label"))
                if decision is None:
                    decision = ("No detected face. Image unassessed." if result["state"] == "no_faces"
                                else "Classifier unavailable for this image. Image unassessed.")
                scores[path] = {"path": path, "score": None if value is None else round(100 * value, 2),
                                "decision": decision}

    return {
        "model_name": sbi.MODEL_LABEL, "device": "cpu",
        "kernel": {"executed": False, "reason": "CPU face assessment"},
        "scores": list(scores.values()),
        "unsupported": [path for path, row in scores.items() if row["score"] is None],
        "timings_ms": {"preprocess": round(1000 * prepare_seconds, 3),
                       "inference": round(1000 * assess_seconds, 3),
                       "total": round(1000 * (time.perf_counter() - started), 3)},
        "notes": ["Scores estimate face manipulation within the model's domain. Unassessed images have no score."]
                 + (["Configure the SBI checkpoint and InsightFace face detection model for CPU assessment."]
                    if unavailable else []),
    }
