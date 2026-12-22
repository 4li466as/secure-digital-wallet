"""CPU inference for the evaluated CommunityForensics FP32 ONNX release."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import threading
import time

from PIL import Image

from analysis.analysis_status import OK, UNAVAILABLE, make
from integrations import common

COMPONENT_NAME = "community_ai_detection"
MODEL_LABEL = "CommunityForensics DeepfakeDet-ViT (FP32 ONNX)"
MODEL_REPO = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
MODEL_REVISION = "ac6ee457bea904a373065754107451793b56db00"
ASSETS = {
    "onnx/model.onnx": "a42c7d740fbb345ba9a26d469b22f301d73089ce3c6da993877ed2b6965a8ba1",
    "preprocessor_config.json": "d5e70eaba99880a52978157cf4e6ee71502fed9479dd7b659854107e131ee8f6",
}
THRESHOLD = 0.5
LIMITATIONS = (
    "The score is an uncalibrated model output. The detector can miss generated images "
    "and can flag genuine photos. Treat it as a lead for review."
)
_LOAD_LOCK = threading.Lock()


def model_directory() -> Path:
    return Path(os.environ.get("COMMUNITY_FORENSICS_DIR", common.MODELS_DIR / "community_forensics"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _load(directory: Path, file_versions: tuple[tuple[int, int], ...]):
    import onnxruntime as ort
    from transformers import CLIPImageProcessor

    for name, expected in ASSETS.items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"{name} differs from the evaluated checkpoint release")
    processor = CLIPImageProcessor.from_pretrained(directory, local_files_only=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(directory / "onnx/model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return processor, session


def _ready():
    directory = model_directory().resolve()
    try:
        versions = tuple((stat.st_mtime_ns, stat.st_size)
                         for stat in ((directory / name).stat() for name in ASSETS))
    except FileNotFoundError:
        raise RuntimeError("CommunityForensics weights are unavailable. "
                           "Install the evaluated CPU model with python -m integrations.community_forensics.install.") from None
    with _LOAD_LOCK:
        return _load(directory, versions)


def status() -> dict:
    try:
        _ready()
    except Exception as exc:
        return dict(available=False, model=MODEL_LABEL, device="cpu", reason=str(exc))
    return dict(available=True, model=MODEL_LABEL, device="cpu", reason="")


def detect(image: Image.Image) -> dict:
    processor, session = _ready()
    pixels = processor(image.convert("RGB"), return_tensors="np")["pixel_values"]
    output = session.run(None, {"pixel_values": pixels})[0]
    if output.shape != (1, 1) or not math.isfinite(logit := float(output[0, 0])):
        raise ValueError("CommunityForensics did not return one finite logit")
    score = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
    return dict(label="fake" if score >= THRESHOLD else "real", fake_probability=score,
                threshold=THRESHOLD, model=MODEL_LABEL, device="cpu", limitations=LIMITATIONS,
                model_repo=MODEL_REPO, model_revision=MODEL_REVISION, checkpoint_sha256=ASSETS["onnx/model.onnx"])


def component(image: Image.Image) -> dict:
    started = time.perf_counter()
    try:
        data = detect(image)
    except Exception as exc:
        return make(COMPONENT_NAME, UNAVAILABLE, model=MODEL_LABEL, device="cpu", reason=str(exc),
                    elapsed_ms=(time.perf_counter() - started) * 1000)
    return make(COMPONENT_NAME, OK, model=MODEL_LABEL, device="cpu", data=data,
                elapsed_ms=(time.perf_counter() - started) * 1000)
