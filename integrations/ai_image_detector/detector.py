"""General AI-generated image detector.

Upstream model: WisconsinAIVision/UniversalFakeDetect (MIT, CVPR 2023)
"Towards Universal Fake Image Detectors that Generalize Across Generative
Models" (Ojha, Li, Lee).  Architecture: a frozen CLIP ViT-L/14 backbone
(OpenAI) followed by a single linear probe (``fc_weights.pth``) trained to
separate real from fake images.  The linear probe is the genuine 4 KB
checkpoint shipped by the upstream repository; the CLIP backbone is loaded
from Hugging Face (``openai/clip-vit-large-patch14``) using ``transformers``,
because the original OpenAI ``clip`` package depends on ``torch.jit.load``,
which is unavailable in the installed torch build.

The detector does not require a human face and returns a probability in [0, 1]
that the image is AI-generated.  It is a research model with known
generalization limits (see ``LIMITATIONS``) and is never presented as proof.
"""
from __future__ import annotations

import hashlib
import io
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from analysis.analysis_status import OK, UNAVAILABLE, make
from integrations import common

MODEL_LABEL = "UniversalFakeDetect - CLIP ViT-L/14 linear probe"
WEIGHTS_ENV = "UFD_WEIGHTS_PATH"
DEFAULT_WEIGHTS = common.MODELS_DIR / "universalfakedetect" / "fc_weights.pth"
LIMITATIONS = (
    "UniversalFakeDetect is a linear probe on frozen CLIP features trained on "
    "ProGAN fakes. It can miss modern generators and can flag unusual real "
    "photographs; a score is an indication, not proof of AI origin."
)

_LOCK = threading.Lock()
_MODEL = None  # (clip_model, processor, linear_weight, linear_bias, device)
_MODEL_KEY = ""
_MODEL_ERROR = ""


def default_weights_path() -> Path:
    import os
    return Path(os.environ.get(WEIGHTS_ENV, str(DEFAULT_WEIGHTS)))


def dependency_status() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        from transformers import CLIPModel, CLIPProcessor  # noqa: F401
    except Exception as exc:
        return False, f"torch / transformers not importable: {type(exc).__name__}: {exc}"
    return True, ""


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_model(path: Path):
    global _MODEL, _MODEL_KEY, _MODEL_ERROR
    key = str(Path(path).resolve())
    with _LOCK:
        if _MODEL is not None and _MODEL_KEY == key:
            return _MODEL, ""
        if _MODEL_ERROR and _MODEL_KEY == key:
            return None, _MODEL_ERROR
        ok, reason = dependency_status()
        if not ok:
            _MODEL_KEY, _MODEL_ERROR = key, reason
            return None, reason
        if not Path(path).is_file():
            err = f"UniversalFakeDetect weights not found at {path}."
            _MODEL_KEY, _MODEL_ERROR = key, err
            return None, err
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
            processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
            checkpoint_bytes = Path(path).read_bytes()
            checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
            weight = checkpoint["weight"] if isinstance(checkpoint, dict) and "weight" in checkpoint else checkpoint
            bias = checkpoint.get("bias") if isinstance(checkpoint, dict) else None
            device = _device()
            clip_model.to(device)
            clip_model.eval()
            clip_model._vault_head_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
            w = weight.detach().to(device).float()
            b = (bias.detach().to(device).float() if bias is not None
                 else __import__("torch").zeros(1, device=device))
            _MODEL = (clip_model, processor, w, b, device)
            _MODEL_KEY, _MODEL_ERROR = key, ""
            return _MODEL, ""
        except Exception as exc:
            _MODEL, _MODEL_KEY = None, key
            _MODEL_ERROR = f"UniversalFakeDetect could not be loaded ({type(exc).__name__}: {exc})"
            return None, _MODEL_ERROR


def status(weights_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(weights_path) if weights_path else default_weights_path()
    ok, reason = dependency_status()
    if not ok:
        return {"available": False, "model": MODEL_LABEL, "device": "", "reason": reason,
                "weights": str(path)}
    if not path.is_file():
        return {"available": False, "model": MODEL_LABEL, "device": "", "reason": reason or
                f"UniversalFakeDetect weights not found at {path}.", "weights": str(path)}
    model, error = _load_model(path)
    if model is None:
        return {"available": False, "model": MODEL_LABEL, "device": "", "reason": error,
                "weights": str(path)}
    return {"available": True, "model": MODEL_LABEL, "device": model[4], "reason": "",
            "weights": str(path)}


def detect(image: Image.Image, *, weights_path: Path | str | None = None) -> dict[str, Any]:
    """Run the detector on a PIL image.  Returns a dict (not a component)."""
    st = status(weights_path)
    if not st["available"]:
        raise RuntimeError(st["reason"])
    loaded, _ = _load_model(Path(weights_path) if weights_path else default_weights_path())
    clip_model, processor, w, b, device = loaded
    import torch
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    with torch.no_grad():
        output = clip_model.get_image_features(pixel_values=pixel_values)
        features = output.pooler_output if hasattr(output, "pooler_output") else output
        # The upstream probe (models/clip_models.py) applies the linear layer to
        # the raw projected CLIP features from encode_image(); it does not
        # L2-normalise them. Normalising here changed the logits (for example
        # -10.7 raw vs -1.1 normalised on the DALL-E test image), so keep the
        # upstream maths. The decision threshold stays 0.5.
        logit = (features @ w.view(-1) + b.view(-1)).item()
        prob = 1.0 / (1.0 + __import__("math").exp(-logit))
    label = "fake" if prob >= 0.5 else "real"
    confidence = prob if label == "fake" else 1.0 - prob
    return {
        "label": label,
        "fake_probability": round(float(prob), 4),
        "real_probability": round(float(1.0 - prob), 4),
        "confidence": round(float(confidence), 4),
        "threshold": 0.5,
        "device": device,
        "model": MODEL_LABEL,
        "model_repo": "WisconsinAIVision/UniversalFakeDetect",
        "checkpoint_sha256": clip_model._vault_head_sha256,
        "backbone": "openai/clip-vit-large-patch14",
        "limitations": LIMITATIONS,
    }


def component(image: Image.Image, *, weights_path: Path | str | None = None,
              raw_bytes: bytes | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    st = status(weights_path)
    if not st["available"]:
        return make("ai_generated_detection", UNAVAILABLE, model=MODEL_LABEL,
                    reason=st["reason"])
    try:
        result = detect(image, weights_path=weights_path)
    except Exception as exc:
        return make("ai_generated_detection", UNAVAILABLE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device=st["device"],
                    reason=f"{type(exc).__name__}: {exc}")
    return make("ai_generated_detection", OK,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                model=MODEL_LABEL, device=result["device"],
                data=result)
