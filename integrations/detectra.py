"""Independently report Detectra v3 with its validation-locked alert threshold."""
from functools import lru_cache
import threading
import time

from analysis.analysis_status import OK, UNAVAILABLE, make
from integrations.ai_detector_candidates import MODELS, OnnxDetector, hash_asset
from integrations.common import MODELS_DIR

COMPONENT = "detectra_ai_detection"
MODEL = "Detectra v3 (FP16 ONNX)"
REPO, REVISION, ARTIFACT, _ = MODELS["detectra"]
SHA256 = "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"
THRESHOLD = 0.90030204195222
DIRECTORY = MODELS_DIR / "detectra"
_LOAD_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load(path, size, mtime_ns):
    if hash_asset(path) != SHA256:
        raise ValueError("Detectra artifact differs from the evaluated release.")
    return OnnxDetector("detectra", path.parent)


def _ready():
    path = DIRECTORY / ARTIFACT
    try:
        version = path.stat()
    except FileNotFoundError:
        raise RuntimeError("Detectra weights are unavailable. Install with python -m integrations.detectra.") from None
    with _LOAD_LOCK:
        return _load(path, version.st_size, version.st_mtime_ns)


def status():
    try:
        _ready()
    except Exception as exc:
        return dict(available=False, model=MODEL, device="cpu", reason=str(exc))
    return dict(available=True, model=MODEL, device="cpu", reason="")


def component(image):
    start = time.perf_counter()
    try:
        score, _ = _ready().predict(image)
    except Exception as exc:
        return make(COMPONENT, UNAVAILABLE, model=MODEL, device="cpu", reason=str(exc),
                    elapsed_ms=(time.perf_counter() - start) * 1000)
    return make(COMPONENT, OK, model=MODEL, device="cpu", elapsed_ms=(time.perf_counter() - start) * 1000,
                data=dict(label="fake" if score >= THRESHOLD else "real", fake_probability=score,
                          threshold=THRESHOLD, model_repo=REPO, model_revision=REVISION, checkpoint_sha256=SHA256,
                          limitations="Raw model score. The independent detector can miss generated images and can falsely flag photos."))


def install():
    from pathlib import Path
    import shutil
    import tempfile

    from huggingface_hub import hf_hub_download

    source = Path(hf_hub_download(REPO, ARTIFACT, revision=REVISION))
    if hash_asset(source) != SHA256:
        raise ValueError("Downloaded Detectra checkpoint has an unexpected SHA-256.")
    target = DIRECTORY / ARTIFACT
    if target.is_file():
        if hash_asset(target) != SHA256:
            raise ValueError(f"Existing Detectra checkpoint does not match: {target}")
        return
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DIRECTORY, suffix=".download", delete=False) as stream:
        pending = Path(stream.name)
    try:
        shutil.copyfile(source, pending)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Detectra CPU checkpoint installed at {target}")


if __name__ == "__main__":
    install()
