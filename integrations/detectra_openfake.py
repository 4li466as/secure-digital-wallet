"""Optional CPU-only Detectra OpenFake checkpoint for non-commercial evaluation."""
from functools import lru_cache
import math
from pathlib import Path
import tempfile
import threading
import time

from analysis.analysis_status import OK, UNAVAILABLE, make
from integrations.ai_detector_candidates import MODELS, OnnxDetector, hash_asset
from integrations.common import MODELS_DIR

COMPONENT = "openfake_ai_detection"
MODEL = "Detectra OpenFake (INT8 ONNX)"
REPO, REVISION, ARTIFACT, _ = MODELS["openfake"]
SHA256 = "b5bd0fd699469b721b00f6a5626a2616b2b0a34283eece124d90451147ab7fc6"
THRESHOLD = 0.9861923350667744
DIRECTORY = MODELS_DIR / "detectra_openfake"
INSTALL = "Install the CC BY-NC 4.0 checkpoint with python -m integrations.detectra_openfake."
_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load(path: Path, size: int, mtime_ns: int):
    if hash_asset(path) != SHA256:
        raise ValueError("The Detectra OpenFake checkpoint failed its SHA-256 check.")
    return OnnxDetector("openfake", path.parent)


def _ready():
    path = DIRECTORY / ARTIFACT
    try:
        version = path.stat()
    except FileNotFoundError:
        raise RuntimeError(f"Detectra OpenFake is unavailable. {INSTALL}") from None
    with _LOCK:
        return _load(path, version.st_size, version.st_mtime_ns)


def status():
    try:
        _ready()
    except Exception as exc:
        return dict(available=False, model=MODEL, device="cpu", reason=str(exc))
    return dict(available=True, model=MODEL, device="cpu", reason="CC BY-NC 4.0")


def component(image):
    start = time.perf_counter()
    try:
        score, _ = _ready().predict(image)
        if isinstance(score, bool) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Detectra OpenFake returned an invalid score.")
    except Exception as exc:
        return make(COMPONENT, UNAVAILABLE, model=MODEL, device="cpu", reason=str(exc),
                    elapsed_ms=(time.perf_counter() - start) * 1000)
    return make(COMPONENT, OK, model=MODEL, device="cpu", elapsed_ms=(time.perf_counter() - start) * 1000,
                data=dict(label="fake" if score >= THRESHOLD else "real", fake_probability=score,
                          threshold=THRESHOLD, model_repo=REPO, model_revision=REVISION,
                          checkpoint_sha256=SHA256, license="CC BY-NC 4.0",
                          limitations="Raw score from a single crop. Compression and editing can change this result. "
                                      "Weights by s-gehring, CC BY-NC 4.0."))


def install():
    import requests

    target = DIRECTORY / ARTIFACT
    if target.exists():
        if hash_asset(target) != SHA256:
            raise ValueError(f"Existing checkpoint has an unexpected SHA-256 at {target}")
        return
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DIRECTORY, suffix=".download", delete=False) as stream:
        pending = Path(stream.name)
    try:
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{ARTIFACT}"
        with requests.get(url, timeout=90, stream=True) as response, pending.open("wb") as stream:
            response.raise_for_status()
            for chunk in response.iter_content(512 * 1024):
                stream.write(chunk)
        if hash_asset(pending) != SHA256:
            raise ValueError("Downloaded Detectra OpenFake checkpoint failed verification.")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    install()
    print(f"{MODEL} verified at {DIRECTORY}. Weights by s-gehring, CC BY-NC 4.0.")
