"""Install the same pinned assets that were used for CPU validation."""
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import hf_hub_download

from .detector import ASSETS, MODEL_REPO, MODEL_REVISION, model_directory, sha256_file


def main():
    directory = model_directory()
    for name, expected in ASSETS.items():
        target = directory / name
        if target.exists():
            if sha256_file(target) != expected:
                raise RuntimeError(f"Existing asset has different bytes: {target}. "
                                   "Use a clean COMMUNITY_FORENSICS_DIR for the evaluated checkpoint.")
            continue
        source = Path(hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION))
        if sha256_file(source) != expected:
            raise RuntimeError(f"Downloaded file checksum differs: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as stream:
            pending = Path(stream.name)
        try:
            shutil.copyfile(source, pending)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    print(f"CommunityForensics CPU assets ready in {directory}")


if __name__ == "__main__":
    main()
