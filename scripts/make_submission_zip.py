"""Build the submission zip (the same file you upload to Colab).

    python scripts/make_submission_zip.py

Writes SecureDigitalWallet_submission.zip in the project root.

Excludes the virtual environment, caches and the private test data (uploaded
images, database, key), so the zip holds code, docs, figures and benchmark
evidence only.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "SecureDigitalWallet_submission.zip"

SKIP_DIRS = {".venv", "__pycache__", ".git", ".freebuff", "vault", "scans", "reports", "cuda_images"}
SKIP_FILES = {"app.db", "secret.key", "auth.json", "session_secret.key",
              "cuda_results.zip",
              "PDC_Theory_Assignment_colab.zip", "SecureDigitalWallet_submission.zip"}


def keep(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in SKIP_DIRS for part in rel.parts):
        return False
    # Downloaded model weights, analysis artefacts and the FAISS index stay local.
    if rel.parts[:2] in (("data", "models"), ("data", "analysis"), ("data", "faiss_index")):
        return False
    if rel.name.startswith("CY334"):      # a different course's handouts
        return False
    return not (rel.name in SKIP_FILES or rel.suffix == ".pyc" or rel.parts[0] == ".venv")


def main() -> None:
    files = [p for p in ROOT.rglob("*") if p.is_file() and keep(p)]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(files):
            zf.write(path, path.relative_to(ROOT))
    size = OUT.stat().st_size / 1e6
    print(f"wrote {OUT.name}: {len(files)} files, {size:.1f} MB")
    print(f"path: {OUT}")


if __name__ == "__main__":
    main()
