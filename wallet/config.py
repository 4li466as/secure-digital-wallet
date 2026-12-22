"""Central configuration for SecureDigitalWallet (CS426 Assignment 3)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- storage paths
DATA_DIR = Path(os.environ.get("WALLET_DATA_DIR", BASE_DIR / "data"))
VAULT_DIR = DATA_DIR / "vault"            # Fernet-encrypted originals
SCAN_DIR = DATA_DIR / "scans"             # per-scan working + candidate copies
REPORT_DIR = DATA_DIR / "reports"         # downloadable evidence packages
CORPUS_DIR = DATA_DIR / "corpus"          # cached synthetic distractor images
DB_PATH = DATA_DIR / "app.db"
KEY_PATH = DATA_DIR / "secret.key"

# ------------------------------------------------------------------- uploads
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
ALLOWED_MIME = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}

# ------------------------------------------------------------- matching rules
# 64-bit perceptual hash: similarity = 100 * (1 - hamming/64)
SIMILARITY_THRESHOLD = 60.0   # project rule, NOT a validated identity match
PHASH_BITS = 64

# ------------------------------------------- deepfake classifier configuration
# Configurable classification threshold shown in the UI (0-100 %).
DEEPFAKE_THRESHOLD = float(os.environ.get("DEEPFAKE_THRESHOLD", "50"))
# Optional pretrained torch checkpoint; absent -> documented spectral baseline.
DEEPFAKE_MODEL_PATH = os.environ.get("DEEPFAKE_MODEL_PATH", "")
DEEPFAKE_ARCH = os.environ.get("DEEPFAKE_ARCH", "resnet18")
CUDA_PREPROCESS_SIZE = 224

# ------------------------------------------------ simulated authorized sources
# Every source below is a mock/authorized dataset. No live crawling is performed.
SOURCES = [
    {
        "key": "surface",
        "category": "Surface web",
        "label": "Surface web (public sites)",
        "hosts": ["sim-surface.newsportal.example", "sim-surface.bloghost.example",
                  "sim-surface.classifieds.example"],
        "available": True,
        "note": "Simulated public-page captures.",
    },
    {
        "key": "social",
        "category": "Social media",
        "label": "Social media (approved APIs / datasets)",
        "hosts": ["sim-social.photoapi.example", "sim-social.reels.example"],
        "available": True,
        "note": "Synthetic posts standing in for approved API exports.",
    },
    {
        "key": "deep",
        "category": "Deep web",
        "label": "Deep web (authorized repositories)",
        "hosts": ["sim-deep.leakrepo.example", "sim-deep.takedownapi.example"],
        "available": True,
        "note": "Simulated non-indexed repository extracts.",
    },
    {
        "key": "dark",
        "category": "Dark web",
        "label": "Dark web (simulated Tor corpus)",
        "hosts": ["sim-dark.tor-fixtures.example"],
        "available": True,
        "note": "Local simulated Tor records generated from the selected demonstration images.",
    },
    {
        "key": "dark_feed",
        "category": "Dark web",
        "label": "Dark web (external threat-intelligence feed)",
        "hosts": [],
        "available": False,
        "note": "No approved external feed has been configured.",
    },
]

SOURCE_BY_KEY = {s["key"]: s for s in SOURCES}


def ensure_dirs() -> None:
    for path in (DATA_DIR, VAULT_DIR, SCAN_DIR, REPORT_DIR, CORPUS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
