"""Shared paths, configuration and helpers for the integration adapters."""
from __future__ import annotations

import os
from pathlib import Path

from wallet.config import DATA_DIR

# Model weights and downloaded caches live under data/models (not packaged, not
# committed).  Every path can be overridden with an environment variable.
MODELS_DIR = Path(os.environ.get("WALLET_MODELS_DIR", DATA_DIR / "models"))
ANALYSIS_DIR = Path(os.environ.get("WALLET_ANALYSIS_DIR", DATA_DIR / "analysis"))
FAISS_DIR = Path(os.environ.get("WALLET_FAISS_DIR", DATA_DIR / "faiss_index"))
INSIGHTFACE_ROOT = Path(os.environ.get("INSIGHTFACE_ROOT", MODELS_DIR / "insightface"))
TORCH_CACHE_DIR = MODELS_DIR / "torch_cache"

# torchvision downloads its pretrained weights here.
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))


def sbi_weights_path() -> Path:
    return Path(os.environ.get("SBI_WEIGHTS_PATH", MODELS_DIR / "FFraw.tar"))


def catnet_weights_path() -> Path:
    return Path(os.environ.get("CATNET_WEIGHTS_PATH", MODELS_DIR / "CAT_full_v2.pth.tar"))


def insightface_root() -> Path:
    return Path(os.environ.get("INSIGHTFACE_ROOT", INSIGHTFACE_ROOT))


def ensure_integration_dirs() -> None:
    for folder in (MODELS_DIR, ANALYSIS_DIR, FAISS_DIR, TORCH_CACHE_DIR):
        Path(folder).mkdir(parents=True, exist_ok=True)
