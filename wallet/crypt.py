"""Encryption at rest for stored originals (requirement 9: encrypt originals).

A Fernet key is generated once into data/secret.key. In a real deployment this
key belongs in a KMS / OS keystore, not next to the data.
"""
from __future__ import annotations

import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from .config import KEY_PATH

_CIPHER: Fernet | None = None


def _get_cipher() -> Fernet:
    global _CIPHER
    if _CIPHER is not None:
        return _CIPHER
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not KEY_PATH.exists():
        KEY_PATH.write_bytes(Fernet.generate_key())
        try:
            os.chmod(KEY_PATH, 0o600)
        except OSError:
            pass
    _CIPHER = Fernet(KEY_PATH.read_bytes().strip())
    return _CIPHER


def encrypt_bytes(data: bytes) -> bytes:
    return _get_cipher().encrypt(data)


def decrypt_bytes(data: bytes) -> bytes:
    try:
        return _get_cipher().decrypt(data)
    except InvalidToken as exc:  # pragma: no cover - only on wrong key
        raise ValueError("vault decryption failed: key does not match ciphertext") from exc


def store_encrypted(image_id: str, data: bytes, vault_dir: Path) -> Path:
    vault_dir.mkdir(parents=True, exist_ok=True)
    target = vault_dir / f"{image_id}.enc"
    target.write_bytes(encrypt_bytes(data))
    return target


def read_encrypted(path: Path) -> bytes:
    return decrypt_bytes(Path(path).read_bytes())


def write_decrypted_temp(path: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(read_encrypted(path))
    return dest
