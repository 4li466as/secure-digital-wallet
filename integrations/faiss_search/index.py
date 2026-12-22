"""Persistent FAISS index for embedding-based visual similarity search.

On-disk layout (under ``data/faiss_index`` by default):
    vectors.npy   float32 (N, 512) L2-normalised embeddings (source of truth)
    meta.json     {"dim": 512, "ids": [...], "model": "..."}
    index.faiss   FAISS IndexIDMap2(IndexFlatIP) derived from the two above

The index supports add, remove, rebuild, persistence and recovery: when
``index.faiss`` is missing, unreadable or inconsistent with ``meta.json`` the
caller gets a clear warning and the index is rebuilt from the stored vectors
(or from the vault when the vectors are gone).
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from integrations import common
from integrations.faiss_search.embedder import DIMENSION, MODEL_LABEL

_LOCK = threading.RLock()


class IndexCorrupted(RuntimeError):
    """Raised when stored index files are missing or inconsistent."""


def _folder() -> Path:
    folder = Path(common.FAISS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _paths() -> tuple[Path, Path, Path]:
    folder = _folder()
    return folder / "index.faiss", folder / "vectors.npy", folder / "meta.json"


def faiss_available() -> tuple[bool, str]:
    try:
        import faiss  # noqa: F401
        return True, ""
    except Exception as exc:
        return False, f"faiss is not installed: {type(exc).__name__}: {exc}"


def _build_index(vectors: np.ndarray):
    import faiss
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(DIMENSION))
    if len(vectors):
        ids = np.arange(len(vectors), dtype=np.int64)
        index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), ids)
    return index


def _save(ids: list[str], vectors: np.ndarray, *, model: str = MODEL_LABEL) -> None:
    import faiss
    index_path, vectors_path, meta_path = _paths()
    vectors = np.ascontiguousarray(vectors, dtype=np.float32).reshape(-1, DIMENSION)
    index = _build_index(vectors)
    tmp_index = index_path.with_name("index.tmp.faiss")
    faiss.write_index(index, str(tmp_index))
    os.replace(tmp_index, index_path)
    tmp_vectors = vectors_path.with_name("vectors.tmp.npy")
    with open(tmp_vectors, "wb") as handle:
        np.save(handle, vectors)
    os.replace(tmp_vectors, vectors_path)
    meta = {"dim": DIMENSION, "ids": ids, "model": model}
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp_meta, meta_path)


def _load_store() -> tuple[list[str], np.ndarray]:
    """Load vectors + ids; raise IndexCorrupted when missing or unreadable."""
    import faiss
    index_path, vectors_path, meta_path = _paths()
    for path in (index_path, vectors_path, meta_path):
        if not path.is_file():
            raise IndexCorrupted(f"{path.name} is missing")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vectors = np.load(vectors_path)
        index = faiss.read_index(str(index_path))
    except Exception as exc:
        raise IndexCorrupted(f"index files are unreadable: {type(exc).__name__}: {exc}") from exc
    ids = list(meta.get("ids", []))
    if index.d != DIMENSION or index.ntotal != len(ids):
        raise IndexCorrupted(
            f"index holds {index.ntotal} vectors (dim {index.d}) but metadata lists {len(ids)}")
    if vectors.ndim != 2 or vectors.shape != (len(ids), DIMENSION):
        raise IndexCorrupted(
            f"vectors.npy shape {vectors.shape} does not match {len(ids)} ids")
    return ids, vectors.astype(np.float32)


def state() -> dict[str, Any]:
    ok, reason = faiss_available()
    info: dict[str, Any] = {"available": ok, "reason": reason, "model": MODEL_LABEL,
                            "dimension": DIMENSION, "indexed": 0, "corrupted": False}
    if not ok:
        return info
    index_path, vectors_path, meta_path = _paths()
    present = [path.is_file() for path in (index_path, vectors_path, meta_path)]
    if not any(present):
        info["reason"] = "index has not been built yet"
        return info
    if not all(present):
        missing = [path.name for path, exists in zip((index_path, vectors_path, meta_path), present)
                   if not exists]
        info["corrupted"] = True
        info["reason"] = "missing index files: " + ", ".join(missing)
        return info
    try:
        ids, _vectors = _load_store()
        info["indexed"] = len(ids)
    except IndexCorrupted as exc:
        info["corrupted"] = True
        info["reason"] = str(exc)
    return info


def rebuild(embedding_map: dict[str, np.ndarray], *, model: str = MODEL_LABEL) -> dict[str, Any]:
    """Replace the index with a fresh one built from ``embedding_map``."""
    ok, reason = faiss_available()
    if not ok:
        raise RuntimeError(reason)
    with _LOCK:
        ids = list(embedding_map.keys())
        vectors = (np.stack([embedding_map[i] for i in ids], axis=0) if ids
                   else np.zeros((0, DIMENSION), dtype=np.float32))
        _save(ids, vectors, model=model)
        return {"indexed": len(ids), "dimension": DIMENSION, "model": model,
                "status": "rebuilt"}


def add_image(image_id: str, vector: np.ndarray, *, model: str = MODEL_LABEL) -> dict[str, Any]:
    ok, reason = faiss_available()
    if not ok:
        raise RuntimeError(reason)
    vector = np.asarray(vector, dtype=np.float32).reshape(DIMENSION)
    with _LOCK:
        try:
            ids, vectors = _load_store()
        except IndexCorrupted:
            ids, vectors = [], np.zeros((0, DIMENSION), dtype=np.float32)
        if image_id in ids:
            vectors[ids.index(image_id)] = vector
        else:
            ids.append(image_id)
            vectors = (np.vstack([vectors, vector[None, :]]) if len(vectors)
                       else vector[None, :].astype(np.float32))
        _save(ids, vectors, model=model)
        return {"indexed": len(ids), "added": image_id}


def remove_image(image_id: str) -> dict[str, Any]:
    ok, reason = faiss_available()
    if not ok:
        raise RuntimeError(reason)
    with _LOCK:
        try:
            ids, vectors = _load_store()
        except IndexCorrupted as exc:
            raise IndexCorrupted(str(exc)) from exc
        if image_id not in ids:
            return {"indexed": len(ids), "removed": False}
        keep = [i for i, value in enumerate(ids) if value != image_id]
        ids = [ids[i] for i in keep]
        vectors = vectors[keep] if keep else np.zeros((0, DIMENSION), dtype=np.float32)
        _save(ids, vectors)
        return {"indexed": len(ids), "removed": True}


def search(vector: np.ndarray, k: int = 5, exclude_id: str | None = None) -> list[dict[str, Any]]:
    """Return up to ``k`` nearest registered images with cosine similarity scores."""
    ok, reason = faiss_available()
    if not ok:
        raise RuntimeError(reason)
    with _LOCK:
        index_path, _vectors_path, meta_path = _paths()
        if not index_path.is_file() or not meta_path.is_file():
            raise IndexCorrupted("index files are missing")
        try:
            import faiss
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise IndexCorrupted(f"index files are unreadable: {exc}") from exc
        ids = list(meta.get("ids", []))
        if index.d != DIMENSION or index.ntotal != len(ids):
            raise IndexCorrupted("index does not match its metadata")
        if index.ntotal == 0:
            return []
        query = np.asarray(vector, dtype=np.float32).reshape(1, DIMENSION)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm
        fetch = min(index.ntotal, max(k + (1 if exclude_id else 0), k))
        scores, labels = index.search(query, fetch)
        out = []
        for score, label in zip(scores[0].tolist(), labels[0].tolist()):
            if label < 0 or label >= len(ids):
                continue
            candidate = ids[label]
            if exclude_id and candidate == exclude_id:
                continue
            out.append({"image_id": candidate, "score": round(float(score), 4)})
            if len(out) >= k:
                break
        return out


def ensure_index(
    registered_ids: list[str],
    embed_fn: Callable[[str], np.ndarray],
) -> dict[str, Any]:
    """Make the persisted index match the registered images.

    Adds new images, removes deleted ones, rebuilds after corruption or when
    no index exists.  Returns a summary describing what happened.
    """
    ok, reason = faiss_available()
    if not ok:
        raise RuntimeError(reason)
    registered = list(dict.fromkeys(registered_ids))
    summary: dict[str, Any] = {"added": [], "removed": [], "rebuilt": False,
                               "initialized": False, "status": "unchanged",
                               "recovered_from_corruption": False, "warning": "",
                               "indexed": 0, "model": MODEL_LABEL}
    index_path, vectors_path, meta_path = _paths()
    first_time = not any(path.is_file()
                         for path in (index_path, vectors_path, meta_path))
    with _LOCK:
        try:
            ids, vectors = _load_store()
        except IndexCorrupted as exc:
            summary["rebuilt"] = True
            if first_time:
                # No index existed yet: normal first-time creation, not damage.
                summary["initialized"] = True
                summary["status"] = "initialized"
            else:
                summary["recovered_from_corruption"] = True
                summary["status"] = "recovered_from_corruption"
                summary["warning"] = f"index rebuilt: {exc}"
            ids, vectors = [], np.zeros((0, DIMENSION), dtype=np.float32)
        wanted = [i for i in registered]
        if set(ids) != set(wanted):
            new_ids = [i for i in wanted if i not in ids]
            removed = [i for i in ids if i not in wanted]
            keep = [idx for idx, value in enumerate(ids) if value in wanted]
            ids = [ids[idx] for idx in keep]
            vectors = vectors[keep] if keep else np.zeros((0, DIMENSION), dtype=np.float32)
            for image_id in new_ids:
                vector = np.asarray(embed_fn(image_id), dtype=np.float32).reshape(DIMENSION)
                ids.append(image_id)
                vectors = np.vstack([vectors, vector[None, :]]) if len(vectors) else vector[None, :]
                summary["added"].append(image_id)
            summary["removed"] = removed
            _save(ids, vectors)
            if not summary["recovered_from_corruption"] and not summary["initialized"]:
                summary["status"] = "updated"
        summary["indexed"] = len(ids)
        return summary
