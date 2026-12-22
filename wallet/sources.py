"""Simulated authorized candidate corpus (surface web / social / deep / dark).

No crawling and no live network access happens here. Per the assignment brief,
restricted sources are represented by authorized mock datasets; every candidate
carries a source category, a reference (URL or dataset id) and a collection time.
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .config import SOURCE_BY_KEY, SOURCES, utc_now_iso
from .hashing import load_image, sha256_bytes

DISTRACTORS_PER_SOURCE = 12


# --------------------------------------------------------------------------- utils
def _fake_ref(source: dict, rng: random.Random) -> str:
    host = rng.choice(source["hosts"])
    token = "".join(rng.choice("0123456789abcdef") for _ in range(12))
    if source["category"] in ("Deep web", "Dark web"):
        return f"dataset://{host}/item/{token}"
    return f"https://{host}/media/{token}"


def _make_exif(camera: str, model: str, software: str, stamp: str) -> bytes:
    exif = Image.Exif()
    exif[271] = camera            # Make
    exif[272] = model             # Model
    exif[305] = software          # Software
    exif[306] = stamp             # DateTime
    exif[36867] = stamp           # DateTimeOriginal
    return exif.tobytes()


def _distractor_image(seed: int, size: tuple[int, int], with_gps: bool) -> Image.Image:
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        rng.uniform(30, 200) * (xx / max(w - 1, 1))
        + rng.uniform(30, 200) * (yy / max(h - 1, 1))
    )
    noise = rng.normal(0, rng.uniform(4, 16), (h, w))
    channel = np.clip(base + noise, 0, 255).astype(np.uint8)
    arr = np.stack([
        np.clip(channel.astype(np.int16) + rng.integers(-30, 30), 0, 255),
        channel,
        np.clip(255 - channel.astype(np.int16) + rng.integers(-20, 20), 0, 255),
    ], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(img)
    for _ in range(rng.integers(3, 7)):
        x0 = int(rng.integers(0, w - 10)); y0 = int(rng.integers(0, h - 10))
        x1 = int(min(w - 1, x0 + rng.integers(20, max(21, w // 2))))
        y1 = int(min(h - 1, y0 + rng.integers(20, max(21, h // 2))))
        colour = tuple(int(c) for c in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            draw.ellipse([x0, y0, x1, y1], outline=colour, width=int(rng.integers(2, 6)))
        else:
            draw.rectangle([x0, y0, x1, y1], fill=colour)
    if with_gps:
        img.info["gps_hint"] = "simulated"
    return img


def _variant(base: Image.Image, kind: str) -> Image.Image:
    if kind == "recompress":
        return base
    if kind == "scaled":
        w, h = base.size
        return base.resize((max(64, int(w * 0.6)), max(64, int(h * 0.6))), Image.LANCZOS)
    if kind == "bright":
        arr = np.asarray(base, dtype=np.float32) * 1.10
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if kind == "crop":
        w, h = base.size
        dx, dy = int(w * 0.05), int(h * 0.05)
        return base.crop((dx, dy, w - dx, h - dy))
    if kind == "rotate":
        return base.rotate(1.5, resample=Image.BICUBIC, expand=False)
    if kind == "flip":
        return base.transpose(Image.FLIP_LEFT_RIGHT)
    return base


VARIANT_PLAN = [
    ("exact", "surface", "exact  byte-identical copy"),
    ("recompress", "social", "near   JPEG recompression"),
    ("scaled", "deep", "near   downscaled to 60%"),
    ("bright", "social", "near   brightness +10%"),
    ("crop", "surface", "near   5% border crop"),
    ("rotate", "deep", "near   1.5 degree rotation"),
    ("flip", "surface", "near   horizontal flip"),
    ("exact", "dark", "exact copy in the simulated Tor corpus"),
]


def build_corpus(
    scan_dir: Path,
    queries: list[dict[str, Any]],
    selected_keys: list[str],
    seed: int,
) -> dict[str, Any]:
    """Materialise a candidate corpus for one scan.

    queries: [{id, sha256, phash, image: PIL.Image, name}]
    Returns {candidates, unavailable, corpus_size}
    """
    cand_dir = Path(scan_dir) / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    available_keys = [k for k in selected_keys if SOURCE_BY_KEY[k]["available"]]
    unavailable = [k for k in selected_keys if not SOURCE_BY_KEY[k]["available"]]

    def add(path: Path, source_key: str, kind: str, note: str, when: str) -> None:
        source = SOURCE_BY_KEY[source_key]
        candidates.append({
            "index": len(candidates),
            "path": str(path),
            "source_key": source_key,
            "source_category": source["category"],
            "source_ref": _fake_ref(source, rng),
            "candidate_kind": kind,
            "note": note,
            "collected_at": when,
        })

    # Do not materialize private bytes when the selected sources are all unavailable.
    for q in queries if available_keys else ():
        base = q["image"]
        for n, (kind, source_key, note) in enumerate(VARIANT_PLAN):
            if source_key == "dark" and source_key not in available_keys:
                continue
            if source_key not in available_keys:
                source_key = available_keys[0]
            if kind == "exact":
                # byte-identical copy -> proves SHA-256 exact matching
                ext = q.get("ext") or ".jpg"
                out = cand_dir / f"q{q['id'][:8]}_{n}_exact{ext}"
                out.write_bytes(q["raw_bytes"])
            else:
                variant = _variant(base, kind)
                out = cand_dir / f"q{q['id'][:8]}_{n}_{kind}.jpg"
                quality = 45 if kind == "recompress" else 88
                variant.save(out, "JPEG", quality=quality)
            add(out, source_key, "query-variant", note, utc_now_iso())

    # 2) unrelated distractors spread over every available source category
    counter = 0
    for source_key in available_keys:
        for i in range(DISTRACTORS_PER_SOURCE):
            w = int(rng.randint(256, 640))
            h = int(rng.randint(256, 640))
            with_gps = (i % 9 == 0)
            img = _distractor_image(seed * 7919 + counter, (w, h), with_gps)
            out = cand_dir / f"d{counter:04d}.jpg"
            exif_bytes = b""
            if i % 5 == 0:            # some captures carry full camera metadata
                exif_bytes = _make_exif("SimCam", f"SC-{rng.randint(1000, 9999)}",
                                        "SimEditor 2.4", "2026:11:30 18:22:01")
            elif i % 5 == 2:          # some carry a phone / editor stamp only
                exif_bytes = _make_exif("SimPhone", "SIM-P40", "PhotoShopLite 1.2",
                                        "2026:11:29 07:41:55")
            try:
                img.save(out, "JPEG", quality=86, exif=exif_bytes)
            except Exception:
                img.save(out, "JPEG", quality=86)
            if with_gps:
                try:  # best-effort GPS block; absent model support -> silently skip
                    exif = Image.Exif()
                    exif[271] = "SimPhone"
                    exif[34853] = {1: "N", 2: (33.0, 41.0, 12.0),
                                   3: "E", 4: (73.0, 2.0, 51.0)}
                    img.save(out, "JPEG", quality=86, exif=exif.tobytes())
                except Exception:
                    pass
            add(out, source_key, "unrelated", f"unrelated capture #{counter}", utc_now_iso())
            counter += 1

    manifest = {
        "generated_at": utc_now_iso(),
        "selected_sources": selected_keys,
        "unavailable_sources": unavailable,
        "candidates": candidates,
    }
    (Path(scan_dir) / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return {"candidates": candidates, "unavailable": unavailable,
            "corpus_size": len(candidates)}


def source_status(selected_keys: list[str]) -> list[dict[str, Any]]:
    out = []
    for key in selected_keys:
        src = SOURCE_BY_KEY[key]
        out.append({
            "key": key,
            "category": src["category"],
            "label": src["label"],
            "available": src["available"],
            "note": src["note"],
        })
    return out


def all_source_options() -> list[dict[str, Any]]:
    return [{"key": s["key"], "label": s["label"], "category": s["category"],
             "available": s["available"], "note": s["note"]} for s in SOURCES]
