"""Run the full analysis form against preserved images in an isolated Flask vault."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import unquote, urlsplit

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "real_world_audit"
MANIFEST = ROOT / "data" / "eval_dataset" / "manifest.json"
FLAGS = ("face", "deepfake", "localization", "forensics", "faiss",
         "reverse_image_search", "provenance", "ai_detection", "ocr")


def generator(item):
    text = f"{item['title']} {item['description']}"
    patterns = {
        "DALL-E 3": r"dall[ -]?e[ -]?3", "DALL-E 2": r"dall[ -]?e[ -]?2",
        "Midjourney": "midjourney", "Gemini": "gemini", "FLUX": r"\bflux\b",
        "Stable Diffusion": "stable diffusion", "Firefly": "firefly",
        "Leonardo": "leonardo.ai", "Ideogram": "ideogram",
        "DALL-E (version unspecified)": r"dall[ -]?e",
    }
    return next((name for name, pattern in patterns.items()
                 if re.search(pattern, text, re.I)), "unspecified")


def dataset():
    images = OUT / "images"
    images.mkdir(parents=True, exist_ok=True)
    records = []

    def add(image_id, category, source, **fields):
        target = images / f"{image_id}{source.suffix.lower()}"
        shutil.copyfile(source, target)
        with Image.open(target) as image:
            metadata = {key: bool(image.info.get(key)) for key in
                        ("xmp", "icc_profile", "comment")}
            metadata["exif"] = bool(image.getexif())
            metadata["string_metadata_keys"] = [
                key for key, value in image.info.items() if isinstance(value, str)
            ]
            dimensions = list(image.size)
        records.append(dict(id=image_id, category=category,
                            filename=target.name, original_filename=source.name,
                            dimensions=dimensions, metadata_present=metadata,
                            sha256=hashlib.sha256(target.read_bytes()).hexdigest(), **fields))

    old = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_generator = defaultdict(deque)
    for item in old:
        if item["kind"] == "ai":
            by_generator[generator(item)].append(item)
    ai = []
    while len(ai) < 30:
        for queue in by_generator.values():
            if queue and len(ai) < 30:
                ai.append(queue.popleft())
    real = [item for item in old if item["kind"] == "real"][:30]
    for category, items in (("ai", ai), ("camera", real)):
        for item in items:
            add(Path(item["file"]).stem, category,
                MANIFEST.parent / item["kind"] / item["file"],
                label="ai" if category == "ai" else "camera",
                generator=generator(item) if category == "ai" else None,
                source_page=item["source_page"], original_url=item["original_url"],
                origin_filename=unquote(Path(urlsplit(item["original_url"]).path).name),
                downloaded_url=item["download_url"], license=item["license"],
                attribution=item["artist"], source_description=item["description"],
                download_date="2026-12-18 (previous audit, per project history)",
                label_confidence="source-declared; prior audit thumbnail; editing history unknown")
            if records[-1]["sha256"] != item["sha256"]:
                raise ValueError(f"Manifest hash mismatch for {item['file']}")

    for i, path in enumerate(sorted((ROOT / "testing").iterdir()), 1):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            add(f"local_{i:02}", "user_workspace", path, label="unknown",
                label_confidence="filename and repository placement only; origin and edits unknown")
    for path in sorted((ROOT / "tests" / "fixtures" / "c2pa").glob("*.jpg")):
        add(f"c2pa_{path.stem}", "provenance_fixture", path, label="fixture")
    add("camera_portrait", "supplemental_camera",
        ROOT / "tests/fixtures/face_wikimedia_audrey_hepburn.jpg",
        label="camera", source_page="https://commons.wikimedia.org/wiki/File:AudreyKHepburn.jpg",
        label_confidence="archival publicity photograph per source; prior audit thumbnail")

    with tempfile.TemporaryDirectory(prefix="sdw-edits-") as edits:
        edits = Path(edits)
        for i in range(10):
            parent = records[30 + i]
            with Image.open(images / parent["filename"]) as loaded:
                image = loaded.convert("RGB")
            w, h = image.size
            box = (w // 2, h // 2, w // 2 + w // 4, h // 2 + h // 4)
            region = None
            donor = None
            if i in (0, 1):
                image = image.resize((w // 2, h // 2))
                edit = "50% resize"
            elif i in (2, 3):
                image = image.crop((w // 5, h // 5, 4 * w // 5, 4 * h // 5))
                edit = "central crop"
            elif i in (4, 5):
                edit = "JPEG recompression at quality 28"
            elif i in (6, 7):
                image.paste(image.crop((0, 0, w // 4, h // 4)), box[:2])
                region = box
                edit = "within-image copy-move"
            else:
                donor = records[31 + i]
                with Image.open(images / donor["filename"]) as other:
                    patch = other.convert("RGB").resize((w // 4, h // 4))
                image.paste(patch, box[:2])
                region = box
                edit = "cross-image splice"
            path = edits / f"{parent['id']}.jpg"
            image.save(path, quality=28 if i in (4, 5) else 91)
            add(f"edit_{i+1:02}", "controlled_edit", path, label="edited_camera",
                parent=parent["id"], source_page=parent["source_page"], edit=edit,
                donor=donor["id"] if donor else None, region_xyxy=region,
                label_confidence="known local transform; camera-source label inherited")

        card = Image.new("RGB", (620, 270), "#f6f5ee")
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 42)
        ImageDraw.Draw(card).text((45, 100), "AUDIT TEST 426", font=font, fill="#171717")
        path = edits / "text_card.png"
        card.save(path)
        add("ocr_card", "ocr_control", path, label="fixture", expected_text="AUDIT TEST 426")
    (OUT / "dataset.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def run():
    sys.path.insert(0, str(ROOT))
    extra_manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    records = json.loads(extra_manifest.read_text(encoding="utf-8")) if extra_manifest else dataset()
    os.environ["WALLET_MODELS_DIR"] = str(ROOT / "data" / "models")
    os.environ["WALLET_DATA_DIR"] = tempfile.mkdtemp(prefix="sdw-real-world-")
    os.environ["WALLET_ANALYSIS_DIR"] = str(Path(os.environ["WALLET_DATA_DIR"]) / "analysis")
    os.environ["WALLET_FAISS_DIR"] = str(Path(os.environ["WALLET_DATA_DIR"]) / "faiss")
    for key in ("WALLET_PASSWORD", "WALLET_SECRET_KEY", "WALLET_COOKIE_SECURE"):
        os.environ.pop(key, None)
    import torch
    torch.set_num_threads(4)
    from app import app
    from analysis.analysis_results import load_result
    from wallet.db import connect

    client = app.test_client()
    password = secrets.token_urlsafe(20)
    client.post("/setup", data={"password": password, "confirm": password})
    saved = OUT / "results"
    saved.mkdir(exist_ok=True)
    image_ids = {}
    for record in records:
        path = OUT / "images" / record["filename"]
        response = client.post("/upload", data={"image": (io.BytesIO(path.read_bytes()), path.name)})
        with connect() as conn:
            row = conn.execute("SELECT id, phash FROM images WHERE sha256=?", (record["sha256"],)).fetchone()
        if response.status_code != 302 or row is None:
            raise RuntimeError(f"Upload failed for {record['id']}")
        record["phash"] = row["phash"]
        image_ids[record["id"]] = row["id"]

    form = {f"enable_{flag}": "on" for flag in FLAGS}
    for record in records:
        image_id = image_ids[record["id"]]
        started = time.perf_counter()
        response = client.post(f"/analysis/{image_id}/run", data=form)
        with connect() as conn:
            result = load_result(conn, image_id)
        if response.status_code != 302 or not result:
            raise RuntimeError(f"Analysis failed for {record['id']}")
        elapsed = round(time.perf_counter() - started, 3)
        components = {c["name"]: c for c in result["components"]}
        record["c2pa_present"] = components["provenance"].get("data", {}).get("c2pa", {}).get("present")
        record["analysis_seconds"] = elapsed
        record["test_state"] = result["overall"]
        evidence = dict(dataset=record, analysis=result)
        (saved / f"{record['id']}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(record["id"], elapsed, " ".join(f"{name}={c['state']}" for name, c in components.items()), flush=True)
    manifest = extra_manifest or OUT / "dataset.json"
    manifest.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
