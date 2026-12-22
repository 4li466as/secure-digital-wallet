"""Collect a separate, source-labelled CPU detector test cohort."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import fetch_ai_detection_test_set as previous
from wallet.hashing import phash64

OUT = ROOT / "docs/ai_detection_improvement"
OUTPUT = OUT / "images"
OLD = previous.OUT


def get_rows(dataset, config, split, offset):
    for attempt in range(2):
        try:
            return previous.rows("rows", dataset, config, split, offset=offset, length=100)
        except requests.RequestException as exc:
            if attempt:
                print(f"Unavailable block {dataset}/{config}/{split}/{offset}: {type(exc).__name__}", flush=True)
            else:
                time.sleep(1)
    return []


def fake_group(model):
    text = (model or "").lower()
    for key, name in (
        ("midjourney", "Midjourney"), ("stable-diffusion", "Stable Diffusion"),
        ("sdxl", "Stable Diffusion"), ("dall", "DALL·E"), ("gpt-image", "GPT Image"),
        ("nano-banana", "Gemini"), ("flux", "FLUX"), ("firefly", "Adobe Firefly"),
        ("ideogram", "Ideogram"), ("recraft", "Recraft"), ("z-image", "Z-Image"),
    ):
        if key in text:
            return name
    return None


def normalized_prompt(text):
    return " ".join((text or "").casefold().split())


def collect_openfake(records, source_rows, split):
    for entry in source_rows:
        row = entry["row"]
        model = row.get("model")
        label = "camera" if row["label"] == "real" else "ai"
        group = fake_group(model) if label == "ai" else "Camera photographs"
        image = row.get("image") or {}
        url = image.get("src", "")
        if not group or previous.OPENFAKE_REV not in url:
            continue
        if label == "camera" and model != "docci":
            continue
        records[group].append(dict(dataset=previous.OPENFAKE, dataset_split=split,
                                   dataset_revision=previous.OPENFAKE_REV, id=row["row_id"],
                                   source_index=entry["row_idx"], label=label, generator=group,
                                   source_model=model, original_sha256=row.get("image_sha256"),
                                   prompt=normalized_prompt(row.get("prompt")), url=url,
                                   license="CC BY-NC 4.0 (OpenFake release)"))


def collect_vist(records, source_rows, excluded_styles):
    models = {"Firefly Image 4 Ultra": "Adobe Firefly", "GPT Image 1": "GPT Image",
              "Gemini 2.5 Flash Image": "Gemini", "FLUX.1 Kontext [max]": "FLUX"}
    seen = set()
    for entry in source_rows:
        row = entry["row"]
        if row["style"] in excluded_styles:
            continue
        for side in ("a", "b"):
            model = row[f"system_{side}"]
            path = row[f"system_{side}_image"]
            if model not in models or path in seen:
                continue
            seen.add(path)
            group = models[model]
            records[group].append(dict(dataset=previous.VIST, dataset_split="test",
                                       dataset_revision=previous.VIST_REV, id=path,
                                       label="ai", generator=group, source_model=model, style=row["style"],
                                       prompt=normalized_prompt(row["prompt"]), license="MIT (VIST release)",
                                       url=f"https://huggingface.co/datasets/{previous.VIST}/resolve/{previous.VIST_REV}/{path}"))


def fetch(record):
    try:
        response = requests.get(record["url"], timeout=30)
        response.raise_for_status()
        raw = response.content
        with Image.open(io.BytesIO(raw)) as im:
            result = dict(format=im.format, dimensions=list(im.size), phash=phash64(im))
        return dict(record, **result, sha256=hashlib.sha256(raw).hexdigest(), raw=raw)
    except (requests.RequestException, OSError, Image.DecompressionBombError) as exc:
        print(f"Unavailable image {record['id']}: {type(exc).__name__}", flush=True)
        return None


def previous_images():
    historical = json.loads((previous.AUDIT / "dataset.json").read_text(encoding="utf-8"))
    validation = [dict(r, path=f"docs/real_world_audit/images/{r['filename']}")
                  for r in historical if r["category"] in ("ai", "camera")]
    old_test = json.loads((OLD / "test_manifest.json").read_text(encoding="utf-8"))
    references = validation + old_test
    original = ROOT / "data/eval_dataset"
    for row in json.loads((original / "manifest.json").read_text(encoding="utf-8")):
        references.append(dict(row, path=(original / row["kind"] / row["file"]).relative_to(ROOT).as_posix()))
    seen, fingerprints = set(), []
    for record in references:
        if record["sha256"] in seen:
            continue
        seen.add(record["sha256"])
        with Image.open(ROOT / record["path"]) as im:
            fingerprints.append(phash64(im))
    return old_test, seen, fingerprints


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    old_test, seen, fingerprints = previous_images()
    prompts = {normalized_prompt(r["prompt"]) for r in old_test if r.get("prompt")}
    styles = {r["style"] for r in old_test if "style" in r}
    records = defaultdict(list)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for dataset, config, split, offsets in [
            (previous.OPENFAKE, "core", "test", range(0, 1000, 100)),
            (previous.OPENFAKE, "core", "validation", range(0, 500, 100)),
            (previous.VIST, "default", "test", range(0, 1200, 100)),
        ]:
            blocks = pool.map(get_rows, [dataset] * len(offsets), [config] * len(offsets),
                              [split] * len(offsets), offsets)
            for block in blocks:
                if dataset == previous.OPENFAKE:
                    collect_openfake(records, block, split)
                else:
                    collect_vist(records, block, styles)
        print("Source candidates", {k: len(v) for k, v in records.items()}, flush=True)
        limits = {"Camera photographs": 100, "DALL·E": 12, "GPT Image": 17, "Gemini": 17,
                  "Midjourney": 17, "Stable Diffusion": 17, "FLUX": 17, "Adobe Firefly": 17,
                  "Ideogram": 8, "Recraft": 8, "Z-Image": 8}
        accepted = []
        groups = Counter()
        for group, limit in limits.items():
            queue = [r for r in records[group] if not r["prompt"] or r["prompt"] not in prompts]
            for offset in range(0, len(queue), 12):
                if groups[group] >= limit:
                    break
                for row in pool.map(fetch, queue[offset:offset + 12]):
                    if row is None or groups[group] >= limit:
                        continue
                    if row["sha256"] in seen or row.get("original_sha256") in seen:
                        continue
                    if (row["prompt"] and row["prompt"] in prompts
                            or any((row["phash"] ^ p).bit_count() <= 4 for p in fingerprints)):
                        continue
                    if row["format"] not in ("JPEG", "PNG", "WEBP"):
                        continue
                    suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[row["format"]]
                    target = OUTPUT / f"final_{len(accepted)+1:03d}{suffix}"
                    target.write_bytes(row.pop("raw"))
                    row["path"] = target.relative_to(ROOT).as_posix()
                    row["source_id"], row["id"] = row["id"], target.stem
                    accepted.append(row)
                    groups[group] += 1
                    seen.add(row["sha256"])
                    if row.get("original_sha256"):
                        seen.add(row["original_sha256"])
                    if row["prompt"]:
                        prompts.add(row["prompt"])
                    fingerprints.append(row["phash"])
            print(group, groups[group], flush=True)
    (OUT / "final_manifest.json").write_text(json.dumps(accepted, indent=2), encoding="utf-8")
    print("Final cohort", dict(groups), Counter(r["label"] for r in accepted), flush=True)


def add_firefly():
    """Fill the Firefly quota without repeating source prompts across splits."""
    manifest = OUT / "final_manifest.json"
    accepted = json.loads(manifest.read_text(encoding="utf-8"))
    old, seen, fingerprints = previous_images()
    styles = {row["style"] for row in old if "style" in row}
    prompts = {normalized_prompt(row["prompt"]) for row in old if row.get("prompt")}
    for row in accepted:
        seen.add(row["sha256"])
        fingerprints.append(row["phash"])
        if row["generator"] == "Adobe Firefly" and row.get("prompt"):
            prompts.add(row["prompt"])
    existing = sum(r["generator"] == "Adobe Firefly" for r in accepted)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for offset in (0, 100, 200, 300, 400, 500, 600, 1000, 1800, 3500):
            if existing >= 15:
                break
            candidates = defaultdict(list)
            collect_vist(candidates, get_rows(previous.VIST, "default", "test", offset), styles)
            new = [r for r in candidates["Adobe Firefly"] if r["prompt"] not in prompts]
            for row in pool.map(fetch, new):
                if row is None or existing >= 15:
                    continue
                if (row["sha256"] in seen or row["prompt"] in prompts
                        or any((row["phash"] ^ p).bit_count() <= 4 for p in fingerprints)):
                    continue
                suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(row["format"])
                if not suffix:
                    continue
                target = OUTPUT / f"final_{len(accepted)+1:03d}{suffix}"
                target.write_bytes(row.pop("raw"))
                row["path"] = target.relative_to(ROOT).as_posix()
                row["source_id"], row["id"] = row["id"], target.stem
                accepted.append(row)
                existing += 1
                fingerprints.append(row["phash"])
                seen.add(row["sha256"])
                prompts.add(row["prompt"])
            print("Firefly", existing, "after VIST block", offset, flush=True)
    manifest.write_text(json.dumps(accepted, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--add-firefly"]:
        add_firefly()
    else:
        main()
