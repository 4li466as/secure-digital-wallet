"""Materialize the disjoint detector test cohort from public labelled sources."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs/real_world_audit"
OUT = AUDIT / "ai_model_evaluation"
VIEWER = "https://datasets-server.huggingface.co"
VIST = "toloka/vist"
VIST_REV = "138b2166cccd71f8a5d93ce886d3e40815b16f1b"
OPENFAKE = "ComplexDataLab/OpenFake"
OPENFAKE_REV = "d55c35d7425ae688a161c5026000352e0e91d331"


def rows(endpoint, dataset, config, split, **kwargs):
    response = requests.get(f"{VIEWER}/{endpoint}", params={
        "dataset": dataset, "config": config, "split": split, **kwargs,
    }, timeout=60)
    response.raise_for_status()
    return response.json()["rows"]


def vist_records():
    groups = {
        "Firefly Image 4 Ultra": "Adobe Firefly",
        "Gemini 2.5 Flash Image": "Gemini",
        "GPT Image 1": "ChatGPT / GPT Image",
        "FLUX.1 Kontext [max]": "FLUX",
    }
    picked = {model: [] for model in groups}
    for offset in (0, 100, 200, 300, 400):
        for item in rows("rows", VIST, "default", "test", offset=offset, length=100):
            row = item["row"]
            for side in ("a", "b"):
                model = row[f"system_{side}"]
                if model not in picked or len(picked[model]) == 4:
                    continue
                record = (row["style"], row[f"system_{side}_image"], row["prompt"])
                if any(record[0] == earlier[0] for earlier in picked[model]):
                    continue
                picked[model].append(record)
        if all(len(group) == 4 for group in picked.values()):
            break
    for model, records in picked.items():
        for style, path, prompt in records:
            yield dict(label="ai", generator=groups[model], model_source_label=model, style=style,
                       dataset=VIST, dataset_revision=VIST_REV, source_item=path, prompt=prompt,
                       license="MIT (dataset card)", url=f"https://huggingface.co/datasets/{VIST}/resolve/{VIST_REV}/{path}")


def openfake_records(split, model, label, count):
    fixed_rows = {"midjourney-7": (41, 53, 67, 69), "stable-diffusion-xl-base-1.0": (47, 130, 173, 217)}
    if model:
        source_rows = [item for index in fixed_rows[model]
                       for item in rows("rows", OPENFAKE, "core", split, offset=index, length=1)]
    else:
        source_rows = rows("filter", OPENFAKE, "core", split, where='"label" = \'real\'', length=count)
    for item in source_rows:
        row = item["row"]
        if model and row["model"] != model:
            raise ValueError(f"Unexpected generator on OpenFake row {item['row_idx']}")
        url = row["image"]["src"]
        if f"/{OPENFAKE_REV}/" not in url:
            raise ValueError("The OpenFake dataset viewer revision changed")
        yield dict(label=label, generator={
            "midjourney-7": "Midjourney", "stable-diffusion-xl-base-1.0": "Stable Diffusion",
            "dall-e-3": "DALL·E",
        }.get(model), model_source_label=model or None, dataset=OPENFAKE,
                   dataset_revision=OPENFAKE_REV, dataset_split=split, source_item=row["row_id"],
                   dataset_source_sha256=row["image_sha256"], license="CC BY-NC 4.0 (dataset card)", url=url)


def dalle_records():
    repo = "kashirhanif/gpt-gemini-fake-2947"
    revision = "608606b9f38598e643019421d64fd20bdc74007a"
    for item in rows("rows", repo, "default", "train", offset=0, length=4):
        row = item["row"]
        url = row["image"]["src"]
        if row["label"] != 0 or f"/{revision}/samples/chatgpt/" not in url:
            raise ValueError("The DALL-E test source changed")
        yield dict(label="ai", generator="DALL·E", model_source_label="ChatGPT (DALL-E 3)",
                   dataset=repo, dataset_revision=revision, source_item=item["row_idx"],
                   license="No explicit dataset license listed; retained for local evaluation", url=url)


def save(item):
    index, record = item
    response = requests.get(record["url"], timeout=45)
    response.raise_for_status()
    raw = response.content
    with Image.open(io.BytesIO(raw)) as image:
        image.verify()
        suffix = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[image.format]
    filename = f"test_{index:03d}.{suffix}"
    target = OUT / "test_images" / filename
    target.write_bytes(raw)
    return dict(record, id=target.stem, path=target.relative_to(ROOT).as_posix(),
                retrieved_utc=datetime.now(timezone.utc).date().isoformat(),
                sha256=hashlib.sha256(raw).hexdigest())


def main():
    (OUT / "test_images").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = [pool.submit(lambda: list(vist_records())), pool.submit(lambda: list(dalle_records()))]
        for args in [
            ("test", "midjourney-7", "ai", 4),
            ("validation", "stable-diffusion-xl-base-1.0", "ai", 4),
            ("test", None, "camera", 19),
        ]:
            pending.append(pool.submit(lambda values: list(openfake_records(*values)), args))
        selected = []
        for future in pending:
            try:
                selected.extend(future.result())
            except requests.RequestException as exc:
                print(f"Source unavailable: {type(exc).__name__}", flush=True)
        downloads = [pool.submit(save, item) for item in enumerate(selected, 1)]
        records = []
        for download in downloads:
            try:
                records.append(download.result())
            except (requests.RequestException, OSError, KeyError) as exc:
                print(f"Image unavailable: {type(exc).__name__}", flush=True)

    for record in json.loads((AUDIT / "supplemental_dataset.json").read_text(encoding="utf-8")):
        if record["category"] in {"fresh_ai", "social_flickr"}:
            records.append(dict(record, path=f"docs/real_world_audit/images/{record['filename']}",
                                generator="ChatGPT / GPT Image" if record["category"] == "fresh_ai" else None))
    occupied = {r["sha256"] for r in json.loads((AUDIT / "dataset.json").read_text(encoding="utf-8"))}
    disjoint = []
    for record in records:
        if record["sha256"] not in occupied:
            disjoint.append(record)
            occupied.add(record["sha256"])
    (OUT / "test_manifest.json").write_text(json.dumps(disjoint, indent=2), encoding="utf-8")
    print(f"Saved {len(disjoint)} disjoint test records", flush=True)


if __name__ == "__main__":
    main()
