"""Collect score-blind, disjoint FLUX validation and replication cohorts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_ai_improvement_dataset import previous_images, normalized_prompt, fake_group
from scripts.fetch_ai_detection_test_set import OPENFAKE, OPENFAKE_REV, rows
from scripts.fetch_eval_dataset import search, file_info, strip_html, UA
from scripts.score_ai_improvement import cohort
from wallet.hashing import phash64

OUT = ROOT / "docs/flux_detection"
EXTERNAL = "agentlans/FLUX.1-schnell-random"
EXTERNAL_REV = "36a88d726e3c15cd98cfc9ecfab9af688cc0c319"
LIMITS = {
    "validation": {"klein": 24, "mixed": 20, "external": 6, "other": 12, "docci": 44, "commons": 16},
    "replication": {"klein": 16, "mixed": 12, "external": 6, "docci": 24, "commons": 10},
}


def block(dataset, split, start):
    for delay in (3, 12, 30):
        try:
            return rows("rows", dataset, "core" if dataset == OPENFAKE else "default",
                        split, offset=start, length=100)
        except requests.RequestException as exc:
            if exc.response is not None and exc.response.status_code == 422:
                return []
            time.sleep(delay)
    return []


def source_rows(split):
    test_start = 3600 if split == "validation" else 7600
    other_start = 0 if split == "validation" else 700
    for source, subset, start in [(OPENFAKE, "test", test_start), (OPENFAKE, "validation", other_start),
                                   (EXTERNAL, "train", other_start)]:
        for offset in range(start, start + (600 if source == OPENFAKE else 100), 100):
            for item in block(source, subset, offset):
                r = item["row"]
                if source == EXTERNAL:
                    version, group, rev = "FLUX.1-schnell", "external", EXTERNAL_REV
                else:
                    version, rev = r["model"], OPENFAKE_REV
                    if version == "docci" and r["label"] == "real":
                        group = "docci"
                    elif r["label"] != "real" and version == "flux.2-klein-9b":
                        group = "klein"
                    elif re.match(r"flux[.-][12]", version) and r["label"] != "real":
                        group = "mixed"
                    elif fake_group(version) in {"GPT Image", "Midjourney", "Gemini", "Z-Image"} and r["label"] != "real":
                        group = "other"
                    else:
                        continue
                url = r["image"]["src"]
                if f"/{rev}/" not in url:
                    raise ValueError("Unexpected publisher revision")
                yield dict(group=group, dataset=source, revision=rev, source_split=subset,
                           source_index=item["row_idx"], source_id=r.get("row_id", r.get("id")),
                           original_sha256=r.get("image_sha256"), prompt=normalized_prompt(r.get("prompt")),
                           url=url, source_model=version, label="camera" if group == "docci" else "ai",
                           generator={"other": fake_group(version), "docci": "Camera"}.get(group, "FLUX"),
                           license="CC BY-NC 4.0" if source == OPENFAKE else "CC BY 4.0")


def commons():
    for query in ("portrait", "football", "cyclist", "portrait man", "baseball", "street people"):
        try:
            titles = search('incategory:"Quality images" ' + query + ' filetype:bitmap', 28)
            info = file_info([t for t in titles if t.lower().endswith((".jpg", ".jpeg"))])
        except Exception:
            continue
        for title, item in info.items():
            meta = item.get("extmetadata", {})

            def field(key):
                return strip_html(meta.get(key, {}).get("value", ""))

            description = (title + " " + field("ImageDescription") + " " + field("Categories")).lower()
            if not field("LicenseShortName") or "quality images" not in description or not item.get("thumburl"):
                continue
            if re.search(r"illustration|painting|ai-generated|drawing|sculpture|engraving|statue|poster|mural", description):
                continue
            yield dict(group="commons", dataset="Wikimedia Commons", source_id=title,
                       url=item["thumburl"], source_page=item.get("descriptionurl"), artist=field("Artist")[:300],
                       source_model="Commons photo", generator="Camera", label="camera",
                       license=field("LicenseShortName"), search=query)


def fetch(item):
    for delay in (3, 10, 20):
        try:
            response = requests.get(item["url"], headers=UA, timeout=22)
            if response.status_code == 429:
                time.sleep(delay)
                continue
            response.raise_for_status()
            raw = response.content
            with Image.open(io.BytesIO(raw)) as im:
                return dict(item, sha256=hashlib.sha256(raw).hexdigest(), phash=phash64(im), raw=raw,
                            dimensions=list(im.size), format=im.format, url=item["url"].split("?")[0])
        except (OSError, requests.RequestException):
            return None


def main():
    if (OUT / "policy.json").exists():
        raise FileExistsError("The dataset is locked. Use the recorded manifests for evaluation.")
    old, hashes, fingerprints = previous_images()
    prompts, ids = set(), set()
    for r in old + cohort("final") + cohort("fit"):
        if r.get("prompt"):
            prompts.add(normalized_prompt(r["prompt"]))
        for key in ("sha256", "dataset_source_sha256", "original_sha256"):
            if r.get(key):
                hashes.add(r[key])
        ids.add(r.get("source_id") or r.get("source_item") or r["id"])
        if isinstance(r.get("phash"), int):
            fingerprints.append(r["phash"])
    folder = OUT / "images"
    folder.mkdir(exist_ok=True, parents=True)
    portraits = commons()
    with ThreadPoolExecutor(5) as pool:
        for split, quotas in LIMITS.items():
            target = OUT / f"{split}.json"
            accepted = json.loads(target.read_text(encoding="utf-8")) if target.exists() else []
            counts = Counter(r["group"] for r in accepted)

            def register(row):
                hashes.add(row["sha256"])
                if row.get("original_sha256"):
                    hashes.add(row["original_sha256"])
                fingerprints.append(row["phash"])
                ids.add(row["source_id"])
                if row.get("prompt"):
                    prompts.add(row["prompt"])

            for row in accepted:
                register(row)
            if counts == quotas:
                continue
            candidates = list(source_rows(split))
            for group, quota in quotas.items():
                if counts[group] >= quota:
                    continue
                queue = portraits if group == "commons" else iter(r for r in candidates if r["group"] == group)
                while counts[group] < quota:
                    batch = []
                    for item in queue:
                        if item["source_id"] in ids or item.get("prompt") in prompts:
                            continue
                        if group == "other" and sum(r["generator"] == item["generator"] for r in accepted) >= 4:
                            continue
                        batch.append(item)
                        if len(batch) >= min(5, quota - counts[group]):
                            break
                    if not batch:
                        break
                    for row in pool.map(fetch, batch):
                        if row is None or row["sha256"] in hashes or row.get("original_sha256") in hashes:
                            continue
                        if row["source_id"] in ids or row.get("prompt") in prompts:
                            continue
                        if any((row["phash"] ^ p).bit_count() <= 4 for p in fingerprints):
                            continue
                        row["id"] = f"{split}_{len(accepted) + 1:03d}"
                        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[row["format"]]
                        path = folder / (row["id"] + suffix)
                        path.write_bytes(row.pop("raw"))
                        row.update(path=path.relative_to(ROOT).as_posix())
                        accepted.append(row)
                        register(row)
                        counts[group] += 1
                    target.write_text(json.dumps(accepted, indent=2), encoding="utf-8")
                print(split, group, counts[group], flush=True)
            print(split, len(accepted), Counter(r["source_model"] for r in accepted), flush=True)


if __name__ == "__main__":
    main()
