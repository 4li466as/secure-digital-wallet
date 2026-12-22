"""Add separate event portrait and sports photo controls before rule selection."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_eval_dataset import search, file_info, strip_html
from scripts.fetch_flux_cohorts import OUT, fetch, previous_images
from scripts.score_flux import records


def main():
    path = OUT / "people.json"
    if path.exists():
        raise FileExistsError("The photo-control manifest is frozen.")
    _, seen, fingerprints = previous_images()
    for split in ("final", "validation", "replication"):
        for row in records(split):
            seen.add(row["sha256"])
            fingerprints.append(row["phash"])
    controls = []
    for query in ('intitle:"by Gage Skidmore" 2017', 'intitle:"2018" intitle:"football"'):
        titles = search(query + " filetype:bitmap", 34)
        candidates = [t for t in titles if t.lower().endswith(".jpg")
                      and not any(x in t.lower() for x in ("stadium exterior", "logos", "flag", "kit", "map"))]
        count = 0
        for title, item in file_info(candidates).items():
            meta = item.get("extmetadata", {})
            license_name = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
            if not item.get("thumburl") or not license_name or item.get("width", 0) < 850:
                continue
            photo = fetch(dict(dataset="Wikimedia Commons", group="people", source_id=title,
                               source_page=item["descriptionurl"], artist=strip_html(meta.get("Artist", {}).get("value", ""))[:300],
                               license=license_name, url=item["thumburl"], search=query, source_model="Commons people",
                               generator="Camera", label="camera"))
            if not photo or photo["sha256"] in seen or any((photo["phash"] ^ x).bit_count() <= 4 for x in fingerprints):
                continue
            photo["id"] = f"people_{len(controls)+1:03d}"
            target = OUT / "images" / (photo["id"] + ".jpg")
            target.write_bytes(photo.pop("raw"))
            photo.update(path=target.relative_to(ROOT).as_posix(),
                         split="validation" if count % 2 == 0 else "replication")
            seen.add(photo["sha256"])
            fingerprints.append(photo["phash"])
            controls.append(photo)
            print(photo["id"], title, flush=True)
            count += 1
            if count == 16:
                break
    path.write_text(json.dumps(controls, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
