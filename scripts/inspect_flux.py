"""Reconstruct all archived outputs and probe delivery effects on the original FLUX group."""
import csv
import io
import json
from pathlib import Path
import statistics
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.ai_ensemble import CALIBRATED_RULE, evaluate
from integrations.community_forensics import detector
from integrations import detectra
from scripts.score_ai_improvement import cohort, OUT as ARCHIVE

OUT = ROOT / "docs/flux_detection"
DESCRIPTIONS = [
    "Red-carpet event pair", "Period costume group indoors", "Text over dark portrait",
    "Family cycling in street", "Monochrome studio portrait", "Children using tablet",
    "Western rider poster", "Man at microphone with clocks", "Group in festival dress",
    "Stadium team photo", "Painted bison chase", "Scanned yearbook layout",
    "Bowling alley scene", "Illustrated software error poster", "Dark typographic diagram",
    "Baseball action", "Close portrait by wall",
]


def score(rgb):
    community = detector.detect(rgb)["fake_probability"]
    second = detectra.component(rgb)
    if second["state"] != "ok":
        raise RuntimeError(second["reason"])
    value = second["data"]["fake_probability"]
    result = evaluate((0., community, value), CALIBRATED_RULE)
    return dict(community=community, detectra=value, ensemble=result["score"], assessment=result["assessment"])


def main():
    archived = {}
    for path in ARCHIVE.glob("scores_final_*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        archived[data["model"]] = {r["sha256"]: r["score"] for r in data["rows"]}
    with (ROOT / "docs/ai_ensemble/all_image_predictions.csv").open(encoding="utf-8-sig") as stream:
        all_rows = list(csv.DictReader(stream))
    groups = {"flux": [r for r in all_rows if r["generator"] == "FLUX"],
              "camera": [r for r in all_rows if r["truth"] != "ai"],
              "other_detected": [r for r in all_rows if r["generator"] != "FLUX" and
                                 r["ensemble_assessment"] == "Likely AI-generated"]}
    assert len(archived) == 8 and len(groups["flux"]) == 17
    for r in all_rows:
        archived.setdefault("ensemble", {})[r["sha256"]] = float(r["ensemble_score"])
    stats = {}
    for group, images in groups.items():
        stats[group] = {}
        for model, table in archived.items():
            values = [table[r["sha256"]] for r in images]
            stats[group][model] = dict(n=len(images), median=statistics.median(values),
                                        minimum=min(values), maximum=max(values), mean=statistics.mean(values))
    (OUT / "comparison.json").write_text(json.dumps(stats, indent=2))
    sources = {r["sha256"]: r for r in cohort("final")}
    with (OUT / "flux_cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        for i, row in enumerate(groups["flux"]):
            original = sources[row["sha256"]]
            path = ROOT / original["path"]
            if detector.sha256_file(path) != row["sha256"]:
                raise ValueError(row["id"])
            with Image.open(path) as im:
                row.update(subject=DESCRIPTIONS[i], mode=im.mode, icc=bool(im.info.get("icc_profile")),
                           exif=bool(im.getexif()), same_as_source_hash=original["original_sha256"] == row["sha256"])
                rgb = im.convert("RGB")
            row.pop("source")
            row.update({k + "_raw": v[row["sha256"]] for k, v in archived.items()})
            buf = io.BytesIO()
            rgb.save(buf, "JPEG", quality=55, subsampling=2)
            for label, view in [("center440", rgb.crop((292, 292, 732, 732))),
                                ("jpeg55", Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))]:
                row.update({label + "_" + k: v for k, v in score(view).items()})
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row["id"], row["center440_assessment"], row["jpeg55_assessment"], flush=True)


if __name__ == "__main__":
    main()
