"""Summarize completed, saved image investigations without imputing missing rows."""
import hashlib
import json
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/real_world_audit"


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def box_iou(a, b):
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    return ratio(overlap, area(a) + area(b) - overlap)


def metrics(rows):
    counts = Counter()
    times = []
    for row in rows:
        true_label = row["dataset"]["label"]
        if true_label not in ("ai", "camera"):
            continue
        component = row["components"]["ai_generated_detection"]
        if component["state"] != "ok":
            counts["unscored"] += 1
            continue
        predicted_ai = component["data"]["label"] == "fake"
        counts[{(True, True): "tp", (False, True): "fp",
                (True, False): "fn", (False, False): "tn"}[(true_label == "ai", predicted_ai)]] += 1
        times.append(component["elapsed_ms"])
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, unscored=counts["unscored"],
                accuracy=ratio(tp + tn, tp + fp + fn + tn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn),
                median_inference_ms=statistics.median(times) if times else None)


def main():
    sys.path.insert(0, str(ROOT))
    from integrations.provenance import analyzer
    from wallet.forensics import extract

    rows = []
    for path in sorted((OUT / "results").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["components"] = {entry["name"]: entry for entry in row["analysis"]["components"]}
        rows.append(row)

    post_fix = {}
    with tempfile.TemporaryDirectory(prefix="sdw-metadata-recheck-") as folder:
        for row in rows:
            record, components = row["dataset"], row["components"]
            source = OUT / "images" / record["filename"]
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"Preserved image changed: {record['id']}")
            with Image.open(source) as original:
                provenance = analyzer.analyze(raw, original, Path(folder))
            exif = extract(source)
            exif.pop("raw_tags")
            c2pa = provenance.get("data", {}).get("c2pa", {})
            ai = components["ai_generated_detection"]
            predicted = ai["data"].get("label")
            expected = {"ai": "fake", "camera": "real"}.get(record["label"])
            post_fix[record["id"]] = {
                "phash": row["analysis"]["image"]["phash"],
                "c2pa_present": c2pa.get("present"),
                "provenance": provenance,
                "exif": exif,
                "ai_prediction_matches_label": predicted == expected if predicted and expected else None,
                "interpretation": (
                    "prediction agrees with dataset label" if predicted and predicted == expected
                    else "AI false negative" if predicted == "real" and expected == "fake"
                    else "AI false positive" if predicted == "fake" and expected == "real"
                    else "excluded from the labelled AI decision comparison"
                ),
            }
    (OUT / "post_fix_metadata.json").write_text(json.dumps(post_fix, indent=2), encoding="utf-8")

    categories, per_generator = defaultdict(list), defaultdict(list)
    component_states = defaultdict(Counter)
    for row in rows:
        record = row["dataset"]
        categories[record["category"]].append(row)
        if record["category"] == "ai":
            per_generator[record["generator"]].append(row)
        for name, component in row["components"].items():
            component_states[name][component["state"]] += 1
    core = categories["ai"] + categories["camera"]
    probe = ROOT / "data/models/universalfakedetect/fc_weights.pth"
    edits = []
    for row in categories["controlled_edit"]:
        record, comp = row["dataset"], row["components"]
        expected = f"{record['parent']}.jpg"
        nearest = comp["faiss"]["data"].get("results", [])
        matches = comp["existing_search"]["data"].get("matches", [])
        catnet = comp["manipulation_localization"]["data"]
        true_box = record["region_xyxy"]
        predicted_boxes = catnet.get("regions", [])
        edits.append(dict(id=record["id"], edit=record["edit"], parent=expected,
                          parent_faiss_rank=next((i for i, h in enumerate(nearest, 1)
                                                  if h["name"] == expected), None),
                          parent_phash_similarity=next((h["similarity"] for h in matches
                                                        if h["name"] == expected), None),
                          region_xyxy=true_box, catnet_regions=predicted_boxes,
                          catnet_best_box_iou=max((box_iou(true_box, r["bbox"]) for r in predicted_boxes),
                                                  default=0.0) if true_box else None,
                          catnet_area=catnet.get("suspicious_area_fraction")))
    summary = dict(
        completed=len(rows),
        categories={name: len(group) for name, group in categories.items()},
        component_states=component_states,
        hashes_match_count=sum(bool(r["analysis"]["image"]["hashes_match"]) for r in rows),
        ai_metrics=metrics(core),
        supplemental_flickr_metrics=metrics(categories["social_flickr"]),
        by_generator={name: metrics(group) for name, group in per_generator.items()},
        ufd_checkpoint_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(),
        pipeline_median_seconds=statistics.median(r["dataset"]["analysis_seconds"] for r in rows),
        edits=edits,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
