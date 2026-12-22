"""Freeze ensemble selection and evaluate it on preserved, identical image bytes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import ai_assessment
from analysis.ai_ensemble import MODELS, METHODS, ensemble_score, evaluate
from integrations.detectra import THRESHOLD as DETECTRA_THRESHOLD
from integrations.sherloq_forensics.techniques import estimate_jpeg_quality
from scripts.fetch_ai_improvement_dataset import previous_images
from scripts.score_ai_improvement import OUT as PRIOR, OLD, cohort
from scripts.select_ai_assessment import decision_metrics, fit_score
from wallet.hashing import phash64

OUT = ROOT / "docs/ai_ensemble"
VOTES = (0.5, 0.5, DETECTRA_THRESHOLD)
LIMIT = 0.05


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached_scores(split):
    manifest = cohort(split)
    inputs = {}
    for model in MODELS:
        path = PRIOR / f"scores_{split}_{model}.json"
        if not path.exists():
            prefix = "validation" if split == "fit" else "test"
            path = OLD / f"{prefix}_{model}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        indexed = {r["sha256"]: r for r in payload["rows"]}
        if len(indexed) != len(payload["rows"]) or indexed.keys() != {r["sha256"] for r in manifest}:
            raise ValueError(f"Digest mismatch in {path}")
        inputs[model] = indexed
    rows = []
    for meta in manifest:
        hits = [table[meta["sha256"]] for table in inputs.values()]
        truth = int(meta["label"] == "ai")
        if any(row["truth"] != truth for row in hits):
            raise ValueError(f"Label mismatch for {meta['id']}")
        # The original runtime publishes UFD rounded to four decimal places.
        scores = [row.get("score", row.get("probability")) for row in hits]
        scores[0] = round(scores[0], 4)
        rows.append(dict(meta, scores=scores, truth=truth, times=[r["ms"] for r in hits]))
    return rows


def score_metrics(rows, alerts):
    return decision_metrics(np.array([r["truth"] for r in rows]), np.array(alerts, dtype=bool))


def metrics(rows, rule):
    predictions = [evaluate(row["scores"], rule)["assessment"] == "Likely AI-generated" for row in rows]
    return score_metrics(rows, predictions)


def operating_point(rows, scores, eligible):
    thresholds = sorted({score for score, yes in zip(scores, eligible) if yes} | {float("inf")})
    results = [(cutoff, score_metrics(rows, [allow and value >= cutoff for value, allow in zip(scores, eligible)]))
               for cutoff in thresholds]
    threshold, stats = max((p for p in results if p[1]["fpr"] < LIMIT),
                           key=lambda p: (p[1]["recall"], -p[1]["fpr"], p[0]))
    # Use an explicit disabled decision above the largest bounded score.
    return (threshold if np.isfinite(threshold) else max(scores) + 1.0), stats


def lock():
    fit = cached_scores("fit")
    validation = cached_scores("validation")
    individual_stats = [score_metrics(validation, [row["scores"][i] >= cutoff for row in validation])
                        for i, cutoff in enumerate(VOTES)]
    weights = [max(0.0, r["recall"] - r["fpr"]) for r in individual_stats]
    weights = [w / sum(weights) for w in weights]
    coefs, intercept = fit_score(np.array([r["scores"] for r in fit]), np.array([r["truth"] for r in fit]))
    rules = []
    for method in METHODS:
        rule = dict(method=method, weights=coefs.tolist() if method == "calibrated" else weights,
                    intercept=intercept if method == "calibrated" else 0.0, vote_thresholds=VOTES)
        if method == "majority":
            rule["threshold"] = 2.0
        elif method == "disagreement":
            rule["threshold"] = 0.0
        else:
            scores, eligible = zip(*(ensemble_score(row["scores"], rule) for row in validation))
            if method == "high_confidence":
                eligible = [flag and score >= .5 for flag, score in zip(eligible, scores)]
            rule["threshold"], _ = operating_point(validation, scores, eligible)
        rule["validation"] = metrics(validation, rule)
        rules.append(rule)
    singles = []
    for i, model in enumerate(MODELS):
        score = [r["scores"][i] for r in validation]
        cutoff, stats = operating_point(validation, score, [True] * len(score))
        singles.append(dict(model=model, threshold=cutoff, validation=stats))
    selected = max((r for r in rules if r["validation"]["fpr"] < LIMIT),
                   key=lambda r: (r["validation"]["recall"], -r["validation"]["fpr"]))
    comparator = max(singles, key=lambda r: (r["validation"]["recall"], -r["validation"]["fpr"]))
    plan = dict(fit=len(fit), validation=len(validation), order=MODELS, rules=rules, singles=singles,
                selected=selected["method"], comparator=comparator["model"],
                criterion="Highest validation recall under 5% FPR; lower FPR breaks ties.",
                promotion="Selected rule must strictly beat the validation-selected single in test recall and accuracy, "
                          "with observed FPR under 5%; superiority to the strongest published reference is checked separately.",
                final_manifest_sha256=digest(PRIOR / "final_manifest.json"),
                validation_manifest_sha256=digest(OLD / "test_manifest.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "locked_ensemble.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps(plan, ensure_ascii=False, indent=2))


def current_label(row):
    return ai_assessment.assess({"community_ai_detection": {"state": "ok", "data": {
        "fake_probability": row["scores"][1],
        "model_revision": ai_assessment.COMMUNITY_RELEASE, "checkpoint_sha256": ai_assessment.COMMUNITY_CHECKPOINT,
        "label": "fake" if row["scores"][1] >= .5 else "real",
    }}})["label"]


def subject_metadata(row):
    path = ROOT / row["path"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"Changed original: {row['id']}")
    with Image.open(path) as im:
        metadata = dict(width=im.width, height=im.height, format=im.format, size_bytes=path.stat().st_size,
                        jpeg_quality_estimate=None, jpeg_chroma_sampling=None, jpeg_progressive=None)
        if im.format == "JPEG":
            tables = im.quantization or {}
            metadata.update(jpeg_quality_estimate=estimate_jpeg_quality(tables[0]) if 0 in tables else None,
                            jpeg_chroma_sampling={0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(JpegImagePlugin.get_sampling(im)),
                            jpeg_progressive=bool(im.info.get("progressive")))
    return metadata


def grouped(rows, alerts):
    groups = defaultdict(list)
    for row, alert in zip(rows, alerts):
        groups[row["generator"]].append((row, alert))
    results = {}
    for name, group in groups.items():
        split, predictions = zip(*group)
        stats = score_metrics(split, predictions)
        if all(r["truth"] for r in split):
            stats["precision"] = None  # All-positive source group cannot estimate precision.
        results[name] = dict(n=len(split), metrics=stats,
                             average_detector_scores=dict(zip(MODELS, np.mean([r["scores"] for r in split], axis=0).tolist())),
                             median_detector_ms={m: statistics.median(r["times"][i] for r in split) for i, m in enumerate(MODELS)},
                             median_sum_of_detector_times_ms=statistics.median(sum(r["times"]) for r in split))
    return results


def jpeg_results(rule):
    keys = [OUT / f"jpeg_{model}.json" for model in MODELS]
    if not all(path.is_file() for path in keys):
        return None
    batches = [json.loads(path.read_text(encoding="utf-8")) for path in keys]
    output = defaultdict(list)
    for items in zip(*batches, strict=True):
        primary = items[0]
        identity = ("id", "quality", "truth", "parent_sha256", "encoded_sha256", "encoded_bytes")
        if any(tuple(r[k] for k in identity) != tuple(primary[k] for k in identity) for r in items):
            raise ValueError("JPEG transformations differ across detectors.")
        output[str(primary["quality"])].append(dict(primary, scores=[r["score"] for r in items],
                                                    times=[r["ms"] for r in items]))
    baseline = {r["id"]: r for r in output["None"]}
    return {quality: dict(n=len(rows), ensemble=metrics(rows, rule),
                          deployed=score_metrics(rows, [current_label(r) == "Likely AI-generated" for r in rows]),
                          models={m: score_metrics(rows, [r["scores"][i] >= VOTES[i] for r in rows])
                                  for i, m in enumerate(MODELS)},
                          ensemble_changes=sum(evaluate(r["scores"], rule)["assessment"] !=
                                               evaluate(baseline[r["id"]]["scores"], rule)["assessment"] for r in rows))
            for quality, rows in output.items()}


def archived_transformations(rule, originals):
    if rule["weights"][0] != 0:
        return None
    transforms = cohort("robustness")
    indexed = [
        {r["sha256"]: r for r in json.loads((PRIOR / f"scores_robustness_{model}.json").read_text())["rows"]}
        for model in ("community", "detectra")
    ]
    base = {r["id"]: r for r in originals}
    grouped_views = defaultdict(list)
    for row in transforms:
        parent = base[row["parent_id"]]
        if row["parent_sha256"] != parent["sha256"]:
            raise ValueError(f"Invalid original link for {row['id']}")
        observations = [model[row["sha256"]] for model in indexed]
        if row["label"] != parent["label"] or any(o["truth"] != parent["truth"] for o in observations):
            raise ValueError("Robustness labels differ from parent.")
        grouped_views[row["variant"]].append((parent, dict(row, truth=parent["truth"],
                                                         scores=[0.0, *(o["score"] for o in observations)])))
    return {variant: dict(original=metrics([p for p, _ in group], rule),
                          transformed=metrics([t for _, t in group], rule))
            for variant, group in grouped_views.items()}


def duplicate_checks(rows):
    old_test, old_hashes, old_phashes = previous_images()
    fit = cohort("fit")
    fit_hashes = {row["sha256"] for row in fit}
    fit_phashes = []
    for row in fit:
        with Image.open(ROOT / row["path"]) as original:
            fit_phashes.append(phash64(original))
    validation_phashes = []
    for row in old_test:
        with Image.open(ROOT / row["path"]) as original:
            validation_phashes.append(phash64(original))
    return dict(
        exact=sum(r["sha256"] in old_hashes for r in rows),
        within_four_pHash_bits=sum(any((r["phash"] ^ h).bit_count() <= 4 for h in old_phashes) for r in rows),
        previous_validation=len(old_test),
        validation_vs_fit_exact=sum(r["sha256"] in fit_hashes for r in old_test),
        validation_vs_fit_within_four_pHash_bits=sum(any((v ^ f).bit_count() <= 4 for f in fit_phashes)
                                                   for v in validation_phashes),
        test_internal_exact=len(rows) - len({r["sha256"] for r in rows}),
        test_internal_pHash_pairs=sum((r["phash"] ^ other["phash"]).bit_count() <= 4
                                      for i, r in enumerate(rows) for other in rows[i + 1:]),
        publisher_training_overlap="unverified",
    )


def test():
    plan = json.loads((OUT / "locked_ensemble.json").read_text(encoding="utf-8"))
    if digest(PRIOR / "final_manifest.json") != plan["final_manifest_sha256"]:
        raise ValueError("Final manifest differs from the locked protocol.")
    rows = cached_scores("final")
    selected = next(r for r in plan["rules"] if r["method"] == plan["selected"])
    finals = {r["method"]: metrics(rows, r) for r in plan["rules"]}
    individual = {r["model"]: score_metrics(rows, [x["scores"][MODELS.index(r["model"])] >= r["threshold"]
                                                  for x in rows]) for r in plan["singles"]}
    selected_final = finals[selected["method"]]
    reference = individual[plan["comparator"]]
    passes = (selected_final["recall"] > reference["recall"] and
              selected_final["accuracy"] > reference["accuracy"] and selected_final["fpr"] < LIMIT)
    dedup = duplicate_checks(rows)
    visual = json.loads((OUT / "visual_tags.json").read_text(encoding="utf-8"))
    investigation = []
    for row in rows:
        ensemble = evaluate(row["scores"], selected)
        entry = dict(id=row["id"], generator=row["generator"], source_model=row.get("source_model"),
                     truth=row["label"], source=row["url"], source_id=row["source_id"], sha256=row["sha256"],
                     **subject_metadata(row))
        for model, score, cutoff in zip(MODELS, row["scores"], VOTES):
            entry[model + "_score"] = score
            entry[model + "_prediction"] = "AI alert" if score >= cutoff else "No AI alert"
        entry["current_assessment"] = current_label(row)
        entry["ensemble_assessment"] = ensemble["assessment"]
        entry["ensemble_score"] = ensemble["score"]
        entry["visual_tags"] = ", ".join(name for name, ids in visual["tags"].items() if row["id"] in ids)
        investigation.append(entry)
    investigate = sorted(investigation, key=lambda r: (r["generator"], r["id"]))
    for filename, records in (
        ("all_image_predictions.csv", investigate),
        ("false_negatives.csv", [r for r in investigate if r["truth"] == "ai" and
                                 r["current_assessment"] != "Likely AI-generated"]),
        ("ensemble_false_negatives.csv", [r for r in investigate if r["truth"] == "ai" and
                                          r["ensemble_assessment"] != "Likely AI-generated"]),
    ):
        with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=investigate[0].keys())
            writer.writeheader()
            writer.writerows(records)
    ai = [r for r in investigate if r["truth"] == "ai"]

    def associations(subset):
        return dict(n=len(subset),
                    current_missed=sum(r["current_assessment"] != "Likely AI-generated" for r in subset),
                    ensemble_missed=sum(r["ensemble_assessment"] != "Likely AI-generated" for r in subset))

    pattern = {name: {part: associations([r for r in ai if (r["id"] in ids) == included])
                      for part, included in (("tagged", True), ("untagged", False))}
               for name, ids in visual["tags"].items()}
    jpeg_groups = defaultdict(list)
    for r in ai:
        quality = r["jpeg_quality_estimate"]
        key = "not_available" if quality is None else ("<85" if quality < 85 else "85–94" if quality < 95 else "95+")
        jpeg_groups[key].append(r)
    result = dict(ensemble_test=finals, individual_validation_locked=individual, comparison_gate=passes,
                  current=score_metrics(rows, [current_label(r) == "Likely AI-generated" for r in rows]),
                  groups=grouped(rows, [evaluate(r["scores"], selected)["assessment"] == "Likely AI-generated" for r in rows]),
                  current_groups=grouped(rows, [current_label(r) == "Likely AI-generated" for r in rows]),
                  group_detector_metrics={name: grouped(rows, [r["scores"][i] >= VOTES[i] for r in rows])
                                          for i, name in enumerate(MODELS)},
                  pattern_associations=pattern, source_jpeg_estimate={k: associations(v) for k, v in jpeg_groups.items()},
                  jpeg=jpeg_results(selected), archived_transformations=archived_transformations(selected, rows),
                  deduplication=dedup)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(finals=finals, individual=individual, selected=plan["selected"], passes=passes), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("lock", "test"))
    (lock if p.parse_args().step == "lock" else test)()
