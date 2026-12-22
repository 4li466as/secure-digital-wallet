"""Freeze score rules on validation only, then evaluate the original and replication sets."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.ai_ensemble import CALIBRATED_RULE, assess_existing, assess_extended, evaluate, bounded_logit
from scripts.score_flux import OUT, hash_asset, records
from scripts.score_ai_improvement import OUT as PRIOR
from scripts.select_ai_assessment import decision_metrics, fit_score, scores_for, SINGLES
from scripts.evaluate_ai_ensemble import current_label

MODELS = ("community", "detectra", "openfake", "specialist")
TEST_SHA = "3db62cad38b4ba787908015e2c84bfb9cdd6ab705aa683c6d11ffc45cb97b742"
BASE_CUTOFF = CALIBRATED_RULE["threshold"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs(split, models):
    rows = records(split)
    expected = {r["sha256"] for r in rows}
    for model in models:
        if model not in ("openfake", "specialist") and split in ("fit", "final"):
            values = scores_for(split, model)
        else:
            data = read(OUT / f"{split}_{model}.json")
            if data["device"] != "cpu" or data["model"] != model or data["split"] != split:
                raise ValueError("Incompatible score table")
            if model in ("openfake", "specialist"):
                reference = read(OUT / f"fit_{model}.json")["provenance"]
                if data["provenance"] != reference:
                    raise ValueError(f"Changed {model} release")
            values = {x["sha256"]: x["score"] for x in data["rows"]}
            if len(data["rows"]) != len(values):
                raise ValueError("Duplicate scores")
        if set(values) != expected or len(expected) != len(rows):
            raise ValueError(f"Different inputs for {split}, {model}")
        for row in rows:
            value = values[row["sha256"]]
            if not 0 <= value <= 1:
                raise ValueError("Invalid score")
            row[model] = value
    for row in rows:
        row["truth"] = int(row["label"] == "ai")
        row["baseline"] = evaluate([0., row["community"], row["detectra"]], CALIBRATED_RULE)["score"]
    return rows


def data_for(split, include_ufd=False):
    models = ["community", "detectra", "openfake"] if split == "views" else list(MODELS)
    if split == "final":
        models.extend(m for m in SINGLES if m not in models)
    elif include_ufd:
        models.append("ufd")
    rows = inputs(split, models)
    if split in ("validation", "replication"):
        rows += inputs(split + "_people", models)
    return rows


def statistics(rows, flags):
    y = np.array([r["truth"] for r in rows])
    positive = np.array(flags, dtype=bool)
    scores = decision_metrics(y, positive)
    flux = np.array([r.get("generator") == "FLUX" for r in rows])
    scores.update(flux_tp=int((positive & flux).sum()), flux_n=int(flux.sum()),
                  flux_recall=float(positive[flux].mean()) if flux.any() else None)
    return scores


def cutoff(rows, values, allowed_false=0):
    # Midpoint to the next higher observed validation score. Ties stay together.
    negatives = sorted([v for r, v in zip(rows, values) if not r["truth"]], reverse=True)
    lower = negatives[allowed_false]
    higher = [v for v in values if v > lower]
    return (lower + min(higher)) / 2 if higher else math.nextafter(lower, math.inf)


def combine(row, rule):
    values = [row[key] for key in rule["inputs"]]
    if rule["type"] == "calibrated":
        z = rule["intercept"] + sum(w * bounded_logit(s) for w, s in zip(rule["weights"], values))
        return 1 / (1 + math.exp(-z))
    return sum(w * s for w, s in zip(rule["weights"], values))


def predictions(rows, plan):
    points = plan["thresholds"]
    methods = {}
    for name, level in points.items():
        if name in rows[0]:
            methods[name] = [r[name] >= level for r in rows]
    for name, level in plan["zero_fp"].items():
        if name in rows[0]:
            methods[name + "_zero"] = [r[name] >= level for r in rows]
    for name, rule in plan["combinations"].items():
        methods[name] = [combine(r, rule) >= rule["threshold"] for r in rows]
    methods["current"] = [current_label({"scores": [0., r["community"], r["detectra"]]}) ==
                          "Likely AI-generated" for r in rows]
    methods["extension"] = [base or extra for base, extra in zip(methods["baseline"], methods["openfake_zero"])]
    methods["vote"] = [sum(votes) >= 2 for votes in zip(methods["community"], methods["detectra"],
                                                         methods["openfake_zero"])]
    methods["agreement"] = [base and extra for base, extra in zip(methods["baseline"], methods["openfake_zero"])]
    if "specialist_zero" in methods:
        methods["specialist_supported"] = [
            base or (specialist and r["openfake"] >= 0.5)
            for r, base, specialist in zip(rows, methods["baseline"], methods["specialist_zero"])]
    return methods


def lock():
    fit = data_for("fit")
    val = data_for("validation")
    if hash_asset(PRIOR / "final_manifest.json") != TEST_SHA:
        raise ValueError("Historical benchmark changed")
    separation = read(OUT / "separation.json")
    if any(separation[k]["matches"] for k in ("validation", "replication")):
        raise ValueError("Unresolved overlap")
    points = {m: .5 for m in SINGLES}
    points.update(baseline=BASE_CUTOFF, detectra=CALIBRATED_RULE["vote_thresholds"][2],
                  openfake=.5, specialist=.5, detectra_reference=.5)
    zero = {m: cutoff(val, [r[m] for r in val]) for m in MODELS}
    # Weight the old and new scores by their nonnegative validation Youden indices.
    pair = ["baseline", "openfake"]
    measures = [statistics(val, [r[m] >= points[m] for r in val]) for m in pair]
    weights = [max(0., m["recall"] - m["fpr"]) for m in measures]
    rules = {"weighted": dict(type="weighted", inputs=pair, weights=[w / sum(weights) for w in weights])}
    models = ["community", "detectra", "openfake"]
    coefficients, intercept = fit_score(np.array([[r[k] for k in models] for r in fit]),
                                        np.array([r["truth"] for r in fit]))
    rules["calibrated"] = dict(type="calibrated", inputs=models, weights=coefficients.tolist(), intercept=intercept)
    for rule in rules.values():
        values = [combine(r, rule) for r in val]
        rule["threshold"] = cutoff(val, values)
    plan = dict(thresholds=points, zero_fp=zero, combinations=rules,
                criterion="Prefer zero photo alerts. Maximize average of FLUX and overall recall, then prefer fewer inputs.",
                hashes={name: hash_asset(OUT / (name + ".json")) for name in
                        ("validation", "replication", "people", "separation")},
                test_sha256=TEST_SHA, fit_n=len(fit), validation_n=len(val))
    plan["validation"] = summarize(val, plan)
    # A specialist alert cannot independently promote a verdict.
    contenders = ["openfake_zero", "extension", "weighted", "calibrated", "vote", "agreement", "baseline"]
    valid = [name for name in contenders if plan["validation"][name]["fp"] == 0]
    plan["selected"] = max(valid, key=lambda name: plan["validation"][name]["flux_recall"] +
                           plan["validation"][name]["recall"])
    # Require both pixel signals to be very low and zero mistaken clearances on validation.
    lower = min(.01, min(r["openfake"] for r in val if r["truth"]) / 2)
    clear = [r for r in val if r["openfake"] < lower and r["baseline"] < .20]
    plan["camera"] = dict(upper=lower, baseline_upper=.20, n=len(clear),
                          enabled=len(clear) >= 10 and not any(r["truth"] for r in clear))
    (OUT / "policy.json").write_text(json.dumps(plan, indent=2))
    print(plan["selected"], plan["zero_fp"], plan["combinations"], plan["camera"])
    show(plan["validation"])


def summarize(rows, plan):
    for r in rows:
        r["detectra_reference"] = r["detectra"]
    return {name: statistics(rows, flags) for name, flags in predictions(rows, plan).items()}


def show(results):
    for name, values in results.items():
        print(name, *(values[k] for k in ("tp", "tn", "fp", "fn", "flux_tp")))


def save_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verdict_for(row, alert, camera):
    if alert:
        return "Likely AI-generated"
    if camera["enabled"] and row["openfake"] < camera["upper"] and row["baseline"] < camera["baseline_upper"]:
        return "Likely camera photograph"
    return "Inconclusive"


def verify_runtime(rows, verdicts):
    """Feed measured components back through the application's two decision functions."""
    provenance = {key: read(OUT / f"validation_{key}.json")["provenance"]
                  for key in ("community", "detectra", "openfake")}
    for row, verdict in zip(rows, verdicts, strict=True):
        components = {
            f"{key}_ai_detection": dict(state="ok", data=dict(fake_probability=row[key],
                                                             model_revision=source["revision"],
                                                             checkpoint_sha256=source["sha256"]))
            for key, source in provenance.items()
        }
        baseline = assess_existing(components)
        extended = assess_extended(components, baseline)
        if baseline["score"] != row["baseline"] or extended["assessment"] != verdict:
            raise ValueError(f"Runtime differs from recorded decision on {row['id']}")
    return len(rows)


def evaluate_set(rows, plan):
    metrics = summarize(rows, plan)
    flags = predictions(rows, plan)
    chosen = flags[plan["selected"]]
    groups = defaultdict(list)
    predicted = []
    for i, r in enumerate(rows):
        verdict = verdict_for(r, chosen[i], plan["camera"])
        groups[r["source_model"]].append((r, chosen[i]))
        item = {k: r[k] for k in ("id", "sha256", "label", "source_model", "generator", "baseline", *MODELS, "ufd")}
        item.update({name + "_score": combine(r, rule) for name, rule in plan["combinations"].items()})
        item.update({key + "_alert": bool(method[i]) for key, method in flags.items()})
        predicted.append(dict(item, verdict=verdict))
    result = dict(metrics=metrics, groups={k: statistics(*zip(*group)) for k, group in groups.items()},
                  camera_calls=sum(r["verdict"] == "Likely camera photograph" for r in predicted),
                  false_clearances=sum(r["label"] == "ai" and r["verdict"] == "Likely camera photograph" for r in predicted))
    return result, predicted


def test():
    plan = read(OUT / "policy.json")
    if any(hash_asset(OUT / f"{k}.json") != v for k, v in plan["hashes"].items()):
        raise ValueError("Input manifests changed after locking")
    if hash_asset(PRIOR / "final_manifest.json") != plan["test_sha256"]:
        raise ValueError("Historical images changed")
    result = {"policy_sha256": hash_asset(OUT / "policy.json")}
    for split in ["validation", "replication", "final"]:
        rows = data_for(split, include_ufd=True)
        result[split], output = evaluate_set(rows, plan)
        result[split]["runtime_matches"] = verify_runtime(rows, [r["verdict"] for r in output])
        if split == "validation" and any(result[split]["metrics"][name] != expected
                                         for name, expected in plan["validation"].items()):
            raise ValueError("Validation replay differs")
        save_csv(f"predictions_{split}.csv", output)
        if split == "final":
            originals = {r["id"]: r for r in output}
        print(split)
        show(result[split]["metrics"])
    rows = data_for("views")
    selected = plan["selected"]
    view_rows, views = [], defaultdict(list)
    for row, flag in zip(rows, predictions(rows, plan)[selected], strict=True):
        parent = originals[row["parent_id"]]
        if parent["sha256"] != row["parent_sha256"] or row["label"] != parent["label"]:
            raise ValueError("Mismatched parent")
        old = parent[selected + "_alert"]
        verdict = verdict_for(row, flag, plan["camera"])
        view_rows.append(dict(id=row["id"], parent_id=row["parent_id"], label=row["label"], variant=row["variant"],
                              original_openfake=parent["openfake"], openfake=row["openfake"],
                              original_baseline=parent["baseline"], baseline=row["baseline"],
                              original_alert=old, alert=flag, changed=old != flag,
                              original_verdict=parent["verdict"], verdict=verdict))
        views[row["variant"]].append((row, old, flag))
    save_csv("paired.csv", view_rows)
    result["view_runtime_matches"] = verify_runtime(rows, [r["verdict"] for r in view_rows])
    result["paired"] = {}
    for key, group in views.items():
        rows, old, flags = zip(*group)
        result["paired"][key] = dict(original=statistics(rows, old), transformed=statistics(rows, flags),
                                     verdict_changes=sum(v["verdict"] != v["original_verdict"]
                                                         for v in view_rows if v["variant"] == key),
                                     gained=sum(not a and b for _, a, b in group),
                                     lost=sum(a and not b for _, a, b in group))
    (OUT / "results.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lock", "test"])
    (lock if parser.parse_args().action == "lock" else test)()
