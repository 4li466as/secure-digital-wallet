"""Report locked-policy performance and separate paired transformation checks."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_ai_improvement import OUT, cohort
from scripts.select_ai_assessment import (
    SINGLES, calibration, decision_metrics, logit, probabilities, scores_for,
)


def intervals(successes, total):
    if not total:
        return None
    p, z = successes / total, 1.96
    center = p + z * z / (2 * total)
    reach = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [max(0., (center - reach) / (1 + z * z / total)),
            min(1., (center + reach) / (1 + z * z / total))]


def truth_rows(manifest):
    return np.array([row["label"] == "ai" for row in manifest], dtype=int)


def counts_by_category(manifest, predicted):
    tally = {}
    for row, positive in zip(manifest, predicted):
        key = row["generator"]
        if key not in tally:
            tally[key] = {"n": 0, "flagged": 0, "label": row["label"]}
        tally[key]["n"] += 1
        tally[key]["flagged"] += int(positive)
    return tally


def apply_policy(split, manifest, locked):
    features = probabilities(split, locked["models"], manifest)
    return expit(logit(features) @ np.array(locked["coefficients"]) + locked["intercept"])


def assessment(labels, scores, rule):
    positive, negative = scores >= rule["upper"], scores < rule["lower"]
    issued = positive | negative
    missed = int(np.sum(negative & (labels == 1)))
    false_flags = int(np.sum(positive & (labels == 0)))
    correct = int(np.sum(positive & (labels == 1)) + np.sum(negative & (labels == 0)))
    return dict(positive=int(positive.sum()), negative=int(negative.sum()),
                inconclusive=int((~issued).sum()), coverage=float(np.mean(issued)),
                false_ai_flags=false_flags, ai_called_genuine=missed,
                accuracy_among_issued=correct / int(issued.sum()) if issued.any() else None,
                accuracy_all_inputs=correct / len(labels),
                genuine_issued=int(np.sum(negative & (labels == 0))),
                genuine_inconclusive=int(np.sum(~issued & (labels == 0))),
                ai_inconclusive=int(np.sum(~issued & (labels == 1))))


def main():
    plan = json.loads((OUT / "locked_policy.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((OUT / "final_manifest.json").read_bytes()).hexdigest() == plan["frozen_test_manifest_sha256"]
    final = cohort("final")
    labels = truth_rows(final)
    all_models = {}
    for model in SINGLES:
        path = OUT / f"scores_final_{model}.json"
        if not path.exists():
            all_models[model] = {"status": "not measured"}
            continue
        source = json.loads(path.read_text(encoding="utf-8"))
        values = probabilities("final", [model], final)[:, 0]
        predicted = values >= .5
        all_models[model] = dict(binary=decision_metrics(labels, predicted),
                                 by_generator=counts_by_category(final, predicted),
                                 calibration=calibration(labels, values),
                                 median_ms=source["median_ms"], peak_rss_mib=source["peak_rss_mib"],
                                 load_s=source["load_s"], provenance=source["provenance"])
    rule = plan["chosen"]
    selected = apply_policy("final", final, rule)
    positive = selected >= rule["upper"]
    binary = decision_metrics(labels, positive)
    baseline = all_models["community"]["binary"]
    selected_assessment = assessment(labels, selected, rule)
    passes_alert_gate = (binary["recall"] > baseline["recall"] and binary["accuracy"] > baseline["accuracy"]
                         and binary["fpr"] < .05)
    passes_genuine_gate = selected_assessment["ai_called_genuine"] / int(np.sum(labels)) <= .10
    output = dict(model_results=all_models, selected=dict(rule=rule, binary=binary,
                  assessment=selected_assessment, calibration=calibration(labels, selected),
                  passes_alert_gate=passes_alert_gate, passes_genuine_gate=passes_genuine_gate,
                  by_generator=counts_by_category(final, positive),
                  wilson_accuracy=intervals(binary["tp"] + binary["tn"], len(labels)),
                  wilson_recall=intervals(binary["tp"], int(np.sum(labels))),
                  wilson_fpr=intervals(binary["fp"], int(np.sum(labels == 0)))),
                  provenance=plan["frozen_test_manifest_sha256"],
                  primary_inputs=Counter(row["label"] for row in final))
    detectra = next(candidate for candidate in plan["candidates"] if candidate["models"] == ["detectra"])
    alternative = apply_policy("final", final, detectra)
    output["detectra_locked"] = dict(binary=decision_metrics(labels, alternative >= detectra["upper"]),
                                     by_generator=counts_by_category(final, alternative >= detectra["upper"]))
    output["deployment_assessments"] = assessment(
        labels, selected, {**rule, "lower": rule["lower"] if passes_genuine_gate else 0.0})
    keys = [f"scores_robustness_{m}.json" for m in rule["models"]]
    if all((OUT / file).exists() for file in keys):
        robustness = cohort("robustness")
        variants = apply_policy("robustness", robustness, rule)
        robust_labels = truth_rows(robustness)
        base = {r["id"]: score for r, score in zip(final, selected)}
        baseline_scores = scores_for("final", "community")
        by_parent = {r["id"]: baseline_scores[r["sha256"]] for r in final}
        robustness_baseline = scores_for("robustness", "community")
        detectra_variants = (apply_policy("robustness", robustness, detectra)
                             if (OUT / "scores_robustness_detectra.json").exists() else None)
        output["robustness"] = {}
        for variant in sorted({row["variant"] for row in robustness}):
            mask = np.array([r["variant"] == variant for r in robustness])
            clean = np.array([base[r["parent_id"]] for r in robustness if r["variant"] == variant])
            method = variants[mask]
            cohort_rows = [r for r in robustness if r["variant"] == variant]
            raw_clean = np.array([by_parent[r["parent_id"]] for r in cohort_rows])
            raw_variant = np.array([robustness_baseline[r["sha256"]] for r in cohort_rows])
            output["robustness"][variant] = dict(
                clean=decision_metrics(robust_labels[mask], clean >= rule["upper"]),
                transformed=decision_metrics(robust_labels[mask], method >= rule["upper"]),
                changed_flags=int(np.sum((clean >= rule["upper"]) != (method >= rule["upper"]))),
                assessment=assessment(robust_labels[mask], method, rule),
                raw_clean=decision_metrics(robust_labels[mask], raw_clean >= .5),
                raw_transformed=decision_metrics(robust_labels[mask], raw_variant >= .5))
            if detectra_variants is not None:
                output["robustness"][variant]["detectra"] = decision_metrics(
                    robust_labels[mask], detectra_variants[mask] >= detectra["upper"])
    (OUT / "summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["selected"], indent=2))


if __name__ == "__main__":
    main()
