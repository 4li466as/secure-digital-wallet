"""Fit on the earlier Commons cohort and lock the policy on prior validation only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_ai_improvement import OLD, OUT, cohort

SINGLES = ("ufd", "community", "tamarillo", "umm", "detectra", "tamarillo_small", "pe_tiny", "resnet6")
COMBINATIONS = (("detectra", "community"), ("detectra", "tamarillo_small"),
                ("detectra", "pe_tiny"), ("detectra", "resnet6"),
                ("detectra", "community", "tamarillo_small"))


def scores_for(split, model):
    path = OUT / f"scores_{split}_{model}.json"
    if not path.exists() and split in {"fit", "validation"}:
        prefix = "validation" if split == "fit" else "test"
        path = OLD / f"{prefix}_{model}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["sha256"]: r.get("score", r.get("probability")) for r in data["rows"]}


def decision_metrics(labels, predicted):
    tp = int(np.sum((labels == 1) & predicted))
    fp = int(np.sum((labels == 0) & predicted))
    tn = int(np.sum((labels == 0) & ~predicted))
    fn = int(np.sum((labels == 1) & ~predicted))
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp + tn) / len(labels),
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                fpr=fp / (fp + tn) if fp + tn else None, fnr=fn / (fn + tp) if fn + tp else None)


def calibration(labels, values):
    errors = []
    for i, group in enumerate(np.array_split(np.argsort(values), 5), 1):
        if not len(group):
            continue
        errors.append(dict(bin=i, n=len(group), mean_score=float(np.mean(values[group])),
                           ai_fraction=float(np.mean(labels[group]))))
    return dict(brier=float(np.mean((values - labels) ** 2)), bins=errors,
                ece=sum(x["n"] * abs(x["mean_score"] - x["ai_fraction"]) for x in errors) / len(labels))


def probabilities(split, models, manifest):
    data = [scores_for(split, model) for model in models]
    expected = {row["sha256"] for row in manifest}
    if any(set(result) != expected for result in data):
        raise ValueError(f"Mismatched cohort for {split} / {models}")
    return np.array([[result[row["sha256"]] for result in data] for row in manifest])


def logit(values):
    bounded = np.clip(values, 1e-5, 1 - 1e-5)
    return np.log(bounded / (1 - bounded))


def fit_score(train, truth):
    raw = logit(train)
    center = raw.mean(axis=0)
    scale = raw.std(axis=0).clip(min=0.1)
    x = (raw - center) / scale

    def loss(params):
        linear = x @ params[1:] + params[0]
        return float(np.mean(np.logaddexp(0, linear) - truth * linear) + 0.05 * (params[1:] @ params[1:]))

    solution = minimize(loss, np.zeros(x.shape[1] + 1), bounds=[(None, None)] + [(0, None)] * x.shape[1],
                        method="L-BFGS-B")
    if not solution.success:
        raise RuntimeError(solution.message)
    coefficients = solution.x[1:] / scale
    intercept = solution.x[0] - coefficients @ center
    return coefficients, float(intercept)


def lock_thresholds(scores, truth):
    levels = np.unique(scores)
    thresholds = np.r_[0.0, (levels[:-1] + levels[1:]) / 2, 1.0]
    allowed = []
    for cutoff in thresholds:
        result = decision_metrics(truth, scores >= cutoff)
        if result["fpr"] < 0.05:
            allowed.append((result["recall"], -result["fpr"], float(cutoff), result))
    _, _, upper, result = max(allowed, key=lambda item: item[:3])
    # Allow a genuine assessment only below a second cutoff chosen to limit
    # AI images receiving that assessment to at most 10% on validation.
    lower = max(float(t) for t in thresholds if t < upper and np.mean(scores[truth == 1] < t) <= .10)
    return lower, upper, result


def build_policy():
    train, valid = cohort("fit"), cohort("validation")
    train_truth = np.array([r["label"] == "ai" for r in train], dtype=int)
    valid_truth = np.array([r["label"] == "ai" for r in valid], dtype=int)
    recipes = []
    for models in [*((name,) for name in SINGLES), *COMBINATIONS]:
        try:
            x_train = probabilities("fit", models, train)
            x_valid = probabilities("validation", models, valid)
        except FileNotFoundError:
            continue
        coefs, intercept = fit_score(x_train, train_truth)
        score = expit(logit(x_valid) @ coefs + intercept)
        lower, upper, metrics = lock_thresholds(score, valid_truth)
        recipes.append(dict(models=models, coefficients=coefs.tolist(), intercept=intercept,
                            lower=lower, upper=upper, validation=metrics,
                            validation_calibration=calibration(valid_truth, score),
                            validation_raw_calibration=calibration(valid_truth, x_valid[:, 0])
                            if len(models) == 1 else None))
    chosen = max(recipes, key=lambda r: (r["validation"]["recall"], -r["validation"]["fpr"],
                                         -len(r["models"]), -r["validation_calibration"]["brier"]))
    protocol = dict(fit_count=len(train), validation_count=len(valid),
                    selection="Maximize validation recall at FPR below 5%, then lower FPR, fewer models and lower Brier.",
                    deployment_gate=("Promote the locked AI cutoff only if it improves held-out recall "
                                     "and binary accuracy over CommunityForensics at 0.5, with FPR below 5%. "
                                     "Retain 0.5 as the CommunityForensics alert cutoff otherwise. Disable "
                                     "genuine assessments if they cover more than 10% of held-out AI images."),
                    clipping=1e-5, chosen=chosen, candidates=recipes)
    final_manifest = OUT / "final_manifest.json"
    protocol["frozen_test_manifest_sha256"] = hashlib.sha256(final_manifest.read_bytes()).hexdigest()
    (OUT / "locked_policy.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(chosen, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    build_policy()


if __name__ == "__main__":
    main()
