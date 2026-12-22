"""Pure score-space ensemble rules. No model execution or provenance inputs."""
from __future__ import annotations

import math

MODELS = ("ufd", "community", "detectra")
METHODS = ("majority", "weighted_vote", "weighted_score", "high_confidence",
           "disagreement", "calibrated")
POLICY_VERSION = "community-detectra-calibrated-v1"
CALIBRATED_INPUTS = (
    ("community_ai_detection", "ac6ee457bea904a373065754107451793b56db00",
     "a42c7d740fbb345ba9a26d469b22f301d73089ce3c6da993877ed2b6965a8ba1"),
    ("detectra_ai_detection", "2bbc31161daa46932e05ee6f96e7016ee817bbde",
     "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"),
)
# Frozen by the validation-only comparison in docs/ai_ensemble/locked_ensemble.json.
CALIBRATED_RULE = {
    "method": "calibrated",
    "weights": (0.0, 0.12909733921611558, 0.15683513709340877),
    "intercept": 0.980528367055412,
    "vote_thresholds": (0.5, 0.5, 0.90030204195222),
    "threshold": 0.6260004435121502,
}


def bounded_logit(score: float) -> float:
    score = min(1 - 1e-5, max(1e-5, score))
    return math.log(score / (1 - score))


def ensemble_score(scores, rule):
    """Return a rule score and whether its minimum agreement condition is met."""
    values = tuple(scores)
    if len(values) != len(MODELS) or any(
        not isinstance(value, (float, int)) or isinstance(value, bool)
        or not math.isfinite(value) or not 0 <= value <= 1 for value in values
    ):
        return None, False
    method = rule["method"]
    votes = tuple(value >= threshold for value, threshold in zip(values, rule["vote_thresholds"]))
    if method == "majority":
        return float(sum(votes)), True
    if method == "high_confidence":
        return sorted(values)[-2], True
    if method == "disagreement":
        weighted = sum(value * weight for value, weight in zip(values, rule["weights"]))
        return weighted, all(votes)
    if method == "weighted_vote":
        return sum(vote * weight for vote, weight in zip(votes, rule["weights"])), True
    if method == "weighted_score":
        return sum(value * weight for value, weight in zip(values, rule["weights"])), True
    if method == "calibrated":
        logit = rule["intercept"] + sum(bounded_logit(value) * weight
                                        for value, weight in zip(values, rule["weights"]))
        return 1 / (1 + math.exp(-logit)), True
    raise ValueError(f"Unknown ensemble method: {method}")


def evaluate(scores, rule):
    score, eligible = ensemble_score(scores, rule)
    if score is None:
        return {"score": None, "assessment": "Detection unavailable"}
    alert = eligible and score >= rule["threshold"]
    return {"score": score, "assessment": "Likely AI-generated" if alert else "Inconclusive"}


def assess_existing(components):
    """Report the locked two-score combination independently of the primary assessment."""
    from analysis.ai_assessment import _available_score
    scores = [0.0]  # UFD remained an individual result and has zero fitted weight.
    missing = []
    for name, revision, digest in CALIBRATED_INPUTS:
        component = components.get(name)
        data = (component or {}).get("data") or {}
        score = _available_score(component)
        if score is None or data.get("model_revision") != revision or data.get("checkpoint_sha256") != digest:
            missing.append(name)
        else:
            scores.append(score)
    output = dict(policy_version=POLICY_VERSION, threshold=CALIBRATED_RULE["threshold"],
                  inputs=[name for name, _, _ in CALIBRATED_INPUTS])
    if missing:
        return {**output, "assessment": "Detection unavailable", "score": None, "unavailable_inputs": missing}
    return {**output, **evaluate(scores, CALIBRATED_RULE)}


# Frozen on the FLUX validation cohort in docs/flux_detection/policy.json.
CAMERA_OPENFAKE_MAX = 0.003223840518034469
CAMERA_BASE_MAX = 0.20


def assess_extended(components, baseline):
    """Extend the two-model rule only when all three tested inputs are available."""
    from analysis.ai_assessment import _available_score
    from integrations import detectra_openfake as extra

    item = components.get(extra.COMPONENT)
    data = (item or {}).get("data") or {}
    value = _available_score(item)
    previous = baseline.get("score")
    result = dict(policy_version="openfake-extension-v1", assessment="Inconclusive",
                  agreement="not_comparable", openfake_threshold=extra.THRESHOLD,
                  baseline_threshold=CALIBRATED_RULE["threshold"],
                  camera_openfake_upper=CAMERA_OPENFAKE_MAX, camera_baseline_upper=CAMERA_BASE_MAX)
    if (value is None or not isinstance(previous, (float, int)) or isinstance(previous, bool)
            or not 0 <= previous <= 1 or baseline.get("policy_version") != POLICY_VERSION
            or data.get("model_revision") != "c84565e5bf8969d95908e12844f551e77ae87105"
            or data.get("checkpoint_sha256") != "b5bd0fd699469b721b00f6a5626a2616b2b0a34283eece124d90451147ab7fc6"):
        return {**result, "reason": "The extended ensemble requires all three evaluated checkpoints and valid scores."}
    base_flag = previous >= result["baseline_threshold"]
    extra_flag = value >= extra.THRESHOLD
    result["agreement"] = "agree" if base_flag == extra_flag else "disagree"
    if base_flag or extra_flag:
        if base_flag and extra_flag:
            reason = "Both the two-model ensemble and Detectra OpenFake raised an AI alert."
        elif base_flag:
            reason = "Only the two-model ensemble raised an AI alert."
        else:
            reason = "Only Detectra OpenFake raised an AI alert."
        return {**result, "assessment": "Likely AI-generated", "reason": reason}
    if previous < CAMERA_BASE_MAX and value < CAMERA_OPENFAKE_MAX:
        return {**result, "assessment": "Likely camera photograph",
                "reason": "Both scores fell in the low range observed on validation photographs."}
    return {**result, "reason": "The scores fall outside the tested ranges for a confident result."}
