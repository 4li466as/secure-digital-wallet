"""Derive the user-facing pixel assessment from the checked detector outputs."""
from __future__ import annotations

import math

MODEL_COMPONENTS = ("ai_generated_detection", "community_ai_detection", "detectra_ai_detection")
POLICY_VERSION = "community-validation-2026-12-v1"
COMMUNITY_RELEASE = "ac6ee457bea904a373065754107451793b56db00"
COMMUNITY_CHECKPOINT = "a42c7d740fbb345ba9a26d469b22f301d73089ce3c6da993877ed2b6965a8ba1"
# Fit on the earlier Commons cohort and locked using the 58-image validation set.
SLOPE = 0.19934246265449193
INTERCEPT = 0.9969108720480185
UPPER = 0.6250302768156186


def _available_score(component):
    if not component or component.get("state") != "ok":
        return None
    score = (component.get("data") or {}).get("fake_probability")
    if isinstance(score, bool) or not isinstance(score, (float, int)):
        return None
    return float(score) if math.isfinite(score) and 0 <= score <= 1 else None


def assess(components):
    """Keep unavailable models and ambiguous results out of the genuine verdict."""
    detectors = {name: components.get(name) for name in MODEL_COMPONENTS}
    usable = {name: item for name, item in detectors.items() if _available_score(item) is not None}
    labels = {item["data"].get("label") for item in usable.values()} & {"fake", "real"}
    agreement = "disagree" if len(labels) == 2 else (
        "agree" if usable.keys() == detectors.keys() and len(labels) == 1 else "not_comparable")
    result = {"label": "Inconclusive", "agreement": agreement, "score": None,
              "policy_version": POLICY_VERSION, "lower": None, "upper": UPPER}
    if not usable:
        return {**result, "label": "Detection unavailable",
                "reason": "No detector returned a usable score."}

    selected = usable.get("community_ai_detection")
    details = selected["data"] if selected else {}
    if (details.get("model_revision") != COMMUNITY_RELEASE
            or details.get("checkpoint_sha256") != COMMUNITY_CHECKPOINT):
        return {**result, "reason": "The checkpoint required for the tested assessment is unavailable."}
    score = min(1 - 1e-5, max(1e-5, _available_score(selected)))
    scaled = 1 / (1 + math.exp(-(INTERCEPT + SLOPE * math.log(score / (1 - score)))))
    result["score"] = scaled
    if scaled >= UPPER:
        return {**result, "label": "Likely AI-generated",
                "reason": "The assessment score reached the validation-set AI alert threshold."}
    return {**result, "reason": "The score is below the AI alert threshold. "
            "This policy does not issue a genuine-photograph assessment."}
