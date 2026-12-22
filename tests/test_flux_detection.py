"""Regression coverage for the independently reported OpenFake extension."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from analysis.ai_ensemble import (CALIBRATED_RULE, CAMERA_BASE_MAX, CAMERA_OPENFAKE_MAX,
                                  POLICY_VERSION, assess_extended, evaluate)

ROOT = Path(__file__).resolve().parents[1]


class ExtendedDetectionTests(unittest.TestCase):
    def setUp(self):
        from integrations import detectra_openfake
        self.extra = detectra_openfake

    def assessment(self, base, score):
        data = dict(fake_probability=score, checkpoint_sha256=self.extra.SHA256, model_revision=self.extra.REVISION)
        return assess_extended({self.extra.COMPONENT: dict(state="ok", data=data)},
                               dict(score=base, policy_version=POLICY_VERSION))

    def test_disagreement_and_uncertainty(self):
        for base, value in [(0.3, self.extra.THRESHOLD), (CALIBRATED_RULE["threshold"], 0.2)]:
            result = self.assessment(base, value)
            self.assertEqual(result["assessment"], "Likely AI-generated")
            self.assertEqual(result["agreement"], "disagree")
        self.assertEqual(self.assessment(.1, .001)["assessment"], "Likely camera photograph")
        self.assertEqual(self.assessment(CAMERA_BASE_MAX, .001)["assessment"], "Inconclusive")
        self.assertEqual(self.assessment(.1, CAMERA_OPENFAKE_MAX)["assessment"], "Inconclusive")
        self.assertEqual(self.assessment(.2, .8)["assessment"], "Inconclusive")

    def test_missing_nonfinite_or_wrong_checkpoint(self):
        for invalid in [None, -1, float("nan"), True, 1.1]:
            self.assertEqual(self.assessment(.99, invalid)["assessment"], "Inconclusive")
            self.assertEqual(self.assessment(invalid, .9999)["assessment"], "Inconclusive")
        changed = {self.extra.COMPONENT: {"state": "ok", "data": {
            "fake_probability": 1., "checkpoint_sha256": "wrong", "model_revision": self.extra.REVISION}}}
        result = assess_extended(changed, dict(score=.9, policy_version=POLICY_VERSION))
        self.assertEqual(result["agreement"], "not_comparable")
        self.assertEqual(result["assessment"], "Inconclusive")

    def test_unavailable_model_does_not_interrupt_analysis(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.extra, "DIRECTORY", Path(tmp)):
            self.assertFalse(self.extra.status()["available"])
            (Path(tmp) / "model.onnx").write_bytes(b"damaged")
            result = self.extra.component(Image.new("RGB", (384, 384)))
            self.assertEqual(result["state"], "unavailable")
            self.assertIn("SHA-256", result["reason"])
        with patch.object(self.extra, "_ready") as ready:
            ready.return_value.predict.return_value = (float("nan"), {})
            self.assertEqual(self.extra.component(None)["state"], "unavailable")

    def test_cpu_checkpoint_on_preserved_input(self):
        if not (self.extra.DIRECTORY / self.extra.ARTIFACT).is_file() or not (
            ROOT / "docs/flux_detection/validation.json"
        ).is_file():
            self.skipTest("Requires optional OpenFake weights and the local validation cohort")
        row = json.loads((ROOT / "docs/flux_detection/validation.json").read_text())[0]
        table = json.loads((ROOT / "docs/flux_detection/validation_openfake.json").read_text())
        expected = next(v["score"] for v in table["rows"] if v["sha256"] == row["sha256"])
        with Image.open(ROOT / row["path"]) as image:
            result = self.extra.component(image)
        self.assertEqual(result["state"], "ok", result["reason"])
        self.assertEqual(result["device"], "cpu")
        self.assertAlmostEqual(result["data"]["fake_probability"], expected, places=5)

    def test_policy_parity_and_baseline_regression(self):
        policy = json.loads((ROOT / "docs/flux_detection/policy.json").read_text())
        self.assertEqual(policy["selected"], "extension")
        self.assertEqual(policy["zero_fp"]["openfake"], self.extra.THRESHOLD)
        self.assertTrue(policy["camera"]["enabled"])
        self.assertEqual(policy["camera"]["upper"], CAMERA_OPENFAKE_MAX)
        self.assertEqual(policy["camera"]["baseline_upper"], CAMERA_BASE_MAX)
        import csv
        with (ROOT / "tests/fixtures/ensemble_scores.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 205)
        for row in rows:
            scores = [float(row[key + "_score"]) for key in ("ufd", "community", "detectra")]
            baseline = evaluate(scores, CALIBRATED_RULE)
            self.assertEqual(baseline["assessment"], row["ensemble_assessment"])
            self.assertAlmostEqual(baseline["score"], float(row["ensemble_score"]), places=12)
