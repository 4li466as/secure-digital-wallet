import unittest

from analysis.ai_ensemble import CALIBRATED_RULE, assess_existing, evaluate


class EnsembleTests(unittest.TestCase):
    def test_fitted_combination_and_unavailable_inputs(self):
        from integrations.community_forensics import detector as community
        from integrations import detectra

        parts = {
            "community_ai_detection": {"state": "ok", "data": {
                "fake_probability": .99, "model_revision": community.MODEL_REVISION,
                "checkpoint_sha256": community.ASSETS["onnx/model.onnx"],
            }},
            detectra.COMPONENT: {"state": "ok", "data": {
                "fake_probability": .98, "model_revision": detectra.REVISION,
                "checkpoint_sha256": detectra.SHA256,
            }},
        }
        expected = evaluate((0.0, .99, .98), CALIBRATED_RULE)
        result = assess_existing(parts)
        self.assertEqual(result["assessment"], "Likely AI-generated")
        self.assertEqual(result["score"], expected["score"])
        parts[detectra.COMPONENT]["data"]["checkpoint_sha256"] = "wrong"
        result = assess_existing(parts)
        self.assertEqual(result["assessment"], "Detection unavailable")
        self.assertEqual(result["unavailable_inputs"], [detectra.COMPONENT])

    def test_low_and_nonfinite_scores(self):
        self.assertEqual(evaluate((0, .01, .01), CALIBRATED_RULE)["assessment"], "Inconclusive")
        self.assertEqual(evaluate((0, float("nan"), .98), CALIBRATED_RULE)["assessment"],
                         "Detection unavailable")

    def test_disagreement_and_majority_have_distinct_decisions(self):
        rule = {**CALIBRATED_RULE, "method": "disagreement", "threshold": 0.0}
        self.assertEqual(evaluate((.1, .95, .96), rule)["assessment"], "Inconclusive")
        rule.update(method="majority", threshold=2)
        self.assertEqual(evaluate((.1, .95, .96), rule)["assessment"], "Likely AI-generated")
