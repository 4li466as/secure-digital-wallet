import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageCms, PngImagePlugin
import numpy as np
import requests
from analysis import ai_assessment

from integrations.provenance import analyzer
from integrations import detectra
from integrations.community_forensics import detector as community_detector
from integrations.reverse_image_search import client, providers
from integrations.sherloq_forensics import techniques
from wallet import detect, forensics, runtime


class MetadataTests(unittest.TestCase):
    def test_original_jpeg_format_comment_and_nested_exif_survive_rgb_pipeline(self):
        source = Image.new("RGB", (30, 30))
        exif = source.getexif()
        exif[0x8769] = {36867: "2020:04:03 12:13:14", 34855: 400, 42036: "Audit lens"}
        exif[0x8825] = {1: "N", 2: (0, 0, 0), 3: "E", 4: (0, 0, 0)}
        raw = io.BytesIO()
        source.save(raw, "JPEG", exif=exif, comment=b"audit jpeg comment")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "original.jpg"
            path.write_bytes(raw.getvalue())
            result = analyzer.analyze(raw.getvalue(), source, Path(folder))
            self.assertEqual(result["state"], "ok")
            meta = result["data"]["metadata"]
            self.assertEqual(meta["format"], "JPEG")
            self.assertEqual(meta["jpeg_comment"], "audit jpeg comment")
            self.assertEqual(meta["exif"]["LensModel"], "Audit lens")
            self.assertEqual(meta["exif"]["ISOSpeedRatings"], "400")
            self.assertEqual(meta["exif"]["GPSInfo"], "present (coordinates withheld)")
            self.assertEqual(forensics.extract(path)["datetime_original"], "2020:04:03 12:13:14")

    def test_png_text_keys_exclude_non_text_metadata(self):
        source = Image.new("RGB", (30, 30))
        raw = io.BytesIO()
        text = PngImagePlugin.PngInfo()
        text.add_text("Description", "Audit text")
        text.add_itxt("XML:com.adobe.xmp", '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
                      '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                      '<rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/" dc:title="Audit"/>'
                      '</rdf:RDF></x:xmpmeta>')
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        source.save(raw, "PNG", pnginfo=text, dpi=(300, 300), icc_profile=icc)
        with tempfile.TemporaryDirectory() as folder:
            result = analyzer.analyze(raw.getvalue(), source, Path(folder))
            meta = result["data"]["metadata"]
            self.assertEqual(meta["format"], "PNG")
            self.assertEqual(meta["png_text_chunks"], ["Description", "XML:com.adobe.xmp"])
            self.assertIn("dpi", meta["info_keys"])
            self.assertEqual(meta["xmp"]["xmpmeta"]["RDF"]["Description"]["title"], "Audit")
            self.assertEqual(meta["icc_profile"], {"present": True, "size_bytes": len(icc)})

    def test_missing_validation_status_leaves_c2pa_trust_unknown(self):
        class Reader:
            def get_validation_state(self):
                return "Valid"

            def get_validation_results(self):
                raise RuntimeError("status unavailable")

            def get_active_manifest(self):
                return {}

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as folder, patch("c2pa.Reader", return_value=Reader()):
            result = analyzer._c2pa(b"\xff\xd8", Image.new("RGB", (1, 1)), Path(folder))
        self.assertIsNone(result["signing_credential_trusted"])
        self.assertIsNone(result["certificate_expired"])


class ForensicTests(unittest.TestCase):
    def test_copy_move_finds_spatially_distinct_repeated_features(self):
        rng = np.random.default_rng(426)
        independent = rng.integers(0, 256, (320, 480), dtype=np.uint8)
        duplicated = independent.copy()
        duplicated[80:240, 285:445] = duplicated[80:240, 30:190]
        baseline = techniques.copy_move_detection(Image.fromarray(independent))
        edited = techniques.copy_move_detection(Image.fromarray(duplicated))
        self.assertGreater(edited["duplicate_pairs"], baseline["duplicate_pairs"])


class CommunityForensicsTests(unittest.TestCase):
    def test_missing_assets_return_an_unavailable_result(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"COMMUNITY_FORENSICS_DIR": folder}):
            result = community_detector.component(Image.new("RGB", (32, 32)))
        self.assertEqual(result["state"], "unavailable")
        self.assertEqual(result["device"], "cpu")
        self.assertIn("integrations.community_forensics.install", result["reason"])

    def test_invalid_model_output_cannot_generate_a_verdict(self):
        processor = lambda image, return_tensors: {"pixel_values": np.zeros((1, 3, 384, 384))}
        session = SimpleNamespace(run=lambda names, values: [np.array([[np.nan]])])
        with patch.object(community_detector, "_ready", return_value=(processor, session)):
            result = community_detector.component(Image.new("RGB", (32, 32)))
        self.assertEqual(result["state"], "unavailable")
        self.assertEqual(result["data"], {})


class ImageAssessmentTests(unittest.TestCase):
    def _community(self, score):
        return {"state": "ok", "data": {
            "fake_probability": score, "label": "fake" if score >= .5 else "real",
            "model_revision": ai_assessment.COMMUNITY_RELEASE,
            "checkpoint_sha256": ai_assessment.COMMUNITY_CHECKPOINT,
        }}

    def test_alert_and_low_scores_preserve_uncertainty(self):
        baseline = {"state": "ok", "data": {"fake_probability": .001, "label": "real"}}
        for score, label, agreement in (
            (.97, "Likely AI-generated", "disagree"),
            (.009, "Inconclusive", "not_comparable"),
            (.00001, "Inconclusive", "not_comparable"),
        ):
            result = ai_assessment.assess({
                "ai_generated_detection": baseline,
                "community_ai_detection": self._community(score),
            })
            self.assertEqual(result["label"], label)
            self.assertEqual(result["agreement"], agreement)

    def test_missing_detectra_model_is_isolated(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(detectra, "DIRECTORY", Path(folder)):
            result = detectra.component(Image.new("RGB", (32, 32)))
        self.assertEqual(result["state"], "unavailable")
        self.assertIn("integrations.detectra", result["reason"])

    def test_no_eligible_model_never_implies_genuine(self):
        unavailable = {"state": "unavailable", "data": {}}
        baseline = {"state": "ok", "data": {"fake_probability": .001, "label": "real"}}
        invalid = self._community(float("nan"))
        changed = self._community(.001)
        changed["data"]["checkpoint_sha256"] = "different"
        self.assertEqual(ai_assessment.assess({"community_ai_detection": unavailable})["label"],
                         "Detection unavailable")
        for score in (unavailable, invalid, changed):
            result = ai_assessment.assess({
                "ai_generated_detection": baseline,
                "community_ai_detection": score,
            })
            self.assertEqual(result["label"], "Inconclusive")
            self.assertIsNone(result["score"])


class VisionTests(unittest.TestCase):
    def test_iqdb_parses_similarity_and_excludes_service_links(self):
        response = SimpleNamespace(raise_for_status=lambda: None, text="""
            <table><tr><th>Possible match</th></tr>
            <tr><td><a href="https://example.com/match"><img title="candidate"></a></td></tr>
            <tr><td><span>320×240</span><span>71.5% similarity</span></td></tr></table>
            <table><tr><th>Service homepage</th></tr>
            <tr><td><a href="https://example.com/">Home</a></td></tr></table>
        """)
        with patch.object(providers.requests, "post", return_value=response):
            rows = providers.iqdb_search(b"image")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["similarity_score"], 0.715)

    def test_success_result_is_reused_after_one_adapter_call(self):
        data = client._normalize(SimpleNamespace(
            best_guess_labels=[SimpleNamespace(label="test image")],
            full_matching_images=[SimpleNamespace(url="https://example.com/image.jpg", score=0.0)],
        ))
        with (patch.object(client, "status", return_value={"available": True}),
              patch.object(client, "credentials_status", return_value=(True, "")),
              patch.object(client, "search", return_value=data) as search,
              patch("integrations.reverse_image_search.features.extract_features", return_value={}),
              patch.object(providers, "iqdb_search", return_value=[]),
              patch.object(providers, "saucenao_search", return_value=[])):
            result = client.component(b"unused", image=Image.new("RGB", (32, 32)), consent=True)
        search.assert_called_once_with(b"unused")
        self.assertEqual(result["data"]["google_web_detection"]["best_guess_label"], "test image")
        self.assertEqual(result["data"]["results"][0]["match_type"], "full")

    def test_saucenao_high_similarity_remains_a_similarity_match(self):
        response = SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {
            "header": {"status": 0},
            "results": [{
                "header": {"similarity": "99.5"},
                "data": {"ext_urls": ["https://example.com/reposted.jpg"]},
            }],
        })
        with patch.object(providers.monthly_usage, "request", return_value=response):
            rows = providers.saucenao_search(b"image", api_key="test-value")
        self.assertEqual(rows[0]["match_type"], "similar")
        self.assertEqual(rows[0]["similarity_score"], 0.995)

    def test_saucenao_http_error_excludes_request_details(self):
        response = requests.Response()
        response.status_code = 403
        response.url = "https://example.com/"
        error = requests.HTTPError("private request details", response=response)
        with patch.object(providers.monthly_usage, "request", side_effect=error):
            rows = providers.saucenao_search(b"image", api_key="test-value")
        self.assertEqual(rows[0]["metadata"]["error"], "HTTP 403")

    def test_provider_failures_keep_status_and_do_not_claim_success(self):
        with (patch.object(client, "status", return_value={"available": False}),
              patch.object(client, "dependency_status", return_value=(True, "")),
              patch("integrations.reverse_image_search.features.extract_features", return_value={}),
              patch.object(providers, "run_multi_search", return_value={
                  "providers": [{"provider": "iqdb", "state": "error", "count": 0}],
                  "results": [], "count": 0,
              })):
            result = client.component(b"unused", image=Image.new("RGB", (32, 32)), consent=True)
        self.assertEqual(result["state"], "unavailable")
        self.assertEqual(result["data"]["providers"][0]["state"], "error")


class OptionalCudaTests(unittest.TestCase):
    def test_cpu_candidate_processing_when_numba_is_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.jpg"
            Image.new("RGB", (64, 64), "red").save(path)
            with (patch.dict(os.environ, {"NUMBA_ENABLE_CUDASIM": "0"}),
                  patch.dict(sys.modules, {"numba": None})):
                status = runtime.cuda_status()
                result = detect.detect_batch([str(path)], 50, force_cpu=not status["available"])
        self.assertEqual(status["note"], runtime.CUDA_UNAVAILABLE)
        self.assertFalse(result["kernel"]["executed"])
        self.assertEqual(len(result["scores"]), 1)
        self.assertTrue(result["device"].startswith("cpu"))

    def test_simulator_is_not_an_available_device(self):
        with patch.dict(os.environ, {"NUMBA_ENABLE_CUDASIM": "1"}):
            status = runtime.cuda_status()
        self.assertFalse(status["available"])
        self.assertEqual(status["note"], runtime.CUDA_UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
