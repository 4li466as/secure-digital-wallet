"""Use local response fixtures only. No external calls or credentials."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from integrations.reverse_image_search import providers as p, client

class ProviderIntegrityTests(TestCase):
    def test_status_does_not_contact_cloud_metadata_service(self):
        with patch.dict("os.environ", clear=True), patch.object(client,"dependency_status",return_value=(True,"")), patch("google.auth.default",return_value=(None,None)) as discovery:
            client.status()
            p.provider_availability()
            discovery.assert_not_called()
            client.credentials_status()
            discovery.assert_called_once()

    def test_text_leads_have_no_visual_score(self):
        response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            "query":{"pages":{"1":{"title":"File:Example.jpg", "imageinfo":[{"descriptionurl":"https://example.org/file"}]}}}},
            text='<a class="result__a" href="//example.org/page">Page</a>')
        with patch.object(p.requests, "get", return_value=response), patch.object(p.requests, "post", return_value=response):
            rows = p.wikimedia_search(["test"]) + p.web_search_text(["test"])
        self.assertEqual(len(rows),2)
        for r in rows:
            self.assertIsNone(r["similarity_score"])
            self.assertIsNone(r["confidence"])
            self.assertTrue(r["source_url"].startswith("https://"))

    def test_interstitial_is_not_a_completed_search(self):
        response = SimpleNamespace(raise_for_status=lambda: None, status_code=202, text="<html>challenge</html>")
        with patch.object(p.requests, "post", return_value=response):
            self.assertEqual(p.web_search_text(["test"])[0]["match_type"], "error")

    def test_missing_score_is_unknown(self):
        response = SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {
            "results":[{"data":{"source":"https://example.org/photo"}}]})
        with patch.object(p.monthly_usage, "request", return_value=response):
            self.assertIsNone(p.saucenao_search(b"fixture")[0]["similarity_score"])

    def test_auth_and_rate_limit_states(self):
        for code, attempts in [(401,1),(403,1),(429,3)]:
            with patch.object(p,"iqdb_search",return_value=[]), patch.object(client,"credentials_status",return_value=(False,"absent")), patch.object(p,"saucenao_search",return_value=[
                {"match_type":"error","metadata":{"error":f"HTTP {code}"}}]), patch("time.sleep"):
                rows = p.run_multi_search(b"dummy",consent=True)["providers"]
                entry = next(r for r in rows if r["provider"]=="saucenao")
                self.assertEqual(entry["state"],"error")
                self.assertEqual(entry["attempts"],attempts)
                self.assertIn(str(code),entry["reason"])
