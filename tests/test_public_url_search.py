"""Exercise reverse-image-search requests against fixture responses and real SQLite."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from flask import Flask, render_template
import requests
from urllib3.exceptions import MaxRetryError, NewConnectionError

from analysis import url_search
from integrations.reverse_image_search import monthly_usage, providers, public_url as api
from wallet import db

URL = "https://images.example.org/photo.jpg"
LINK = "https://example.org/post/42"
KEY = "fixture-only-key"
ROOT = Path(__file__).resolve().parents[1]
SEARCH_RESULTS = {"visual_matches": [{"title": "Visual", "link": LINK}]}
SAUCE_RESULTS = {"header": {"status": 0}, "results": [{
    "header": {"similarity": "92.0"}, "data": {"ext_urls": [LINK]},
}]}


def response(payload, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode("utf-8")
    return result


class QuotaFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "audit.db"
        with closing(self.connect()) as conn:
            conn.executescript(db.SCHEMA)
            conn.execute(
                "INSERT INTO images VALUES ('sample','test.jpg','image/jpeg',1,'sha','ph','now','file','')"
            )
            conn.commit()
        patches = (
            patch.dict(os.environ, SEARCHAPI_API_KEY="", SAUCENAO_API_KEY="", SAUCENAO_KEY="",
                       SEARCHAPI_MONTHLY_LIMIT="", SAUCENAO_MONTHLY_LIMIT=""),
            patch.object(url_search, "connect", self.connect),
            patch.object(monthly_usage, "connect", self.connect),
        )
        for override in patches:
            override.start()
            self.addCleanup(override.stop)
        transport = patch.object(requests.Session, "send", return_value=response(SEARCH_RESULTS))
        self.send = transport.start()
        self.addCleanup(transport.stop)

    def connect(self):
        conn = sqlite3.connect(self.database, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def usage(self, provider):
        with closing(self.connect()) as conn:
            return next(card for card in monthly_usage.dashboard(conn) if card["provider"] == provider)


class MonthlyUsageTests(QuotaFixture):
    def test_searchapi_auth_results_and_default_cap(self):
        for _ in range(100):
            self.assertEqual(api.search(URL, key=KEY, consent=True)["results"][0]["source_url"], LINK)
        request = self.send.call_args.args[0]
        self.assertEqual(request.method, "GET")
        self.assertIn("engine=google_reverse_image", request.url)
        self.assertEqual(request.headers["Authorization"], "Bearer " + KEY)
        self.assertNotIn(KEY, request.url)
        self.assertFalse(self.send.call_args.kwargs["allow_redirects"])
        blocked = api.search(URL, key=KEY, consent=True)
        self.assertEqual(blocked["state"], "unavailable")
        self.assertIn("monthly limit reached", blocked["reason"])
        self.assertEqual(self.send.call_count, 100)
        self.assertEqual(self.usage("searchapi")["used"], 100)
        self.assertEqual(self.usage("saucenao")["used"], 0)

    def test_saucenao_cap_and_multipart_auth(self):
        os.environ["SAUCENAO_MONTHLY_LIMIT"] = "2"
        self.send.return_value = response(SAUCE_RESULTS)
        for _ in range(2):
            rows = providers.saucenao_search(b"public image", api_key=KEY)
            self.assertEqual(rows[0]["similarity_score"], 0.92)
        request = self.send.call_args.args[0]
        self.assertNotIn(KEY, request.url)
        self.assertIn(b'name="api_key"', request.body)
        self.assertIn(KEY.encode(), request.body)
        with self.assertRaisesRegex(monthly_usage.MonthlyLimitBlocked, "SauceNAO monthly limit reached"):
            providers.saucenao_search(b"public image", api_key=KEY)
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(self.usage("saucenao")["remaining"], 0)
        self.assertEqual(self.usage("searchapi")["used"], 0)

    def test_http_errors_count_and_block_unsent_provider_retry(self):
        os.environ["SAUCENAO_MONTHLY_LIMIT"] = "1"
        self.send.return_value = response({"error": KEY}, 503)
        result = api.search(URL, key=KEY, consent=True)
        self.assertEqual(result["http_status"], 503)
        self.assertNotIn(KEY, str(result))
        with (patch.object(providers, "iqdb_search", return_value=[]),
              patch("integrations.reverse_image_search.client.credentials_status", return_value=(False, "")),
              patch("time.sleep")):
            report = providers.run_multi_search(b"public image", consent=True, api_keys={"saucenao": KEY})
        status = next(row for row in report["providers"] if row["provider"] == "saucenao")
        self.assertEqual(status["state"], "unavailable")
        self.assertEqual(status["attempts"], 1)
        self.assertIn("monthly limit reached", status["reason"])
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(self.usage("searchapi")["used"], 1)
        self.assertEqual(self.usage("saucenao")["used"], 1)

    def test_timeout_after_dispatch_and_confirmed_connection_failures(self):
        for failure in (requests.ConnectTimeout(),
                        requests.ConnectionError(MaxRetryError(None, "/", NewConnectionError(None, "")))):
            self.send.side_effect = failure
            self.assertEqual(api.search(URL, key=KEY, consent=True)["state"], "error")
            self.assertEqual(self.usage("searchapi")["used"], 0)
        self.send.side_effect = requests.ReadTimeout()
        self.assertEqual(api.search(URL, key=KEY, consent=True)["state"], "error")
        self.assertEqual(self.usage("searchapi")["used"], 1)

    def test_validation_and_disabled_configuration_do_not_dispatch(self):
        for bad in ("file:///private.jpg", "http://localhost/a", "http://127.0.0.1/a",
                    "http://[::1]/a", "https://name:pass@example.org/a", URL + "?token=abc"):
            with self.assertRaises(ValueError):
                api.search(bad, consent=True, key=KEY)
        with self.assertRaises(ValueError):
            api.search(URL, consent=False, key=KEY)
        with self.assertRaises(ValueError):
            api.search(URL, consent=True)
        for disabled in ("0", "invalid"):
            os.environ["SEARCHAPI_MONTHLY_LIMIT"] = disabled
            self.assertEqual(api.search(URL, consent=True, key=KEY)["state"], "unavailable")
        self.send.assert_not_called()
        self.assertEqual(self.usage("searchapi")["used"], 0)

    def test_restart_and_month_rollover(self):
        os.environ["SEARCHAPI_MONTHLY_LIMIT"] = "1"
        december = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        january = datetime(2027, 1, 1, tzinfo=timezone.utc)
        with patch.object(monthly_usage, "_utc_now", return_value=december):
            self.assertEqual(api.search(URL, consent=True, key=KEY)["state"], "ok")
            # Run the app's startup migration again against the same database.
            with patch.object(db, "connect", self.connect), patch.object(db, "ensure_dirs"):
                db.init_db()
            self.assertEqual(self.usage("searchapi")["reset"], "2027-01-01")
            self.assertEqual(api.search(URL, consent=True, key=KEY)["state"], "unavailable")
        with patch.object(monthly_usage, "_utc_now", return_value=january):
            self.assertEqual(self.usage("searchapi")["used"], 0)
            self.assertEqual(api.search(URL, consent=True, key=KEY)["state"], "ok")
            self.assertEqual(self.usage("searchapi")["reset"], "2027-02-01")
        with closing(self.connect()) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM reverse_search_monthly_usage").fetchone()[0], 2)
        self.assertEqual(self.send.call_count, 2)

    def test_concurrent_searches_cannot_exceed_limit(self):
        os.environ["SEARCHAPI_MONTHLY_LIMIT"] = "8"
        with ThreadPoolExecutor(max_workers=16) as workers:
            states = list(workers.map(lambda _: api.search(URL, consent=True, key=KEY)["state"], range(30)))
        self.assertEqual(states.count("ok"), 8)
        self.assertEqual(states.count("unavailable"), 22)
        self.assertEqual(self.send.call_count, 8)
        self.assertEqual(self.usage("searchapi")["used"], 8)

    def test_percent_and_warning_begin_at_80_percent(self):
        os.environ["SEARCHAPI_MONTHLY_LIMIT"] = "5"
        for _ in range(3):
            api.search(URL, key=KEY, consent=True)
        self.assertFalse(self.usage("searchapi")["warning"])
        api.search(URL, key=KEY, consent=True)
        card = self.usage("searchapi")
        self.assertEqual((card["percentage"], card["remaining"], card["warning"]), (80, 1, True))

    def test_saucenao_api_error_status_and_no_consent(self):
        for status in (1, -1):
            self.send.return_value = response({"header": {"status": status}})
            result = providers.saucenao_search(b"public image", api_key=KEY)
            self.assertIn(f"API status {status}", result[0]["metadata"]["error"])
        providers.run_multi_search(b"private image", consent=False, api_keys={"saucenao": KEY})
        self.assertEqual(self.send.call_count, 2)

    def test_malformed_empty_and_secret_echo_responses(self):
        self.send.return_value = response({"visual_matches": []})
        self.assertEqual(api.search(URL, key=KEY, consent=True)["state"], "ok")
        self.send.return_value = response({"error": KEY})
        self.assertEqual(api.search(URL, key=KEY, consent=True)["state"], "error")
        self.send.return_value = response({"visual_matches": [
            {"link": "javascript:alert(1)"}, {"link": LINK + KEY}, {"link": LINK, "title": KEY},
        ]})
        result = api.search(URL, key=KEY, consent=True)
        self.assertEqual(len(result["results"]), 1)
        self.assertNotIn(KEY, str(result))


class URLFormTests(QuotaFixture):
    def setUp(self):
        super().setUp()
        app = Flask(__name__, template_folder=str(ROOT / "templates"))
        app.config.update(SECRET_KEY="test-only", TESTING=True)
        app.register_blueprint(url_search.routes)

        @app.get("/image/<image_id>/analysis")
        def image_analysis(image_id):
            with closing(self.connect()) as conn:
                return render_template("_url_search.html", url_panel=url_search.panel(conn, image_id),
                                       image={"id": image_id})

        self.client = app.test_client()
        self.path = "/analysis/sample/url-search"
        self.client.get("/image/sample/analysis")
        with self.client.session_transaction() as session:
            token = session["url_search_token"]
        self.form = dict(url_search_token=token, url_consent="on", public_image_url=URL, provider_key=KEY)

    def test_consent_key_csrf_and_vault_image_required(self):
        for field in ("public_image_url", "url_consent", "provider_key"):
            self.client.post(self.path, data={**self.form, field: ""})
        self.assertEqual(self.client.post(self.path, data={**self.form, "url_search_token": "bad"}).status_code, 403)
        self.assertEqual(self.client.post("/analysis/missing/url-search", data=self.form).status_code, 404)
        self.send.assert_not_called()
        self.assertEqual(self.usage("searchapi")["used"], 0)

    def test_cached_result_audit_history_and_deletion(self):
        response_1 = self.client.post(self.path, data=self.form)
        self.assertEqual(response_1.status_code, 303)
        self.client.post(self.path, data=self.form)
        page = self.client.get(response_1.location)
        self.assertIn(LINK, page.text)
        self.assertNotIn(KEY, page.text)
        self.send.assert_called_once()
        with closing(self.connect()) as conn:
            self.assertTrue(db.verify_audit(conn)["ok"])
            self.assertNotIn(KEY, str(list(conn.iterdump())))
            conn.execute("DELETE FROM images")
            self.assertEqual(url_search.history(conn, "sample"), [])
        self.assertEqual(self.usage("searchapi")["used"], 1)

    def test_retired_provider_is_hidden_rejected_and_preserved(self):
        retired = "openwebninja"
        with closing(self.connect()) as conn:
            conn.execute(
                "INSERT INTO public_url_search VALUES ('sample', ?, 'old', 0, '2026-06-01', 'archive.example', 'digest', '{}')",
                (retired,),
            )
            db.append_audit(conn, "user", f"reverse.{retired}.requested", {"image_id": "sample"})
        with patch.object(db, "connect", self.connect), patch.object(db, "ensure_dirs"):
            db.init_db()
        page = self.client.get("/image/sample/analysis")
        self.assertNotIn(retired, page.text.lower())
        self.assertNotIn("archive.example", page.text)
        self.assertEqual(self.client.post(self.path, data={**self.form, "url_provider": retired}).status_code, 400)
        self.send.assert_not_called()
        with closing(self.connect()) as conn:
            self.assertEqual(conn.execute("SELECT provider FROM public_url_search").fetchone()[0], retired)
            self.assertEqual(conn.execute("SELECT action FROM audit").fetchone()[0], f"reverse.{retired}.requested")
            self.assertTrue(db.verify_audit(conn)["ok"])
