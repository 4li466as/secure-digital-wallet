"""Exercise the real analysis page in Chrome, without contacting a search provider."""
import hashlib
import json
import secrets
import socket
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
    from scripts.submission_chrome import start
except ImportError:
    sync_playwright = None


ROOT = Path(__file__).resolve().parents[1]
LENS = "https://www.google.com/"
HELP = "On Google, select Search by image and upload your file."


@unittest.skipUnless(sync_playwright, "Install requirements-demo.txt for Chrome tests")
class ManualLensTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="sdw-lens-")
        cls.addClassCleanup(temp.cleanup)
        cls.data = Path(temp.name)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cls.base = f"http://127.0.0.1:{port}"
        server = start(port, cls.data)
        cls.addClassCleanup(server.wait, timeout=15)
        cls.addClassCleanup(server.terminate)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(channel="chrome", headless=True, args=["--no-proxy-server"])
        cls.addClassCleanup(cls.browser.close)
        cls.password = secrets.token_urlsafe(20)
        api = pw.request.new_context(base_url=cls.base)
        cls.addClassCleanup(api.dispose)
        setup = api.post("/setup", form={"password": cls.password, "confirm": cls.password},
                         max_redirects=0, fail_on_status_code=True)
        if setup.status != 302:
            raise RuntimeError(f"Test vault setup returned HTTP {setup.status}")
        fixture = ROOT / "tests/fixtures/c2pa/valid_signed.jpg"
        cls.image_bytes = fixture.read_bytes()
        upload = api.post("/upload", multipart={"image": {"name": fixture.name, "mimeType": "image/jpeg",
                                                          "buffer": cls.image_bytes}},
                          max_redirects=0, fail_on_status_code=True)
        if upload.status != 302:
            raise RuntimeError(f"Test vault upload returned HTTP {upload.status}")
        cls.original, = (cls.data / "vault").iterdir()
        cls.before = hashlib.sha256(cls.original.read_bytes()).digest()

    def check_lens(self, width, saved):
        mobile = width == 390
        context = self.browser.new_context(base_url=self.base, viewport={"width": width, "height": 844},
                                           is_mobile=mobile, has_touch=mobile)
        self.addCleanup(context.close)
        login = context.request.post("/login", form={"password": self.password},
                                     max_redirects=0, fail_on_status_code=True)
        self.assertEqual(login.status, 302)
        page = context.new_page()
        page.goto("/")
        detail = page.get_by_role("link", name="Analyze").get_attribute("href")
        image_id = detail.split("/")[2]
        if saved:
            analysis = context.request.post(f"/analysis/{image_id}/run", form={"enable_provenance": "on"},
                                            max_redirects=0, fail_on_status_code=True)
            self.assertEqual(analysis.status, 302)
            with closing(sqlite3.connect(self.data / "app.db")) as db, db:
                (raw,) = db.execute("SELECT result_json FROM image_analysis WHERE image_id = ?", (image_id,)).fetchone()
                stored = json.loads(raw)
                self.assertNotIn("reverse_image_search", {item["name"] for item in stored["components"]})
                stored["components"].append({"name": "reverse_image_search", "state": "error",
                                             "reason": "Archived provider result"})
                stored["overall"] = "partial"
                db.execute("UPDATE image_analysis SET result_json = ?, status = ? WHERE image_id = ?",
                           (json.dumps(stored), stored["overall"], image_id))
        external = []

        def guard(route):
            request = route.request
            if request.url.startswith(self.base + "/"):
                return route.continue_()
            external.append((request.method, request.url, request.post_data, request.headers.get("referer")))
            # Capture the popup navigation before it leaves Chrome. No external search is run.
            route.fulfill(status=200, content_type="text/html", body="")

        context.route("**/*", guard)
        page.goto(detail, wait_until="networkidle")
        self.assertEqual(page.get_by_role("button", name="Search public URL").count(), 0)
        self.assertEqual(page.locator("[name=reverse_search_consent]").count(), 0)
        self.assertEqual(page.get_by_text("Save Google Lens match links", exact=True).count(), 0)
        for retired in ("serpapi", "searchapi", "saucenao", "archived provider result",
                        "integrated search results", "provider details"):
            self.assertNotIn(retired, page.content().lower())
        download = page.get_by_role("link", name="Download vault image", exact=True)
        self.assertTrue(download.is_visible())
        original = context.request.get(download.get_attribute("href"), fail_on_status_code=True)
        self.assertEqual(original.body(), self.image_bytes)
        self.assertEqual(original.headers["cache-control"], "private, no-store")
        self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        if not mobile:
            for path in ("url-search", "google-lens", "google-lens/save-links"):
                self.assertEqual(context.request.post(f"/analysis/{image_id}/{path}").status, 404)
        button = page.get_by_role("link", name="Search with Google Lens", exact=True)
        self.assertEqual(button.count(), 1)
        self.assertTrue(button.is_visible())
        self.assertTrue(page.get_by_text(HELP, exact=True).is_visible())
        self.assertEqual(button.get_attribute("href"), LENS)
        self.assertEqual(button.get_attribute("target"), "_blank")
        self.assertTrue({"noopener", "noreferrer"} <= set(button.get_attribute("rel").split()))
        self.assertTrue(button.evaluate("a => a.getBoundingClientRect().right <= innerWidth && !a.closest('form')"))
        self.assertEqual(external, [])
        with page.expect_popup() as popup:
            if mobile:
                button.tap()
            else:
                button.click()
        tab = popup.value
        tab.wait_for_load_state()
        self.assertEqual(tab.url, LENS)
        self.assertTrue(tab.evaluate("window.opener === null"))
        self.assertEqual(external, [("GET", LENS, None, None)])
        self.assertEqual(page.url, self.base + detail)
        self.assertEqual(hashlib.sha256(self.original.read_bytes()).digest(), self.before)
        if not mobile:
            # The first visit loads CPU model status and can exceed Chrome's 30 s default.
            page.goto("/analysis", wait_until="domcontentloaded", timeout=120_000)
            self.assertTrue(page.get_by_text("Manual image upload", exact=True).is_visible())
            self.assertEqual(page.get_by_role("region", name="Reverse image search usage").count(), 0)

    def test_desktop_before_analysis(self):
        self.check_lens(1400, saved=False)

    def test_mobile_with_reverse_search_section(self):
        self.check_lens(390, saved=True)
