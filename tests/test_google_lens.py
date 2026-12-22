"""Exercise the real analysis page in Chrome, without contacting a search provider."""
import hashlib
import secrets
import socket
import tempfile
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
    from scripts.submission_chrome import start
except ImportError:
    sync_playwright = None


ROOT = Path(__file__).resolve().parents[1]
LENS = "https://lens.google.com/"
HELP = "Opens Google Lens. Select your image there to search for visually similar images online."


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
        upload = api.post("/upload", multipart={"image": {"name": fixture.name, "mimeType": "image/jpeg",
                                                          "buffer": fixture.read_bytes()}},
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
        if saved:
            image_id = detail.split("/")[2]
            analysis = context.request.post(f"/analysis/{image_id}/run", form={"enable_reverse_image_search": "on"},
                                            max_redirects=0, fail_on_status_code=True)
            self.assertEqual(analysis.status, 302)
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
        self.assertTrue(page.get_by_role("button", name="Search public URL").is_visible())
        self.assertEqual(page.locator("[name=url_provider]").count(), 0)
        self.assertNotIn("openwebninja", page.content().lower())
        self.assertEqual(page.locator("[name=provider_key]").get_attribute("type"), "password")
        self.assertFalse(page.locator("[name=url_consent]").is_checked())
        self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= innerWidth"))
        if saved:
            notice = page.locator("section.card p.empty").filter(has_text="User consent is required")
            self.assertTrue(notice.is_visible())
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
        self.assertFalse(page.locator("[name=reverse_search_consent]").is_checked())
        self.assertFalse(page.locator("[name=url_consent]").is_checked())
        self.assertEqual(hashlib.sha256(self.original.read_bytes()).digest(), self.before)
        page.reload()
        for provider in ("SearchApi", "SauceNAO"):
            card = page.get_by_role("region", name=f"{provider} monthly usage")
            self.assertIn("0 / 100", card.inner_text())
            self.assertEqual(card.get_by_role("progressbar").get_attribute("value"), "0")
        if not mobile:
            # The first visit loads CPU model status and can exceed Chrome's 30 s default.
            page.goto("/analysis", wait_until="domcontentloaded", timeout=120_000)
            self.assertNotIn("openwebninja", page.content().lower())
            for provider in ("SearchApi", "SauceNAO"):
                self.assertTrue(page.get_by_role("region", name=f"{provider} monthly usage").is_visible())

    def test_desktop_before_analysis(self):
        self.check_lens(1400, saved=False)

    def test_mobile_with_reverse_search_section(self):
        self.check_lens(390, saved=True)
