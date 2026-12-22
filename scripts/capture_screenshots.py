"""Capture the submission screenshots with headless Chrome over CDP.

Why this script exists: the assignment asks for screenshots of the working system,
and this produces the same set every time without manual clicking.

Requirements: Google Chrome or Edge installed, and the `websocket-client` package
(`pip install websocket-client`). Pillow is NOT needed. Run it with any Python that
has websocket-client.

Usage:
    python scripts/capture_screenshots.py --general <scan_id> --custom <scan_id> --report <report_id>

The app must be running on http://127.0.0.1:5000 with at least one registered image,
one General Scan, one Custom Scan and one evidence package already created.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket  # pip install websocket-client

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
BASE = "http://127.0.0.1:5000"
PORT = 9333

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


class CDP:
    def __init__(self, ws_url: str) -> None:
        self.ws = websocket.create_connection(ws_url, timeout=30)
        self.next_id = 0

    def call(self, method: str, **params):
        self.next_id += 1
        self.ws.send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.next_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        self.ws.close()


def find_chrome() -> str:
    env = os.environ.get("CHROME_PATH")
    if env and Path(env).exists():
        return env
    for path in CHROME_CANDIDATES:
        if Path(path).exists():
            return path
    found = shutil.which("chrome") or shutil.which("google-chrome") or shutil.which("chromium")
    if found:
        return found
    raise SystemExit("Chrome or Edge not found. Set CHROME_PATH.")


def launch(chrome: str, profile: Path) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            chrome,
            "--headless=new",
            f"--remote-debugging-port={PORT}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1400,1000",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=1) as r:
                json.load(r)
            return proc
        except Exception:
            time.sleep(0.2)
    proc.terminate()
    raise SystemExit("Chrome did not open the debugging port")


def new_tab():
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/json/new?about:blank", method="PUT")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)["webSocketDebuggerUrl"]


def post(path: str, data: dict) -> int:
    body = "&".join(f"{k}={v}" for k, v in data.items()).encode()
    req = urllib.request.Request(f"{BASE}{path}", data=body, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as exc:
        return exc.code


class Shot:
    def __init__(self, cdp: CDP) -> None:
        self.cdp = cdp
        self.cdp.call("Page.enable")
        self.cdp.call("Runtime.enable")

    def goto(self, path: str, script: str | None = None, settle: float = 0.9) -> None:
        self.cdp.call("Emulation.setDeviceMetricsOverride", width=1400, height=1000,
                      deviceScaleFactor=1, mobile=False)
        self.cdp.call("Page.navigate", url=BASE + path)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                state = self.cdp.call(
                    "Runtime.evaluate",
                    expression="document.readyState",
                    returnByValue=True,
                )["result"].get("value")
            except Exception:
                state = None
            if state == "complete":
                break
            time.sleep(0.2)
        time.sleep(settle)
        if script:
            self.cdp.call("Runtime.evaluate", expression=script, awaitPromise=True)
            time.sleep(0.7)

    def save(self, name: str) -> Path:
        height = self.cdp.call(
            "Runtime.evaluate",
            expression="Math.max(document.body.scrollHeight, document.documentElement.scrollHeight)",
            returnByValue=True,
        )["result"]["value"]
        height = int(min(max(height + 20, 800), 6000))
        self.cdp.call("Emulation.setDeviceMetricsOverride", width=1400, height=height,
                      deviceScaleFactor=1, mobile=False)
        time.sleep(0.5)
        png = self.cdp.call("Page.captureScreenshot", format="png", captureBeyondViewport=True)["data"]
        path = OUT / name
        path.write_bytes(base64.b64decode(png))
        return path


CUSTOM_FORM_JS = """
(() => {
  const custom = document.querySelector('input[name="mode"][value="custom"]');
  if (custom) { custom.click(); }
  const social = document.querySelector('input[name="sources"][value="social"]');
  if (social) { social.click(); }
  const all = document.querySelectorAll('input[name="images"]');
  all.forEach(box => { if (!box.checked) box.click(); });
  window.dispatchEvent(new Event('change', {bubbles: true}));
  return 'ok';
})()
"""

HANDOFF_JS = """
(() => {
  const consent = document.querySelector('input[name="consent"]');
  if (consent && !consent.checked) consent.click();
  const who = document.querySelector('input[name="complainant"], textarea[name="complainant"]');
  if (who) {
    who.value = 'Ayesha Khan (demo complainant)';
    who.dispatchEvent(new Event('input', {bubbles: true}));
  }
  const form = document.querySelector('form[action*="handoff"]');
  if (!form) return 'no form';
  form.requestSubmit();
  return 'submitted';
})()
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--general", required=True, help="General Scan id")
    ap.add_argument("--custom", required=True, help="Custom Scan id")
    ap.add_argument("--report", required=True, help="Evidence report id")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="wallet-shots-"))
    proc = launch(find_chrome(), profile)
    made: list[Path] = []
    try:
        cdp = CDP(new_tab())
        shot = Shot(cdp)

        shot.goto("/")
        made.append(shot.save("01_vault.png"))

        shot.goto("/audit")
        made.append(shot.save("02_audit_verified.png"))

        post("/audit/tamper", {})
        time.sleep(0.6)
        shot.goto("/audit")
        made.append(shot.save("03_audit_tampered.png"))
        post("/audit/undo", {})

        shot.goto(f"/scan/{args.general}", settle=1.4)
        made.append(shot.save("04_scan_general.png"))

        shot.goto("/scan", script=CUSTOM_FORM_JS)
        made.append(shot.save("05_custom_scope.png"))

        shot.goto(f"/scan/{args.custom}", settle=1.4)
        made.append(shot.save("06_custom_results.png"))

        shot.goto(f"/report/{args.report}", settle=1.2)
        made.append(shot.save("07_evidence_package.png"))

        shot.goto(f"/report/{args.report}", script=HANDOFF_JS, settle=1.5)
        made.append(shot.save("08_nccia_handoff.png"))

        shot.goto("/benchmarks", settle=1.2)
        made.append(shot.save("09_benchmarks.png"))

        cdp.close()
    finally:
        proc.terminate()
        time.sleep(0.5)
        shutil.rmtree(profile, ignore_errors=True)

    for path in made:
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size // 1024} KB")
    print(f"{len(made)} screenshots written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
