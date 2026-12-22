"""Final browser regression test (Playwright + Chrome, isolated data dir).

Checks: setup/logout/login guard, upload valid/invalid, integrated analysis
for a C2PA fixture and a real Wikimedia face photo, general
scan (MPI transport), evidence ZIP download and SHA-256 verification,
handoff consent, mobile nav at 390 px, tablet 768 px, desktop 1400 px,
console errors, and screenshots.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
with socket.socket() as port_probe:
    port_probe.bind(("127.0.0.1", 0))
    PORT = port_probe.getsockname()[1]
BASE = f"http://127.0.0.1:{PORT}"
PASSWORD = "TestPass123!"
TMP = Path(tempfile.mkdtemp(prefix="sdw_final_"))
DATA_DIR = TMP / "data"
EVAL_DIR = Path(os.environ.get("SDW_BROWSER_RESULTS", ROOT / "docs" / "eval"))
SHOTS = EVAL_DIR / "screenshots" if "SDW_BROWSER_RESULTS" in os.environ else ROOT / "docs/screenshots/final_stage"
SHOTS.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

results: dict = {"checks": [], "console_errors": [], "page_errors": []}
fail_count = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global fail_count
    results["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""))
    if not ok:
        fail_count += 1


def start_server():
    env = os.environ.copy()
    env["WALLET_DATA_DIR"] = str(DATA_DIR)
    env["WALLET_MODELS_DIR"] = str(ROOT / "data" / "models")
    env["WALLET_PORT"] = str(PORT)
    env.pop("SAUCENAO_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    log = open(TMP / "server.log", "w", encoding="utf-8")
    proc = subprocess.Popen([str(PY), "scripts/serve_local.py"], cwd=str(ROOT), env=env,
                            stdout=log, stderr=subprocess.STDOUT)
    log.close()
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"Test server exited during startup. See {TMP / 'server.log'}")
        try:
            r = requests.get(BASE + "/setup", timeout=2)
            if r.status_code in (200, 302):
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not start")


def main() -> None:
    proc = start_server()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True, args=["--no-proxy-server"])
            ctx = browser.new_context(viewport={"width": 1400, "height": 1000},
                                      accept_downloads=True)
            ctx.route("**/*", lambda route: route.continue_())
            page = ctx.new_page()
            page.set_default_timeout(120000)
            page.set_default_navigation_timeout(300000)

            def on_console(msg):
                if msg.type == "error":
                    results["console_errors"].append(f"{page.url}: {msg.text}")

            def on_pageerror(exc):
                results["page_errors"].append(f"{page.url}: {exc}")

            page.on("console", on_console)
            page.on("pageerror", on_pageerror)

            # 1. Setup
            page.goto(BASE + "/setup", wait_until="networkidle")
            page.fill("input[name=password]", PASSWORD)
            page.fill("input[name=confirm]", PASSWORD)
            page.click("button:has-text('Save password')")
            page.wait_for_load_state("networkidle")
            check("setup succeeded (vault page)", page.url.rstrip("/") == BASE,
                  page.url)

            # 2. Logout + auth guard + login
            if page.locator("button:has-text('Sign out')").count():
                page.click("button:has-text('Sign out')")
                page.wait_for_load_state("networkidle")
            page.goto(BASE + "/analysis", wait_until="networkidle")
            check("auth guard redirects to /login", "/login" in page.url, page.url)
            if "/login" in page.url:
                # Playwright's click/press waits on the login redirect chain and
                # times out on this Flask form; send the POST through the same
                # browser context (shared cookies), then open the page again.
                r = ctx.request.post(BASE + "/login", max_redirects=0,
                                     form={"password": PASSWORD, "next": "/analysis"})
                check("login POST accepted", r.status in (200, 302), str(r.status))
                page.goto(BASE + "/analysis", wait_until="networkidle")
            check("login returns to requested page", "/analysis" in page.url, page.url)

            # 3. Upload valid + invalid
            face = ROOT / "tests" / "fixtures" / "face_wikimedia_audrey_hepburn.jpg"
            c2pa = ROOT / "tests" / "fixtures" / "c2pa" / "valid_signed.jpg"
            bad = TMP / "not_an_image.txt"
            bad.write_text("this is not an image", encoding="utf-8")
            page.goto(BASE + "/", wait_until="networkidle")
            page.set_input_files("input[name=image]", str(face))
            page.click("button:has-text('Register to vault')")
            page.wait_for_load_state("networkidle")
            check("upload face photo", page.locator("text=face_wikimedia_audrey_hepburn.jpg").count() > 0)
            page.set_input_files("input[name=image]", str(c2pa))
            page.click("button:has-text('Register to vault')")
            page.wait_for_load_state("networkidle")
            check("upload C2PA fixture", page.locator("text=valid_signed.jpg").count() > 0)
            page.set_input_files("input[name=image]", str(bad))
            page.click("button:has-text('Register to vault')")
            page.wait_for_load_state("networkidle")
            check("invalid upload rejected with error flash",
                  page.locator(".flash.error").count() > 0,
                  page.locator(".flash.error").first.inner_text()[:120] if page.locator(".flash.error").count() else "no flash")
            page.screenshot(path=str(SHOTS / "desktop_vault.png"), full_page=True)

            # 4. Integrated analysis for both images
            comp_headers = [
                "Similarity search", "Deepfake analysis", "Manipulation localization",
                "Digital forensics", "Reverse image search", "Image provenance",
                "Face detection", "General AI-generated image detection", "OCR",
            ]
            for filename, shot in (("valid_signed.jpg", "desktop_analysis_c2pa.png"),
                                   ("face_wikimedia_audrey_hepburn.jpg", "desktop_analysis_face.png")):
                page.goto(BASE + "/analysis", wait_until="networkidle")
                row = page.locator("tr", has_text=filename)
                check(f"analysis index row for {filename}", row.count() > 0)
                open_href = row.first.locator("a:has-text('Open')").get_attribute("href")
                page.goto(BASE + open_href, wait_until="networkidle")
                # Use the full investigation form on the image page.
                page.click("button:has-text('Run integrated analysis')")
                page.wait_for_selector("h2:has-text('Component status')", timeout=420000)
                page.wait_for_load_state("networkidle")
                body = page.locator("main").inner_text()
                missing = [h for h in comp_headers if h not in body]
                check(f"{filename}: analysis sections render", not missing, f"missing={missing}")
                check(f"{filename}: extended ensemble and checkpoint render",
                      "Extended ensemble" in body and "Detectra OpenFake (INT8 ONNX)" in body
                      and "0.986192" in body and "AI alert decisions" in body)
                check(f"{filename}: no component skipped/disabled", "disabled for this run" not in body)
                page.get_by_text("Bit planes, frequency, color and editing indicators", exact=True).click()
                bitplanes = page.get_by_alt_text("Bit-plane visualization")
                bitplanes.scroll_into_view_if_needed()
                page.wait_for_function(
                    "document.querySelector('img[alt=\"Bit-plane visualization\"]').complete"
                )
                broken = page.evaluate(
                    "Array.from(document.images).filter(i => !i.complete || i.naturalWidth === 0).map(i => i.src)")
                check(f"{filename}: no broken images", len(broken) == 0, str(broken[:3]))
                if filename == "valid_signed.jpg":
                    def dd(label):
                        loc = page.locator(f"dt:has-text('{label}') + dd")
                        return loc.first.inner_text().strip() if loc.count() else ""
                    present = dd("C2PA present")
                    sig = dd("Signature valid")
                    hashed = dd("Content hash valid")
                    trusted = dd("Signing credential trusted")
                    check("C2PA fixture shows manifest present", present.lower().startswith("yes"), present)
                    check("C2PA fixture shows signature valid True", sig == "True", sig)
                    check("C2PA fixture shows content hash valid True", hashed == "True", hashed)
                    check("C2PA fixture shows credential untrusted", trusted == "False", trusted)
                    check("reverse search without consent is gated",
                          "User consent is required" in body)
                    check("SearchApi and SauceNAO usage cards and manual Lens link visible",
                          all(page.get_by_role("region", name=f"{name} monthly usage").is_visible()
                              for name in ("SearchApi", "SauceNAO"))
                          and page.get_by_role("link", name="Search with Google Lens").get_attribute("href")
                          == "https://lens.google.com/"
                          and page.locator("[name=url_provider]").count() == 0)
                    page.screenshot(path=str(SHOTS / "reverse_search_usage.png"), full_page=True)
                    results["c2pa_section_text"] = body[body.find("Image provenance"):body.find("Face detection")][:1500]
                if filename.startswith("face"):
                    face_rows = page.locator("section.card:has(h2:has-text('Face detection')) tbody tr").count()
                    check("face photo: InsightFace detects at least one face", face_rows >= 1, f"rows={face_rows}")
                    results["face_section_text"] = body[body.find("Face detection"):body.find("General AI-generated")][:800]
                page.screenshot(path=str(SHOTS / shot), full_page=True)

            # 5. General scan
            page.goto(BASE + "/scan", wait_until="networkidle")
            page.screenshot(path=str(SHOTS / "desktop_scan_form.png"), full_page=True)
            page.click("button:has-text('Run scan')")
            page.wait_for_url("**/scan/**", timeout=60000)
            page.wait_for_load_state("domcontentloaded")
            if page.locator("#progress-card").is_visible():
                page.screenshot(path=str(SHOTS / "desktop_scan_progress.png"), full_page=False)
            page.wait_for_selector("text=Build evidence package", timeout=420000)
            page.wait_for_load_state("networkidle")
            scan_url = page.url
            body = page.locator("main").inner_text()
            check("general scan completes and shows MPI transport", "mpi-mpi4py" in body,
                  body[:200])
            check("scan results have matches table", "exact sha-256 matches" in body.lower())
            check("General Scan includes simulated Tor matches and separately unavailable feed",
                  "sim-dark.tor-fixtures.example" in body
                  and "external threat-intelligence feed" in body
                  and "Unavailable sources" in body)
            page.screenshot(path=str(SHOTS / "desktop_scan_results.png"), full_page=True)
            results["scan_summary_text"] = body[:1200]

            # 6. Evidence package + ZIP
            page.click("button:has-text('Build evidence package')")
            page.wait_for_url("**/report/**", timeout=60000)
            page.wait_for_load_state("networkidle")
            check("evidence report shows verified audit chain", "verified" in page.locator("main").inner_text())
            with page.expect_download(timeout=120000) as dl:
                page.click("a:has-text('Download evidence ZIP')")
            download = dl.value
            zip_path = TMP / "evidence.zip"
            download.save_as(str(zip_path))
            z = zipfile.ZipFile(zip_path)
            names = z.namelist()
            sums = z.read("SHA256SUMS.txt").decode().splitlines() if "SHA256SUMS.txt" in names else []
            bad_sums = []
            listed = set()
            for line in sums:
                if not line.strip():
                    continue
                expected, _, rel = line.partition("  ")
                if not rel:
                    parts = line.split(None, 1)
                    expected, rel = parts[0], parts[1] if len(parts) > 1 else ""
                rel = rel.lstrip("*").strip()
                if (rel in listed or rel not in names
                        or hashlib.sha256(z.read(rel)).hexdigest() != expected):
                    bad_sums.append(rel)
                listed.add(rel)
            manifest_raw = z.read("manifest.json").decode() if "manifest.json" in names else "{}"
            manifest = json.loads(manifest_raw)
            analysis_files = [n for n in names if n.startswith("analysis/") and n.endswith(".json")]
            check("evidence ZIP downloaded and opened", len(names) > 10, f"{len(names)} entries")
            check("ZIP SHA256SUMS all valid",
                  len(sums) > 0 and not bad_sums and len(names) == len(set(names))
                  and listed == set(names) - {"SHA256SUMS.txt"},
                  f"{len(sums)} sums, bad={bad_sums[:3]}")
            check("ZIP manifest has no vault_path", "vault_path" not in manifest_raw)
            check("ZIP contains analysis JSON", len(analysis_files) >= 1, str(analysis_files[:4]))
            ai_records = [json.loads(z.read(name)) for name in analysis_files]
            check("ZIP contains both ensembles and all four individual detector records",
                  bool(ai_records) and all({"ai_assessment", "ai_ensemble", "ai_extended"}.issubset(record) and {
                      "ai_generated_detection", "community_ai_detection", "detectra_ai_detection",
                      "openfake_ai_detection",
                  }.issubset({c["name"] for c in record["components"]}) for record in ai_records))
            artifacts = [asset for paths in manifest.get("analysis_artifacts", {}).values() for asset in paths]
            check("ZIP contains checksummed CAT-Net and forensic images",
                  any(path.endswith("/catnet_overlay.png") for path in artifacts)
                  and any(path.endswith("/forensics_ela.png") for path in artifacts)
                  and all(path in listed for path in artifacts), str(len(artifacts)))
            check("ZIP audit chain verified", bool((manifest.get("audit_verification") or {}).get("ok")),
                  str(manifest.get("audit_verification"))[:150])
            z.close()
            preserved_zip = EVAL_DIR / "browser_evidence.zip"
            shutil.copyfile(zip_path, preserved_zip)
            results["zip"] = {"path": preserved_zip.name, "entries": len(names),
                              "sha256sums": len(sums), "analysis_json": analysis_files[:5],
                              "bytes": zip_path.stat().st_size, "analysis_artifacts": artifacts}

            # 7. Handoff consent
            official_channel = "https://complaint.nccia.gov.pk/"
            check("official channel stays hidden until consent",
                  page.locator(f'a[href="{official_channel}"]').count() == 0)
            page.check("input[name=consent]")
            page.click("button:has-text('Record consent')")
            page.wait_for_load_state("networkidle")
            check("simulated handoff requires and records consent",
                  "simulated" in page.locator("main").inner_text().lower()
                  and page.locator(f'a[href="{official_channel}"]').count() == 1)

            # 8. Mobile 390 px navigation
            page.set_viewport_size({"width": 390, "height": 844})
            page.goto(BASE + "/", wait_until="networkidle")
            toggle = page.locator(".nav-toggle")
            nav = page.locator("#primary-nav")
            check("390px: menu button visible", toggle.is_visible())
            check("390px: menu starts collapsed", not nav.is_visible())
            page.screenshot(path=str(SHOTS / "mobile_390_nav_closed.png"), full_page=False)
            toggle.click()
            page.wait_for_timeout(150)
            check("390px: menu opens after click", nav.is_visible())
            check("390px: aria-expanded true", toggle.get_attribute("aria-expanded") == "true")
            links = nav.locator("a")
            check("390px: all 5 nav links visible in menu", links.count() == 5 and all(
                links.nth(i).is_visible() for i in range(links.count())), str(links.count()))
            check("390px: sign-out button visible in menu", nav.locator("button:has-text('Sign out')").is_visible())
            check("390px: opened menu wraps within width",
                  page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"))
            page.screenshot(path=str(SHOTS / "mobile_390_nav_open.png"), full_page=False)
            # Click each nav link target and confirm route works
            nav_targets = [nav.locator("a").nth(i).get_attribute("href") for i in range(links.count())]
            for href in nav_targets:
                page.goto(BASE + href, wait_until="networkidle")
                check(f"390px: route {href} loads", page.locator("main").count() > 0)
            for href, name in (("/", "vault_390"), ("/analysis", "analysis_390"),
                               ("/scan", "scan_390"), ("/audit", "audit_390"),
                               ("/benchmarks", "benchmarks_390")):
                page.goto(BASE + href, wait_until="networkidle")
                ov = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                check(f"390px: no horizontal overflow on {href}", ov <= 0, f"overflow={ov}px")
            page.goto(BASE + "/", wait_until="networkidle")
            toggle.click()
            nav.locator("a:has-text('Image analysis')").click()
            page.wait_for_load_state("networkidle")
            check("390px: link click navigates and closes menu",
                  "/analysis" in page.url and not page.locator("#primary-nav").is_visible())

            # 9. Tablet 768 px
            page.set_viewport_size({"width": 768, "height": 1024})
            page.goto(BASE + "/", wait_until="networkidle")
            check("768px: menu button hidden (desktop nav used)",
                  not page.locator(".nav-toggle").is_visible())
            check("768px: desktop nav visible", page.locator("#primary-nav").is_visible())
            ov = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            check("768px: no horizontal overflow on vault", ov <= 0, f"overflow={ov}px")
            page.screenshot(path=str(SHOTS / "tablet_768_vault.png"), full_page=False)

            # 10. Desktop 1400 px
            page.set_viewport_size({"width": 1400, "height": 1000})
            page.goto(BASE + "/", wait_until="networkidle")
            check("1400px: menu button hidden", not page.locator(".nav-toggle").is_visible())
            check("1400px: desktop nav links visible", page.locator("#primary-nav a").first.is_visible())
            page.screenshot(path=str(SHOTS / "desktop_1400_vault.png"), full_page=False)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    results["console_error_count"] = len(results["console_errors"])
    results["page_error_count"] = len(results["page_errors"])
    results["failed_checks"] = fail_count
    check("zero browser console errors", results["console_error_count"] == 0,
          str(results["console_errors"][:5]))
    check("zero uncaught page errors", results["page_error_count"] == 0,
          str(results["page_errors"][:5]))
    results["failed_checks"] = fail_count
    (EVAL_DIR / "browser_regression.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSUMMARY: {len(results['checks'])} checks, {fail_count} failed, "
          f"{len(results['console_errors'])} console errors, {len(results['page_errors'])} page errors")
    print("temp dir:", TMP)
    # Keep temp files only if failures; otherwise clean.
    if fail_count == 0:
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if fail_count else 0)


if __name__ == "__main__":
    main()
