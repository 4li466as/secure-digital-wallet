"""Check the post-audit CPU UI in Chrome using a disposable browser-test vault."""
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/real_world_audit"
MESSAGE = "CUDA unavailable — no compatible NVIDIA GPU detected."
PORT = 5087
BASE = f"http://127.0.0.1:{PORT}"


def main():
    data = Path(tempfile.mkdtemp(prefix="sdw-cpu-browser-"))
    benchmarks = data / "benchmarks"
    benchmarks.mkdir(exist_ok=True)
    for name in ("kernel_check_20261218T001901Z.json", "kernel_check_20261209T232018Z.json"):
        shutil.copyfile(ROOT / "data" / "benchmarks" / name, benchmarks / name)
    env = {
        **os.environ,
        "WALLET_DATA_DIR": str(data), "WALLET_MODELS_DIR": str(ROOT / "data/models"),
        "WALLET_PORT": str(PORT), "HF_HUB_OFFLINE": "1",
    }
    for variable in ("WALLET_PASSWORD", "WALLET_SECRET_KEY", "WALLET_COOKIE_SECURE"):
        env.pop(variable, None)
    failures, pages = [], []
    with subprocess.Popen([sys.executable, "app.py"], cwd=ROOT, env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
        try:
            for _ in range(100):
                try:
                    requests.get(BASE, timeout=1)
                    break
                except requests.RequestException:
                    if proc.poll() is not None:
                        raise RuntimeError("Flask startup failed")
                    time.sleep(0.2)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page(viewport={"width": 1400, "height": 950})
                page.on("pageerror", lambda exc: failures.append(str(exc)))
                page.on("console", lambda msg: failures.append(msg.text) if msg.type == "error" else None)
                password = secrets.token_urlsafe(20)
                response = page.request.post(BASE + "/setup",
                                             form={"password": password, "confirm": password})
                assert response.ok
                for route in ("/", "/scan", "/benchmarks"):
                    assert page.goto(BASE + route).ok
                    assert page.get_by_text(MESSAGE, exact=False).count() == 1
                    pages.append(route)
                assert page.get_by_text("execution unverified", exact=False).count() == 1
                assert page.get_by_text("historical GPU result", exact=False).count() == 1
                assert page.get_by_text("46851.8", exact=True).count() == 0
                page.screenshot(path=OUT / "screenshots/cpu_benchmarks.png", full_page=True)
                selected = ["fresh_openai_image.png", "ai_003.png", "real_001.jpg",
                            "edit_01.jpg", next((OUT / "images").glob("flickr_*.jpg")).name]
                observations = []
                for name in selected:
                    assert page.goto(BASE).ok
                    page.locator("input[name=image]").set_input_files(OUT / "images" / name)
                    page.get_by_role("button", name="Register to vault").click()
                    link = page.locator("a[href$='/analysis']").filter(has_text="Analyze")
                    row = page.locator("article.tile").filter(has_text=name).filter(has=link)
                    assert row.count() == 1, name
                    detail = row.get_by_role("link", name="Analyze").get_attribute("href")
                    image_id = detail.split("/")[2]
                    response = page.request.post(BASE + f"/analysis/{image_id}/run",
                                                 form={"enable_provenance": "on"})
                    assert response.ok
                    assert page.goto(BASE + detail).ok
                    page.locator("img[alt='image preview']").scroll_into_view_if_needed()
                    assert page.locator("img[alt='image preview']").evaluate("im => im.complete && im.naturalWidth > 0")
                    card = page.locator("section.card").filter(has=page.get_by_role("heading", name="Image provenance", exact=False))
                    text = card.inner_text()
                    expected_format = "PNG" if name.endswith(".png") else "JPEG"
                    assert f"{expected_format} ·" in text
                    if name.startswith("fresh_"):
                        for expected in ("OpenAI Media Service", "Signature valid", "Content hash valid", "C2PA present"):
                            assert expected in text
                        for width in (1400, 768, 390):
                            page.set_viewport_size({"width": width, "height": 950})
                            card.screenshot(path=OUT / f"screenshots/fresh_c2pa_{width}.png")
                        page.set_viewport_size({"width": 1400, "height": 950})
                    observations.append({"filename": name, "format": expected_format,
                                         "provenance_section": text})
                assert not failures, failures
                browser.close()
        finally:
            proc.terminate()

    (OUT / "browser_cpu_followup.json").write_text(json.dumps({
        "runtime_routes": pages, "images": observations, "browser_errors": failures,
        "mislabeled_kernel_timing_hidden": True, "historical_gpu_label_visible": True,
    }, indent=2), encoding="utf-8")
    print("CPU Chrome checks passed")


if __name__ == "__main__":
    main()
