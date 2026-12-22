"""Verify detector outputs via the real Flask upload and analysis UI in Chrome."""
from contextlib import closing
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import tempfile
import threading

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/real_world_audit/ai_model_evaluation"


def main():
    sys.path.insert(0, str(ROOT))
    evidence = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    evidence.mkdir(parents=True, exist_ok=True)
    sample = next(r for r in json.loads((OUT / "test_community.json").read_text(encoding="utf-8"))["rows"]
                  if r["generator"] == "Adobe Firefly" and r["probability"] >= 0.5)
    if "--flux" in sys.argv:
        archive = ROOT / "docs/ai_detection_improvement"
        manifest = json.loads((archive / "final_manifest.json").read_text(encoding="utf-8"))
        sample = next(r for r in manifest if r["id"] == "final_166")
        scores = json.loads((archive / "scores_final_community.json").read_text())["rows"]
        sample["probability"] = next(r["score"] for r in scores if r["sha256"] == sample["sha256"])
    with tempfile.TemporaryDirectory(prefix="sdw-ai-browser-") as folder:
        os.environ.update(WALLET_DATA_DIR=folder, WALLET_MODELS_DIR=str(ROOT / "data/models"),
                          WALLET_ANALYSIS_DIR=str(Path(folder) / "analysis"),
                          WALLET_FAISS_DIR=str(Path(folder) / "faiss"), HF_HUB_OFFLINE="1")
        for name in ("WALLET_PASSWORD", "WALLET_SECRET_KEY", "WALLET_COOKIE_SECURE"):
            os.environ.pop(name, None)
        from app import app

        with make_server("127.0.0.1", 0, app, threaded=True) as server:
            base = f"http://127.0.0.1:{server.server_port}"
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(channel="chrome", headless=True,
                                                         args=["--no-proxy-server"])
                    page = browser.new_page(viewport={"width": 1280, "height": 900})
                    page.set_default_timeout(180000)
                    page.set_default_navigation_timeout(180000)
                    errors = []
                    failed_requests = []
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                    page.on("requestfailed", lambda request: failed_requests.append({
                        "url": request.url, "failure": request.failure,
                    }))
                    password = secrets.token_urlsafe(20)
                    assert page.request.post(base + "/setup", form={"password": password, "confirm": password}).ok
                    assert page.goto(base).ok
                    source = ROOT / sample["path"]
                    page.locator("input[name=image]").set_input_files(source)
                    page.get_by_role("button", name="Register to vault").click()
                    page.get_by_role("link", name="Analyze").click()
                    page.get_by_role("button", name="Run integrated analysis").click()
                    card = page.locator("section.card").filter(has=page.get_by_role(
                        "heading", name="General AI-generated image detection"))
                    card.get_by_role("heading", name="CommunityForensics", exact=True).wait_for()
                    text = card.inner_text()
                    assert "UniversalFakeDetect baseline" in text
                    assert f"{sample['probability']:.4f}" in text
                    page.wait_for_load_state("networkidle")
                    card.screenshot(path=evidence / "browser_model_results.png",
                                    style=".topbar { position: static !important; }")
                    image_id = page.url.split("/")[-2]
                    with closing(sqlite3.connect(Path(folder) / "app.db")) as conn:
                        saved, = conn.execute("SELECT result_json FROM image_analysis WHERE image_id=?",
                                              (image_id,)).fetchone()
                    result = json.loads(saved)
                    from analysis.ai_assessment import MODEL_COMPONENTS
                    expected = (*MODEL_COMPONENTS, "openfake_ai_detection")
                    models = [r for r in result["components"] if r["name"] in expected]
                    assert {m["name"] for m in models} == set(expected) and all(m["state"] == "ok" for m in models)
                    assert all(m["device"] == "cpu" and m["data"]["checkpoint_sha256"] for m in models)
                    if models[0]["data"]["label"] != models[1]["data"]["label"]:
                        assert "disagree" in text
                    assert result["image"]["sha256"] == sample["sha256"]
                    assert result["ai_assessment"]["label"] in text
                    assert "CommunityForensics and Detectra ensemble" in text
                    assert result["ai_ensemble"]["score"] is not None
                    assert "Extended ensemble" in text and result["ai_extended"]["assessment"] in text
                    assert "Detectra OpenFake" in text and f"{models[-1]['data']['fake_probability']:.6f}" in text
                    if "--flux" in sys.argv:
                        assert result["ai_ensemble"]["assessment"] == "Inconclusive"
                        assert result["ai_extended"]["assessment"] == "Likely AI-generated"
                        assert result["ai_extended"]["agreement"] == "disagree"
                        assert "AI alert decisions disagree" in text
                    assert "Processing time" in text and "Checkpoint SHA-256" in text
                    (evidence / "browser_model_results.json").write_text(json.dumps({
                        "source_id": sample["id"], "source_generator": sample["generator"],
                        "saved_components": models, "assessment": result["ai_assessment"],
                        "ensemble": result["ai_ensemble"],
                        "extended": result["ai_extended"],
                        "rendered_summary": text, "browser_errors": errors, "failed_requests": failed_requests,
                    }, indent=2), encoding="utf-8")
                    browser.close()
                    assert not errors and not failed_requests, (errors, failed_requests)
            finally:
                server.shutdown()
                worker.join()
    print("Chrome upload, full investigation, detector scores and persistence verified.")


if __name__ == "__main__":
    main()
