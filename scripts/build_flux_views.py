"""Paired manipulation tests on every historical FLUX image and systematic camera controls."""
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_ai_robustness_views import encoded, views
from scripts.score_flux import OUT, records


def alterations(rgb, page):
    yield "png", "png", encoded(rgb, "PNG")
    for quality in (85, 30):
        yield f"jpeg_q{quality}", "jpg", encoded(rgb, "JPEG", quality=quality, subsampling=2)
    for name, fmt, raw in views(rgb, page):
        if name != "webp_q80":
            yield name, fmt, raw


def main():
    final = records("final")
    flux = [r for r in final if r["generator"] == "FLUX"]
    camera = [r for r in final if r["label"] == "camera"]
    parents = flux + [camera[i * len(camera) // len(flux)] for i in range(len(flux))]
    output = OUT / "views"
    output.mkdir(exist_ok=True)
    manifest = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 960, "height": 740}, device_scale_factor=1)
        for row in parents:
            original = ROOT / row["path"]
            assert hashlib.sha256(original.read_bytes()).hexdigest() == row["sha256"]
            with Image.open(original) as im:
                rgb = im.convert("RGB")
            for name, fmt, raw in alterations(rgb, page):
                path = output / f"{row['id']}_{name}.{fmt}"
                path.write_bytes(raw)
                manifest.append(dict(id=path.stem, parent_id=row["id"], parent_sha256=row["sha256"],
                                     label=row["label"], generator=row["generator"], variant=name,
                                     source_model=row["source_model"], sha256=hashlib.sha256(raw).hexdigest(),
                                     path=path.relative_to(ROOT).as_posix()))
        browser.close()
    (OUT / "views.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(manifest)} views of {len(parents)} parents")


if __name__ == "__main__":
    main()
