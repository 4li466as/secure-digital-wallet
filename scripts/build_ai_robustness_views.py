"""Create linked transformations of a fixed, score-blind test subset."""
import base64
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/ai_detection_improvement"


def encoded(image, fmt, **kwargs):
    buf = io.BytesIO()
    image.save(buf, fmt, **kwargs)
    return buf.getvalue()


def views(rgb, page):
    w, h = rgb.size
    resized = rgb.resize((max(1, int(w * .55)), max(1, int(h * .55))), Image.Resampling.LANCZOS)
    yield "resize_55pct", "png", encoded(resized, "PNG")
    yield "jpeg_q55", "jpg", encoded(rgb, "JPEG", quality=55, subsampling=2)
    margin_x, margin_y = int(w * .175), int(h * .175)
    crop = rgb.crop((margin_x, margin_y, w - margin_x, h - margin_y))
    yield "center_crop_65pct", "png", encoded(crop, "PNG")
    yield "webp_q80", "webp", encoded(rgb, "WEBP", quality=80)
    social = rgb.copy()
    social.thumbnail((720, 720), Image.Resampling.LANCZOS)
    with Image.open(io.BytesIO(encoded(social, "JPEG", quality=60, subsampling=2))) as intermediate:
        yield "social_720_double_jpeg", "jpg", encoded(intermediate, "JPEG", quality=30, subsampling=2)
    original = base64.b64encode(encoded(rgb, "PNG")).decode("ascii")
    page.set_content(
        '<main style="width:840px;height:640px;display:grid;place-items:center;background:#202124">'
        f'<img style="max-width:812px;max-height:612px" src="data:image/png;base64,{original}"></main>'
    )
    page.locator("img").evaluate("(image) => image.decode()")
    yield "chrome_screenshot", "png", page.locator("main").screenshot()


def main():
    final = json.loads((OUT / "final_manifest.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in final:
        groups[row["generator"]].append(row)
    camera = groups.pop("Camera photographs")
    photos = [camera[i * len(camera) // 12] for i in range(12)]
    ai = [images[0] for images in groups.values()]
    ai += [images[1] for images in groups.values() if len(images) > 1][:max(0, 12 - len(ai))]
    variant_dir = OUT / "variants"
    variant_dir.mkdir(exist_ok=True)
    rows = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 960, "height": 740}, device_scale_factor=1)
        for source in photos + ai:
            with Image.open(ROOT / source["path"]) as im:
                rgb = im.convert("RGB")
            for variant, suffix, raw in views(rgb, page):
                name = f"{source['id']}_{variant}.{suffix}"
                path = variant_dir / name
                path.write_bytes(raw)
                rows.append(dict(id=path.stem, parent_id=source["id"], parent_sha256=source["sha256"],
                                 path=path.relative_to(ROOT).as_posix(), variant=variant, label=source["label"],
                                 generator=source["generator"], sha256=hashlib.sha256(raw).hexdigest()))
        browser.close()
    (OUT / "robustness_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Robustness images", len(rows), "parents", len(photos + ai))


if __name__ == "__main__":
    main()
