"""Preserve posted JPEGs from NASA's public Flickr Commons album."""
import hashlib
import html
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "docs/real_world_audit"
ALBUM = "https://www.flickr.com/photos/nasacommons/albums/72157649059305918/"


def fetch(photo_id):
    page = f"https://www.flickr.com/photos/nasacommons/{photo_id}/"
    try:
        response = requests.get(page, timeout=20)
        response.raise_for_status()
        if "no known copyright restrictions" not in response.text.lower():
            return None
        match = re.search(r'property="og:image" content="(https://live\.staticflickr\.com/[^"]+)"',
                          response.text)
        if not match:
            match = re.search(r'https://live\.staticflickr\.com/\d+/' + photo_id
                              + r'_[a-f0-9]+_b\.jpg', response.text)
            if not match:
                return None
            url = match.group()
        else:
            url = html.unescape(match.group(1))
        posted = requests.get(url, timeout=20)
        posted.raise_for_status()
        raw = posted.content
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "JPEG":
                return None
            dimensions = list(img.size)
            metadata = {key: bool(img.info.get(key)) for key in ("xmp", "icc_profile", "comment")}
            metadata["exif"] = bool(img.getexif())
        image_id = f"flickr_{photo_id}"
        filename = f"{image_id}.jpg"
        (OUT / "images" / filename).write_bytes(raw)
        return dict(id=image_id, category="social_flickr", filename=filename,
                    original_filename=url.rsplit("/", 1)[-1], source_page=page,
                    downloaded_url=url, attribution="NASA on The Commons",
                    license="No known copyright restrictions (Flickr page)",
                    label="camera", dimensions=dimensions, metadata_present=metadata,
                    label_confidence="NASA archive caption; platform JPEG, upstream processing unknown",
                    download_date=datetime.now(timezone.utc).date().isoformat(),
                    sha256=hashlib.sha256(raw).hexdigest())
    except (requests.RequestException, OSError):
        return None


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    page = requests.get(ALBUM, timeout=20)
    page.raise_for_status()
    ids = list(dict.fromkeys(re.findall(r"/photos/nasacommons/(\d+)", page.text)))
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = [r for r in pool.map(fetch, ids[:14]) if r][:10]
    (OUT / "social_dataset.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} posted Flickr JPEGs")


if __name__ == "__main__":
    main()
