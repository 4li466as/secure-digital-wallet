"""Forensic metadata extraction for matched candidate images.

Only metadata that the authorised source already exposes is read. GPS
coordinates are detected but never displayed or exported as coordinates;
sensitive location data stays behind a flag for authorised evidence handling.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ExifTags

from .config import utc_now_iso
from .hashing import sha256_file

GPS_IFD = 0x8825
EDITOR_HINTS = ("photoshop", "gimp", "lightroom", "paint", "snapseed",
                "editor", "canva", "deepfake", "faceswap")


def _tag_name(tag: int) -> str:
    return ExifTags.TAGS.get(tag, f"Tag{tag}")


def extract(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    info: dict[str, Any] = {
        "source_file": path.name,
        "evidence_sha256": "",
        "collected_at": utc_now_iso(),
        "exif_present": False,
        "camera_make": "",
        "camera_model": "",
        "software": "",
        "datetime_original": "",
        "datetime": "",
        "gps_present": False,
        "raw_tags": {},
        "flags": [],
        "limitations": ("Metadata cannot establish uploader identity or current location, and it "
                        "can be edited or stripped by the platform or by any intermediary."),
    }
    try:
        info["evidence_sha256"] = sha256_file(path)
    except OSError:
        info["flags"].append("evidence file unreadable")

    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                info["exif_present"] = True
                nested = exif.get_ifd(0x8769)
                for tag, value in {**exif, **nested}.items():
                    name = _tag_name(tag)
                    if tag == GPS_IFD or name == "GPSInfo":
                        info["gps_present"] = True
                        continue
                    if tag == 0x8769:
                        continue
                    if isinstance(value, bytes):
                        continue
                    value = str(value)
                    info["raw_tags"][name] = value
                info["camera_make"] = str(exif.get(271, "") or "")
                info["camera_model"] = str(exif.get(272, "") or "")
                info["software"] = str(exif.get(305, "") or "")
                info["datetime"] = str(exif.get(306, "") or "")
                info["datetime_original"] = str(nested.get(36867) or exif.get(36867) or "")
                try:
                    gps = exif.get_ifd(GPS_IFD)
                    if gps:
                        info["gps_present"] = True
                except Exception:
                    pass
    except Exception as exc:
        info["flags"].append(f"metadata could not be parsed: {exc}")

    flags = info["flags"]
    if not info["exif_present"]:
        flags.append("no EXIF metadata (stripped or never present)")
    if not (info["datetime_original"] or info["datetime"]):
        flags.append("capture timestamp missing")
    if not (info["camera_make"] or info["camera_model"]):
        flags.append("camera make/model missing")
    if info["software"]:
        low = info["software"].lower()
        if any(hint in low for hint in EDITOR_HINTS):
            flags.append(f"editing software recorded: {info['software']}")
    if info["gps_present"]:
        flags.append("GPS present (restricted: coordinates withheld)")
    dt = info["datetime_original"] or info["datetime"]
    if dt and info["collected_at"]:
        # EXIF uses "YYYY:MM:DD HH:MM:SS"; compare lexicographically on the date part only
        exif_date = dt.split(" ")[0].replace(":", "-")
        collected_date = info["collected_at"].split("T")[0]
        if exif_date > collected_date:
            flags.append("capture timestamp is later than collection time (inconsistent)")

    return info
