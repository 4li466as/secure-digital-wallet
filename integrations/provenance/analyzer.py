"""Image provenance analysis: C2PA Content Credentials, metadata, AI indicators.

This module is the Python counterpart of the Origin Lens capability set,
implemented with the official ``c2pa-python`` library instead of the
Origin Lens Rust/iOS stack.  Origin Lens is GPL-3.0; no its source code
is copied here.  The C2PA library is Apache-2.0/MIT.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

from PIL import Image, ExifTags

from analysis.analysis_status import OK, UNAVAILABLE, make

MODEL_LABEL = "C2PA / Content Credentials (c2pa-python) + Pillow metadata"
COMPONENT_NAME = "provenance"

# Keywords that, when found in EXIF software, XMP, or C2PA claim generator,
# indicate an AI generator or editor.  Mirrors the Origin Lens known list
# but kept as data, not copied code.
AI_KEYWORDS = (
    "midjourney", "dall-e", "dalle", "stable diffusion", "stability.ai",
    "firefly", "adobe firefly", "imagen", "openai", "runway", "leonardo",
    "bing image creator", "copilot", "microsoft designer", "nightcafe",
    "dreamstudio", "craiyon", "starryai", "wombo", "ideogram", "canva ai",
    "generative ai", "ai generated", "ai-generated", "diffusion model",
    "text-to-image", "gemini", "bard", "vertex ai", "synthid", "comfyui",
    "automatic1111", "fooocus", "sora", "pika",
)

AI_DIGITAL_SOURCE_TYPES = (
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
)


def dependency_status() -> tuple[bool, str]:
    try:
        import c2pa  # noqa: F401
    except Exception as exc:
        return False, f"c2pa-python is not installed: {type(exc).__name__}: {exc}"
    return True, ""


def _exif_all(image: Image.Image) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        exif = image.getexif()
        if exif:
            nested = exif.get_ifd(0x8769)
            for tag, value in {**exif, **nested}.items():
                if tag in (0x8769, 0x8825):
                    continue
                name = ExifTags.TAGS.get(tag, f"Tag{tag}")
                if isinstance(value, bytes):
                    out[name] = f"<{len(value)} bytes>"
                else:
                    out[name] = str(value)
            # GPS IFD
            try:
                gps = exif.get_ifd(0x8825)
                if gps:
                    out["GPSInfo"] = "present (coordinates withheld)"
            except Exception:
                pass
    except Exception as exc:
        out["_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _embedded_thumbnail(image: Image.Image) -> dict[str, Any]:
    info: dict[str, Any] = {"present": False}
    try:
        exif = image.getexif()
        # An empty primary IFD can still link to a thumbnail in IFD1.
        # JPEGInterchangeFormat (0x0201) + length (0x0202)
        thumbnail_ifd = exif.get_ifd(-1)
        jif = thumbnail_ifd.get(0x0201)
        jif_len = thumbnail_ifd.get(0x0202)
        if jif is not None and jif_len:
            info["present"] = True
            info["offset"] = int(jif)
            info["length"] = int(jif_len)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _icc(image: Image.Image) -> dict[str, Any]:
    raw = image.info.get("icc_profile")
    if not raw:
        return {"present": False}
    return {"present": True, "size_bytes": len(raw)}


def _metadata(raw_bytes: bytes, image: Image.Image) -> dict[str, Any]:
    info_keys = sorted(str(k) for k in image.info.keys())
    xmp = None
    try:
        xmp = image.getxmp() if hasattr(image, "getxmp") else None
    except Exception as exc:
        xmp = {"_error": f"{type(exc).__name__}: {exc}"}
    exif = _exif_all(image)
    embedded_thumb = _embedded_thumbnail(image)
    icc = _icc(image)
    png_chunks = sorted(image.text) if image.format == "PNG" else []
    # JPEG comment
    jpeg_comment = None
    if image.format == "JPEG":
        jpeg_comment = image.info.get("comment")
        if isinstance(jpeg_comment, (bytes, bytearray)):
            try:
                jpeg_comment = jpeg_comment.decode("utf-8", "replace")
            except Exception:
                jpeg_comment = str(jpeg_comment)
    # IPTC
    iptc = None
    try:
        from PIL import JpegImagePlugin
        if image.format == "JPEG":
            iptc = image.info.get("iptc")
    except Exception:
        iptc = None
    if iptc is not None and not isinstance(iptc, (str, dict, list)):
        try:
            iptc = str(iptc)
        except Exception:
            iptc = None

    # AI indicator scan over text metadata
    text_blob = ""
    try:
        text_blob += " " + " ".join(str(v) for v in exif.values())
    except Exception:
        pass
    try:
        text_blob += " " + str(xmp) if xmp else ""
    except Exception:
        pass
    if jpeg_comment:
        text_blob += " " + str(jpeg_comment)
    if image.info.get("software"):
        text_blob += " " + str(image.info.get("software"))
    low = text_blob.lower()
    ai_hits = [kw for kw in AI_KEYWORDS if kw in low]

    return {
        "format": image.format or "",
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "file_size_bytes": len(raw_bytes),
        "info_keys": info_keys,
        "exif": exif,
        "exif_tag_count": len(exif),
        "xmp": xmp,
        "icc_profile": icc,
        "png_text_chunks": png_chunks,
        "jpeg_comment": jpeg_comment,
        "iptc": iptc,
        "embedded_thumbnail": embedded_thumb,
        "ai_indicator_hits": ai_hits,
    }


def _c2pa(raw_bytes: bytes, image: Image.Image, workdir: Path) -> dict[str, Any]:
    import c2pa
    result: dict[str, Any] = {
        "present": False,
        "valid": None,
        "validation_state": "",
        "signature_valid": None,
        "content_hash_valid": None,
        "signing_credential_trusted": None,
        "certificate_expired": None,
        "validation_failures": [],
        "signer_name": "",
        "signed_at": "",
        "manifests": [],
        "active_manifest": None,
        "signer": {},
        "claim_generator": "",
        "actions": [],
        "ingredients": [],
        "assertions": [],
        "ai_indicators": [],
        "digital_source_types": [],
        "validation_results": None,
    }
    # Write bytes to a temp file for Reader (file-based)
    tmp = workdir / "provenance_source.bin"
    tmp.write_bytes(raw_bytes)
    fmt = "image/jpeg" if (raw_bytes[:2] == b"\xff\xd8") else (
        "image/png" if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n" else "image/webp")
    try:
        fobj = open(str(tmp), "rb")
        reader = c2pa.Reader(fmt, fobj)
    except Exception as exc:
        try:
            fobj.close()
        except Exception:
            pass
        # Try path-based
        try:
            reader = c2pa.Reader(str(tmp))
            fobj = None
        except Exception as exc2:
            msg = str(exc2) or str(exc)
            if "ManifestNotFound" in msg or "no JUMBF" in msg:
                return result  # not present, not an error
            result["error"] = f"{type(exc2).__name__}: {exc2}"
            return result
    try:
        result["present"] = True
        try:
            result["validation_state"] = str(reader.get_validation_state())
        except Exception:
            result["validation_state"] = ""
        # c2pa-python 0.39 returns True from Reader.is_valid even when the
        # validation state is "Invalid" (for example on tampered or expired
        # manifests), so derive validity from the validation state instead.
        state = result["validation_state"].strip().lower()
        result["valid"] = {"valid": True, "trusted": True, "invalid": False}.get(state)
        try:
            vr = reader.get_validation_results()
            result["validation_results"] = vr
        except Exception:
            result["validation_results"] = None
        # active manifest
        try:
            am = reader.get_active_manifest()
            result["active_manifest"] = am
            if isinstance(am, dict):
                cg = am.get("claim_generator", "") or ""
                if not cg:
                    info = am.get("claim_generator_info") or []
                    if info and isinstance(info[0], dict):
                        cg = " ".join(str(x) for x in (info[0].get("name"), info[0].get("version")) if x)
                result["claim_generator"] = cg
                result["signer"] = am.get("signature_info", {}) or {}
                result["actions"] = []
                for a in (am.get("assertions") or []):
                    if isinstance(a, dict) and a.get("label", "").startswith("c2pa.actions"):
                        data = a.get("data", {})
                        for act in (data.get("actions") or []):
                            result["actions"].append(act)
                            if isinstance(act, dict) and act.get("digitalSourceType"):
                                result["digital_source_types"].append(str(act["digitalSourceType"]))
                result["ingredients"] = am.get("ingredients") or []
                result["assertions"] = [a.get("label") for a in (am.get("assertions") or [])
                                       if isinstance(a, dict)]
                # digital source type
                for a in (am.get("assertions") or []):
                    if isinstance(a, dict):
                        data = a.get("data", {})
                        if isinstance(data, dict):
                            dst = data.get("digitalSourceType") or data.get("digital_source_type")
                            if dst:
                                result["digital_source_types"].append(str(dst))
        except Exception as exc:
            result["manifest_error"] = f"{type(exc).__name__}: {exc}"
        # AI indicators from C2PA
        ai_hits = []
        cg = (result["claim_generator"] or "").lower()
        for kw in AI_KEYWORDS:
            if kw in cg:
                ai_hits.append(kw)
        for dst in result["digital_source_types"]:
            if any(t in dst for t in AI_DIGITAL_SOURCE_TYPES):
                ai_hits.append(dst)
        for ing in result["ingredients"]:
            if isinstance(ing, dict):
                title = str(ing.get("title", "")).lower()
                for kw in AI_KEYWORDS:
                    if kw in title:
                        ai_hits.append(kw)
        result["ai_indicators"] = sorted(set(ai_hits))
        # signer name
        si = result["signer"] or {}
        result["signer_name"] = si.get("common_name") or si.get("issuer") or ""
        result["signed_at"] = si.get("time") or ""
        # validation failure summary
        failures = []
        vr = result["validation_results"]
        if isinstance(vr, dict):
            amv = vr.get("activeManifest") or vr.get("active_manifest") or {}
            for f in (amv.get("failure") or []):
                if isinstance(f, dict):
                    failures.append(f.get("code", ""))
        result["validation_failures"] = failures
        # Separate the cryptographic claim signature from signer trust and from
        # the image/assertion hashes. c2pa reports each as its own result code.
        success_codes: list[str] = []
        if isinstance(vr, dict):
            amv = vr.get("activeManifest") or vr.get("active_manifest") or {}
            success_codes = [str(s.get("code", "")) for s in (amv.get("success") or [])
                             if isinstance(s, dict)]
        sig_ok = "claimSignature.validated" in success_codes
        sig_fail = any(f.startswith("claimSignature.") for f in failures)
        result["signature_valid"] = True if (sig_ok and not sig_fail) else (False if sig_fail else None)
        content_fail = any("mismatch" in f for f in failures if f.startswith("assertion."))
        content_ok = "assertion.dataHash.match" in success_codes
        result["content_hash_valid"] = False if content_fail else (True if content_ok else None)
        lower = [str(f).lower() for f in failures]
        if "signingCredential.untrusted" in failures:
            result["signing_credential_trusted"] = False
        elif "signingCredential.trusted" in success_codes:
            result["signing_credential_trusted"] = True
        if "signingCredential.expired" in failures:
            result["certificate_expired"] = True
        elif "claimSignature.insideValidity" in success_codes:
            result["certificate_expired"] = False
    finally:
        try:
            reader.close()
        except Exception:
            pass
        try:
            fobj.close()
        except Exception:
            pass
    return result


def _synthid_status() -> dict[str, Any]:
    # No genuine SynthID verification library is available in Python.
    return {
        "available": False,
        "method": "none",
        "reason": ("SynthID verification is not available: no genuine compatible "
                   "implementation is installed. Only C2PA/XMP/EXIF indicators "
                   "are reported; pixel-based SynthID detection is not performed."),
    }


def analyze(raw_bytes: bytes, image: Image.Image, workdir: Path) -> dict[str, Any]:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ok, reason = dependency_status()
    if not ok:
        return make(COMPONENT_NAME, UNAVAILABLE, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cpu", reason=reason)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as original:
            original.load()
            meta = _metadata(raw_bytes, original)
        c2pa_info = _c2pa(raw_bytes, image, workdir)
        # Merge AI indicators from C2PA into metadata hits
        all_hits = sorted(set((meta.get("ai_indicator_hits") or []) +
                              (c2pa_info.get("ai_indicators") or [])))
        meta["ai_indicator_hits"] = all_hits
        data = {
            "metadata": meta,
            "c2pa": c2pa_info,
            "synthid": _synthid_status(),
            "ai_indicators": all_hits,
            "disclaimer": ("Missing C2PA information is not proof of authenticity. "
                           "Cryptographic provenance (C2PA) is distinct from "
                           "pixel-based AI detection. EXIF alone cannot reliably "
                           "identify AI-generated images."),
        }
        return make(COMPONENT_NAME, OK, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cpu", data=data)
    except Exception as exc:
        return make(COMPONENT_NAME, UNAVAILABLE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cpu",
                    reason=f"{type(exc).__name__}: {exc}")


def component(raw_bytes: bytes, image: Image.Image, workdir: Path, **kwargs: Any) -> dict[str, Any]:
    return analyze(raw_bytes, image, workdir)


def status() -> dict[str, Any]:
    ok, reason = dependency_status()
    return {"available": ok, "model": MODEL_LABEL, "device": "cpu", "reason": reason}
