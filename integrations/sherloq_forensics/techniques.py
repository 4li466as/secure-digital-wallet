"""Digital image forensics: ELA, noise analysis, JPEG compression analysis.

The techniques follow the menu of the open-source Sherloq project
(https://github.com/GuidoBartoli/sherloq, GPL-3.0).  Sherloq is GPL-3.0, so
no Sherloq source code is copied into this project; the techniques are
implemented independently here with Pillow, NumPy and OpenCV.

None of these indicators proves manipulation.  A high error level, unusual
noise or a suspicious JPEG quality can all occur in untouched images, and a
careful forger can hide them.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, JpegImagePlugin

MODEL_LABEL = "Sherloq-style forensic techniques (independent implementation)"

DISCLAIMER = ("Forensic indicators are clues for a human analyst. They do not prove "
              "manipulation, and their absence does not prove authenticity.")

# ITU-T T.81 Annex K luminance table (quality 50 in the IJG scaling).
_STD_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

_ZIGZAG = [
    (0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2),
    (2, 1), (3, 0), (4, 0), (3, 1), (2, 2), (1, 3), (0, 4), (0, 5),
    (1, 4), (2, 3), (3, 2), (4, 1), (5, 0), (6, 0), (5, 1), (4, 2),
    (3, 3), (2, 4), (1, 5), (0, 6), (0, 7), (1, 6), (2, 5), (3, 4),
    (4, 3), (5, 2), (6, 1), (7, 0), (7, 1), (6, 2), (5, 3), (4, 4),
    (3, 5), (2, 6), (1, 7), (2, 7), (3, 6), (4, 5), (5, 4), (6, 3),
    (7, 2), (7, 3), (6, 4), (5, 5), (4, 6), (3, 7), (4, 7), (5, 6),
    (6, 5), (7, 4), (7, 5), (6, 6), (5, 7), (6, 7), (7, 6), (7, 7),
]

_SAMPLING = {0: "4:4:4 (no chroma subsampling)", 1: "4:2:2", 2: "4:2:0"}


def _cv2():
    """Import OpenCV on demand so a missing cv2 never crashes the app."""
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError(
            f"OpenCV (cv2) is not installed: {type(exc).__name__}: {exc}") from exc
    return cv2


def dependency_status() -> tuple[bool, str]:
    try:
        import cv2  # noqa: F401
    except Exception as exc:
        return False, f"OpenCV (cv2) is not installed: {type(exc).__name__}: {exc}"
    return True, ""


def status() -> dict[str, Any]:
    ok, reason = dependency_status()
    return {"available": ok, "model": MODEL_LABEL, "device": "cpu", "reason": reason}


def _ijg_table(quality: int) -> np.ndarray:
    q = max(1, min(100, int(quality)))
    scale = 5000 // q if q < 50 else 200 - 2 * q
    table = np.floor((_STD_LUMA * scale + 50) / 100.0)
    return np.clip(table, 1, 255)


def estimate_jpeg_quality(table_zigzag: list[int]) -> int | None:
    """Best IJG quality match for a luminance quantization table."""
    if not table_zigzag or len(table_zigzag) < 64:
        return None
    matrix = np.zeros((8, 8), dtype=np.float32)
    for idx, (r, c) in enumerate(_ZIGZAG):
        matrix[r, c] = float(table_zigzag[idx])
    best_q, best_err = None, None
    for q in range(1, 101):
        err = float(np.abs(_ijg_table(q) - matrix).mean())
        if best_err is None or err < best_err:
            best_q, best_err = q, err
    return best_q


def error_level_analysis(image: Image.Image, quality: int = 90,
                         amplify: int = 20) -> tuple[Image.Image, dict[str, Any]]:
    """ELA: re-save at a fixed JPEG quality and visualise the absolute error."""
    rgb = image.convert("RGB")
    buffer = io.BytesIO()
    rgb.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")
    original = np.asarray(rgb, dtype=np.int16)
    difference = np.abs(original - np.asarray(recompressed, dtype=np.int16)).astype(np.float32)
    visual = np.clip(difference * amplify, 0, 255).astype(np.uint8)
    stats = {
        "quality": quality,
        "amplify": amplify,
        "mean_abs_error": round(float(difference.mean()), 3),
        "max_abs_error": round(float(difference.max()), 3),
        "p99_abs_error": round(float(np.percentile(difference, 99)), 3),
    }
    return Image.fromarray(visual, "RGB"), stats


def noise_analysis(image: Image.Image, amplify: int = 8) -> tuple[Image.Image, dict[str, Any]]:
    """Noise residual: difference between the image and a 3x3 median estimate."""
    cv2 = _cv2()
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    median = cv2.medianBlur(gray, 3)
    residual = gray.astype(np.float32) - median.astype(np.float32)
    visual = np.clip(residual * amplify + 128.0, 0, 255).astype(np.uint8)
    stats = {
        "amplify": amplify,
        "noise_std": round(float(residual.std()), 3),
        "noise_mean_abs": round(float(np.abs(residual).mean()), 3),
        "high_noise_fraction": round(float((np.abs(residual) >= 8).mean()), 4),
    }
    return Image.fromarray(visual, "L"), stats


def bit_plane_analysis(image: Image.Image) -> dict[str, Any]:
    """Bit-plane analysis of the grayscale image.

    Each of the 8 bit planes is extracted and its energy and entropy are
    reported.  Manipulation or compression can leave traces in the low-order
    planes.  An independent implementation (no Sherloq code copied).
    """
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    planes = {}
    energies = []
    for bit in range(8):
        plane = ((gray >> bit) & 1).astype(np.uint8)
        energy = float(plane.mean())
        # Shannon entropy of the plane (binary, so <= 1 bit).
        p = plane.mean()
        entropy = 0.0
        if 0.0 < p < 1.0:
            entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        planes[f"bit_{bit}"] = {
            "energy": round(energy, 4),
            "entropy": round(float(entropy), 4),
        }
        energies.append(energy)
    # Visualise the four least significant bit planes stacked.
    try:
        vis = np.zeros((gray.shape[0], gray.shape[1], 3), dtype=np.uint8)
        for i, bit in enumerate(range(4)):
            vis[:, :, i % 3] = np.maximum(vis[:, :, i % 3],
                                          ((gray >> bit) & 1).astype(np.uint8) * 255)
        # store not saved here; caller may save if needed
        visual = Image.fromarray(vis, "RGB")
    except Exception:
        visual = None
    return {
        "planes": planes,
        "low_bit_energy": round(float(np.mean(energies[:4])), 4),
        "high_bit_energy": round(float(np.mean(energies[4:])), 4),
        "note": ("Low-order bit planes can reveal compression or editing traces. "
                 "This is an independent reimplementation, not original Sherloq."),
        "_visual": visual,
    }


def frequency_analysis(image: Image.Image) -> dict[str, Any]:
    """2D FFT magnitude spectrum summary.

    Reports the share of energy in high frequencies.  Independent
    implementation.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    # Resize to a manageable square for FFT.
    h, w = gray.shape
    size = min(256, h, w)
    if size < 16:
        return {"available": False, "reason": "image too small"}
    from PIL import Image as _I
    small = _I.fromarray(gray.astype(np.uint8)).resize((size, size), _I.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    f = np.fft.fftshift(np.fft.fft2(arr))
    mag = np.abs(f)
    total = float(mag.sum()) + 1e-12
    # high-frequency region: outer ring beyond radius size/4
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size // 2, size // 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    high = mag[r > size / 4]
    high_energy = float(high.sum()) / total
    # spectral flatness (Wiener entropy) - higher means noisier spectrum
    flatness = float(np.exp(np.mean(np.log(mag + 1e-12))) / (np.mean(mag) + 1e-12))
    return {
        "high_frequency_energy_ratio": round(high_energy, 4),
        "spectral_flatness": round(flatness, 4),
        "fft_size": size,
        "note": ("Frequency-domain indicators are clues only; JPEG compression "
                 "strongly affects high-frequency content."),
    }


def color_analysis(image: Image.Image) -> dict[str, Any]:
    """Per-channel statistics and inter-channel correlation."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    channels = {}
    for idx, name in enumerate(("R", "G", "B")):
        c = arr[:, :, idx]
        channels[name] = {
            "mean": round(float(c.mean()), 2),
            "std": round(float(c.std()), 2),
            "min": int(c.min()),
            "max": int(c.max()),
        }
    # correlation R-G, R-B, G-B
    flat = arr.reshape(-1, 3)
    corr = {}
    for i, a in enumerate("RGB"):
        for j, b in enumerate("RGB"):
            if j <= i:
                continue
            x = flat[:, i] - flat[:, i].mean()
            y = flat[:, j] - flat[:, j].mean()
            denom = (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-12)
            corr[f"{a}-{b}"] = round(float((x * y).sum() / denom), 4)
    # saturation (HSV)
    try:
        import colorsys
        hsv = np.asarray(image.convert("HSV"), dtype=np.float32)
        sat_mean = float(hsv[:, :, 1].mean())
    except Exception:
        sat_mean = float("nan")
    return {
        "channels": channels,
        "correlation": corr,
        "saturation_mean": round(sat_mean, 2) if sat_mean == sat_mean else None,
        "note": ("Color statistics describe the image; they are not proof of "
                 "manipulation."),
    }


def splicing_analysis(image: Image.Image, grid: int = 4) -> dict[str, Any]:
    """Noise-consistency across a grid of blocks.

    Computes the noise residual std for each block; a large spread suggests
    splicing.  Independent implementation.
    """
    cv2 = _cv2()
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    bh, bw = max(1, h // grid), max(1, w // grid)
    block_noise = []
    for gy in range(grid):
        for gx in range(grid):
            block = gray[gy * bh:(gy + 1) * bh, gx * bw:(gx + 1) * bw]
            if block.size == 0:
                continue
            med = cv2.medianBlur(block, 3)
            resid = block.astype(np.float32) - med.astype(np.float32)
            block_noise.append(float(resid.std()))
    arr = np.asarray(block_noise, dtype=np.float32)
    return {
        "grid": grid,
        "block_noise_std": [round(float(x), 3) for x in block_noise],
        "noise_std_mean": round(float(arr.mean()), 3) if arr.size else 0.0,
        "noise_std_spread": round(float(arr.std()), 3) if arr.size else 0.0,
        "max_min_ratio": round(float(arr.max() / (arr.min() + 1e-6)), 3) if arr.size else 0.0,
        "note": ("Inconsistent noise across regions can indicate splicing, but "
                 "compression and lighting also affect it."),
    }


def resampling_detection(image: Image.Image) -> dict[str, Any]:
    """Heuristic resampling detection via FFT periodicity.

    Upsampling or resampling can introduce periodic peaks in the spectrum.
    Reports the top peak-to-median ratio.  Independent implementation.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    size = 256
    from PIL import Image as _I
    small = _I.fromarray(gray.astype(np.uint8)).resize((size, size), _I.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    f = np.abs(np.fft.fftshift(np.fft.fft2(arr)))
    # exclude DC
    f[size // 2, size // 2] = 0
    median = float(np.median(f))
    peak = float(f.max())
    ratio = peak / (median + 1e-12)
    return {
        "peak_to_median_ratio": round(ratio, 2),
        "suspicious": bool(ratio > 50),
        "note": ("A very high peak-to-median ratio may indicate periodic "
                 "resampling; JPEG and textures can also cause peaks."),
    }


def copy_move_detection(image: Image.Image) -> dict[str, Any]:
    """ORB-based copy-move (self-duplication) detection.

    Finds ORB keypoints and matches them within the same image; pairs that
    are spatially separated are counted as possible copy-move.  Independent
    implementation.
    """
    cv2 = _cv2()
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    orb = cv2.ORB_create(nfeatures=1000)
    kp, des = orb.detectAndCompute(gray, None)
    if des is None or len(kp) < 10:
        return {"keypoints": len(kp) if kp else 0, "duplicate_pairs": 0,
                "note": "Too few keypoints for copy-move analysis."}
    points = np.array([point.pt for point in kp], dtype=np.float32)
    dx = points[:, None, 0] - points[None, :, 0]
    dy = points[:, None, 1] - points[None, :, 1]
    eligible = (dx * dx + dy * dy > 30 ** 2).astype(np.uint8)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.match(des, des, mask=eligible)
    # Require mutual nearest neighbours with similar binary descriptors.
    distance_limit = 32
    nearest = {m.queryIdx: m.trainIdx for m in matches if m.distance <= distance_limit}
    pairs = sum(a < b and nearest.get(b) == a for a, b in nearest.items())
    return {
        "keypoints": len(kp),
        "raw_matches": len(matches),
        "duplicate_pairs": pairs,
        "descriptor_distance_limit": distance_limit,
        "note": ("Many spatially separated duplicate keypoints may indicate "
                 "copy-move, but textures and patterns also produce them."),
    }


def jpeg_analysis(raw_bytes: bytes, image: Image.Image) -> dict[str, Any]:
    """Report container format, JPEG quantization tables and a ghost scan."""
    info: dict[str, Any] = {
        "container_format": "unknown",
        "is_jpeg": raw_bytes[:2] == b"\xff\xd8",
    }
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        info["container_format"] = "PNG"
    elif raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        info["container_format"] = "WebP"
    elif info["is_jpeg"]:
        info["container_format"] = "JPEG"

    if info["is_jpeg"]:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as jpeg:
                tables = getattr(jpeg, "quantization", None) or {}
                info["quantization_tables"] = len(tables)
                if 0 in tables:
                    info["luminance_table"] = list(tables[0])
                    info["estimated_save_quality"] = estimate_jpeg_quality(list(tables[0]))
                try:
                    sampling = JpegImagePlugin.get_sampling(jpeg)
                    info["chroma_subsampling"] = _SAMPLING.get(sampling, f"code {sampling}")
                except Exception:
                    info["chroma_subsampling"] = "unknown"
                info["progressive"] = bool(jpeg.info.get("progressive"))
        except Exception as exc:
            info["jpeg_error"] = f"{type(exc).__name__}: {exc}"
    else:
        info["estimated_save_quality"] = None
        info["note"] = ("Not a JPEG file: no JPEG quantization table is present. "
                        "The ghost scan below still re-compresses the pixels.")

    # JPEG ghost scan: which re-save quality reproduces the pixels most closely?
    try:
        thumb = image.convert("RGB")
        thumb.thumbnail((256, 256), Image.BILINEAR)
        reference = np.asarray(thumb, dtype=np.float32)
        errors: dict[str, float] = {}
        for quality in (50, 60, 70, 75, 80, 85, 90, 95):
            buffer = io.BytesIO()
            thumb.save(buffer, "JPEG", quality=quality)
            buffer.seek(0)
            candidate = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
            errors[str(quality)] = round(float(((candidate - reference) ** 2).mean()), 3)
        info["ghost_mean_squared_error"] = errors
        best = min(errors, key=lambda key: errors[key])
        info["ghost_min_error_quality"] = int(best)
    except Exception as exc:
        info["ghost_error"] = f"{type(exc).__name__}: {exc}"
    return info


def metadata_overview(raw_bytes: bytes, image: Image.Image) -> dict[str, Any]:
    with Image.open(io.BytesIO(raw_bytes)) as original:
        original_format = original.format
    return {
        "format": original_format or "",
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "file_size_bytes": len(raw_bytes),
        "icc_profile_present": bool(image.info.get("icc_profile")),
        "info_keys": sorted(str(key) for key in image.info.keys()),
    }


def run_all(raw_bytes: bytes, image: Image.Image, workdir: Path) -> dict[str, Any]:
    """Run ELA, noise and JPEG analyses; save visual outputs in ``workdir``."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    ela_image, ela_stats = error_level_analysis(image)
    noise_image, noise_stats = noise_analysis(image)
    ela_path = workdir / "forensics_ela.png"
    noise_path = workdir / "forensics_noise.png"
    ela_image.save(ela_path)
    noise_image.save(noise_path)

    bitplane_data = bit_plane_analysis(image)
    bitplane_visual = bitplane_data.pop("_visual", None)
    bitplane_path = None
    if bitplane_visual is not None:
        bitplane_path = workdir / "forensics_bitplanes.png"
        bitplane_visual.save(bitplane_path)

    freq_data = frequency_analysis(image)
    color_data = color_analysis(image)
    splice_data = splicing_analysis(image)
    resample_data = resampling_detection(image)
    copymove_data = copy_move_detection(image)

    artifacts = {"ela": ela_path.name, "noise": noise_path.name}
    if bitplane_path is not None:
        artifacts["bitplanes"] = bitplane_path.name

    techniques_list = ["Error Level Analysis", "Noise residual analysis",
                       "JPEG quantization-table analysis", "JPEG ghost (re-compression) scan",
                       "Bit-plane analysis", "Frequency (FFT) analysis",
                       "Color analysis", "Splicing (noise-consistency) analysis",
                       "Resampling detection", "Copy-move (ORB) detection",
                       "Container/metadata overview"]
    return {
        "ela": ela_stats,
        "noise": noise_stats,
        "jpeg": jpeg_analysis(raw_bytes, image),
        "bitplanes": bitplane_data,
        "frequency": freq_data,
        "color": color_data,
        "splicing": splice_data,
        "resampling": resample_data,
        "copy_move": copymove_data,
        "metadata_overview": metadata_overview(raw_bytes, image),
        "artifacts": artifacts,
        "techniques": techniques_list,
        "reference": ("Technique selection follows GuidoBartoli/sherloq (GPL-3.0). "
                      "These are independent implementations; no Sherloq code is included."),
        "disclaimer": DISCLAIMER,
    }


def component(raw_bytes: bytes, image: Image.Image, workdir: Path,
              exif: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a status component for the orchestrator."""
    import time
    from analysis.analysis_status import OK, UNAVAILABLE, make
    t0 = time.perf_counter()
    ok, reason = dependency_status()
    if not ok:
        return make("forensics", UNAVAILABLE, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cpu", reason=reason)
    try:
        data = run_all(raw_bytes, image, workdir)
        if exif is not None:
            data["exif"] = {k: v for k, v in exif.items() if k != "raw_tags"}
        return make("forensics", OK, elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, device="cpu", data=data)
    except Exception as exc:
        return make("forensics", UNAVAILABLE,
                    elapsed_ms=(time.perf_counter() - t0) * 1000,
                    model=MODEL_LABEL, reason=f"{type(exc).__name__}: {exc}")
