"""Run the CPU image correctness matrix with genuine MPI and known fixtures."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from PIL.TiffImagePlugin import IFDRational

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integrations.insightface_detection import detector as faces
from wallet import candidate_detection, forensics, hashing, search
from wallet.config import utc_now_iso


def run(directory):
    portrait = ROOT / "tests/fixtures/face_wikimedia_audrey_hepburn.jpg"
    query = ImageOps.exif_transpose(Image.open(portrait)).convert("RGB")
    query.thumbnail((512, 512))
    location = directory / "registered.jpg"
    query.save(location, quality=94)
    query = Image.open(location).convert("RGB")
    fingerprints = [{"id": "portrait", "sha256": hashing.sha256_file(location),
                     "phash": hashing.phash64(location)}]

    x0, y0, x1, y1 = faces.detect(query)["faces"][0]["bbox"]
    edited = query.copy()
    face = query.crop((x0, y0, x1, y1))
    shifted = ImageOps.mirror(face)
    mask = Image.new("L", face.size)
    ImageDraw.Draw(mask).ellipse((4, 4, face.width - 5, face.height - 5), fill=225)
    edited.paste(shifted, (x0, y0), mask.filter(ImageFilter.GaussianBlur(6)))
    exif = Image.Exif()
    exif.update({271: "Synthetic fixture", 272: "CS426", 305: "Fixture Editor",
                 34853: {1: "N", 2: (IFDRational(1), IFDRational(2), IFDRational(3)),
                         3: "E", 4: (IFDRational(4), IFDRational(5), IFDRational(6))}})
    files = {
        "exact_genuine": directory / "exact.jpg",
        "near_recompressed": directory / "near.jpg",
        "manipulated_face": directory / "manipulated.jpg",
        "unrelated": directory / "unrelated.png",
        "missing_metadata": directory / "no_exif.png",
        "synthetic_gps": directory / "gps.jpg",
    }
    files["exact_genuine"].write_bytes(location.read_bytes())
    query.save(files["near_recompressed"], quality=45)
    edited.save(files["manipulated_face"], quality=94)
    unrelated = Image.fromarray(np.random.default_rng(426).integers(0, 256, (256, 256, 3), dtype=np.uint8))
    unrelated.save(files["unrelated"])
    query.save(files["missing_metadata"])
    query.save(files["synthetic_gps"], quality=94, exif=exif.tobytes())

    candidates = [dict(index=index, path=str(path), source_key="surface", source_category="Surface web",
                       source_ref=f"dataset://cs426-correctness/{name}", candidate_kind=name)
                  for index, (name, path) in enumerate(files.items())]
    mpi = search.run_search(candidates, fingerprints, 60, 2)
    expected = set(files) - {"unrelated"}
    matches = {row["candidate_kind"]: row for row in mpi["matches"]}
    no_match = search.run_search([dict(candidates[3], index=0)], fingerprints, 60, 2)
    scored = candidate_detection.assess([str(files[k]) for k in ("exact_genuine", "manipulated_face", "unrelated")], 50)
    scores = {Path(row["path"]).name: {k: v for k, v in row.items() if k != "path"} for row in scored["scores"]}
    meta = forensics.extract(files["missing_metadata"])
    gps = forensics.extract(files["synthetic_gps"])
    checks = {
        "real_mpi_two_ranks": mpi["transport"] == "mpi-mpi4py" and mpi["ranks"] == 2 and not mpi["errors"],
        "exact_sha256": matches.get("exact_genuine", {}).get("exact_match") is True,
        "recompressed_near_copy": matches.get("near_recompressed", {}).get("exact_match") is False,
        "all_labeled_matches_and_unrelated_exclusion": set(matches) == expected,
        "independent_no_match_run": no_match["transport"] == "mpi-mpi4py" and not no_match["matches"] and no_match["scanned"] == 1,
        "genuine_and_controlled_face_edit_scored": all(scores[files[k].name]["score"] is not None
                                                        for k in ("exact_genuine", "manipulated_face")),
        "genuine_and_controlled_face_edit_classified_at_fixed_50_percent":
            scores["exact.jpg"]["score"] is not None and scores["manipulated.jpg"]["score"] is not None
            and scores["exact.jpg"]["score"] < 50 <= scores["manipulated.jpg"]["score"],
        "face_free_input_unassessed": scores["unrelated.png"]["score"] is None,
        "missing_metadata_flagged": any(flag.startswith("no EXIF metadata") for flag in meta["flags"]),
        "synthetic_gps_detected_coordinates_withheld": gps["gps_present"] and "GPSInfo" not in gps["raw_tags"],
    }
    return {
        "generated_at": utc_now_iso(),
        "checks": checks,
        "transport": mpi["transport"],
        "model": scored["model_name"],
        "device": scored["device"],
        "classification_threshold_percent": 50,
        "matching_threshold_percent": 60,
        "fixture_description": ("Public-domain photographic portrait. Manipulated control mirrors and feathers "
                                "its own face region. Synthetic GPS and random texture are local controls."),
        "candidate_observations": [
            {"case": name, "sha256": hashing.sha256_file(path), "matched": name in matches,
             "exact": matches.get(name, {}).get("exact_match", False),
             "similarity": hashing.similarity_percent(hashing.phash64(path), fingerprints[0]["phash"]),
             **scores.get(path.name, {})}
            for name, path in files.items()
        ],
        "metadata_flags": {"missing": meta["flags"], "gps": gps["flags"]},
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        result = run(Path(temporary))
    (ROOT / "docs/final_audit/correctness_final.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(not all(result["checks"].values()))
