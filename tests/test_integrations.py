"""Tests for the integrated analysis tools (run from the project root):

    python tests/test_integrations.py

Covers each adapter on its own (FAISS, Sherloq-style forensics, InsightFace,
Self-Blended Images, CAT-Net) and the orchestrator through the Flask app:
no-face image, corrupted image, missing weights, missing/corrupted FAISS
index, optional-tool failure, multiple uploads, evidence package inclusion
and the analysis pages.  Uses a throw-away data directory for the database,
vault and analysis outputs; the downloaded model weights in data/models are
read-only inputs.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

# Isolate database / vault / analysis outputs in a temp directory, but keep
# using the model weights that were downloaded into the project's data/models.
_TMP_DATA = tempfile.mkdtemp(prefix="wallet-integration-test-")
_MODELS = BASE / "data" / "models"
os.environ["WALLET_DATA_DIR"] = _TMP_DATA
for name in ("WALLET_PASSWORD", "WALLET_SECRET_KEY", "WALLET_ANALYSIS_DIR", "WALLET_FAISS_DIR"):
    os.environ.pop(name, None)
os.environ.setdefault("WALLET_MODELS_DIR", str(_MODELS))
os.environ.setdefault("INSIGHTFACE_ROOT", str(_MODELS / "insightface"))
os.environ.setdefault("SBI_WEIGHTS_PATH", str(_MODELS / "FFraw.tar"))
os.environ.setdefault("CATNET_WEIGHTS_PATH", str(_MODELS / "CAT_full_v2.pth.tar"))

from PIL import Image  # noqa: E402

from analysis import analysis_orchestrator, analysis_results  # noqa: E402
from analysis.analysis_orchestrator import component_map  # noqa: E402
from app import app  # noqa: E402
from integrations import common  # noqa: E402
from integrations.catnet import localizer as catnet  # noqa: E402
from integrations.faiss_search import embedder, index as faiss_index  # noqa: E402
from integrations.insightface_detection import detector as insightface  # noqa: E402
from integrations.self_blended import detector as sbi  # noqa: E402
from integrations.sherloq_forensics import techniques  # noqa: E402
from wallet import auth, crypt  # noqa: E402
from wallet.db import connect  # noqa: E402

TEST_PASSWORD = secrets.token_urlsafe(24)

FIXTURE_FACE = BASE / "tests" / "fixtures" / "face_t1.jpg"

# Hashes of the protected MPI and CUDA modules, recorded before integration.
PROTECTED = {
    "wallet/mpi_program.py": "331096d76d00e5628869351e78e17bcc897367ac1b7fe324c115ed1319ea5e85",
    "wallet/detect.py": "8884ffd890c79e80b7524ce8942f9f6aa3645fd1c9b6acf91db05d54d8def937",
    "wallet/scan_core.py": "9f57b72c44483c3755c246d971fb71a00a4814fcaba834dab81942fa372cc039",
    "wallet/search.py": "fd70e5a1d13da76352b5b56126a3fc21b5d5d6f1a00a634beac5c0853f338d2c",
    "scripts/bench_mpi.py": "ab0d6432c8fffc075f6f6247cc40773c696ac7a0bb468d0a6135dc822c8dd6c2",
    "scripts/bench_cuda.py": "e2b3ddc7103bd23aa018ea46270168d4212e2deddc6a767fbebcf3bd7db12f2a",
    "scripts/kernel_check.py": "4e95997e788cf9bbaa9a4644fbab033af85bd0bff2f506e231cf96b0a9646e45",
}


def _gradient_image(seed: int, size: int = 128, fmt: str = "JPEG") -> bytes:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    arr = np.stack([xx * 255 // size, yy * 255 // size,
                    ((np.sin(xx / 9.0) + 1) * 127).astype(np.uint8)], axis=-1)
    arr = np.clip(arr.astype(np.int16) + rng.integers(0, 20, arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, fmt)
    return buf.getvalue()


class AdapterTests(unittest.TestCase):
    def test_insightface_detects_faces(self):
        status = insightface.model_status()
        self.assertTrue(status["available"], status["reason"])
        image = Image.open(FIXTURE_FACE).convert("RGB")
        outcome = insightface.detect(image)
        self.assertGreaterEqual(outcome["count"], 1)
        for face in outcome["faces"]:
            x0, y0, x1, y1 = face["bbox"]
            self.assertTrue(0 <= x0 < x1 <= image.width)
            self.assertTrue(0 <= y0 < y1 <= image.height)
            self.assertGreater(face["det_score"], 0.0)
        self.assertNotIn("recognition", insightface._get_app().models)

    def test_insightface_no_faces(self):
        image = Image.open(io.BytesIO(_gradient_image(3))).convert("RGB")
        self.assertEqual(insightface.detect(image)["count"], 0)

    def test_sbi_predicts_on_real_face(self):
        status = sbi.status()
        self.assertTrue(status["available"], status["reason"])
        image = Image.open(FIXTURE_FACE).convert("RGB")
        faces = insightface.detect(image)["faces"][:2]
        outcome = sbi.classify_faces(image, faces)
        self.assertEqual(outcome["state"], "ok", outcome["reason"])
        data = outcome["data"]
        self.assertIn(data["label"], ("real", "fake"))
        self.assertGreaterEqual(data["fakeness"], 0.0)
        self.assertLessEqual(data["fakeness"], 1.0)
        self.assertGreaterEqual(data["confidence"], 0.5)
        self.assertEqual(len(data["faces"]), len(faces))

    def test_sbi_batch_and_edge_cases(self):
        image = Image.open(FIXTURE_FACE).convert("RGB")
        faces = insightface.detect(image)["faces"][:1]
        no_face = Image.open(io.BytesIO(_gradient_image(4))).convert("RGB")
        results = sbi.classify_batch([
            {"id": "a", "image": image, "faces": faces},
            {"id": "b", "image": no_face, "faces": []},
        ])
        self.assertEqual(results[0]["state"], "ok", results[0]["reason"])
        self.assertEqual(results[1]["state"], "no_faces")
        missing = Path(tempfile.gettempdir()) / "definitely_missing_sbi_weights.tar"
        self.assertFalse(sbi.status(missing)["available"])
        self.assertEqual(sbi.classify_faces(image, faces, weights_path=missing)["state"],
                         "unavailable")

    def test_catnet_localization(self):
        status = catnet.status()
        self.assertTrue(status["available"], status["reason"])
        raw = _gradient_image(7, size=96)
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        workdir = Path(_TMP_DATA) / "catnet_unit"
        outcome = catnet.localize(raw, image, workdir)
        self.assertEqual(outcome["state"], "ok", outcome["reason"])
        data = outcome["data"]
        for key in ("max_probability", "mean_probability", "suspicious_area_fraction"):
            self.assertGreaterEqual(data[key], 0.0)
            self.assertLessEqual(data[key], 1.0)
        for name in data["artifacts"].values():
            self.assertTrue((workdir / name).is_file())
            with Image.open(workdir / name) as art:
                self.assertEqual(art.size, image.size)
        missing = Path(tempfile.gettempdir()) / "definitely_missing_catnet.pth.tar"
        self.assertFalse(catnet.status(missing)["available"])
        self.assertEqual(catnet.localize(raw, image, workdir, weights_path=missing)["state"],
                         "unavailable")

    def test_sherloq_forensics(self):
        jpeg = _gradient_image(9, size=128)
        # re-save at quality 90 so the estimated quality can be checked
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=90)
        jpeg = buf.getvalue()
        workdir = Path(_TMP_DATA) / "sherloq_unit"
        data = techniques.run_all(jpeg, Image.open(io.BytesIO(jpeg)).convert("RGB"), workdir)
        self.assertIn("mean_abs_error", data["ela"])
        self.assertIn("noise_std", data["noise"])
        self.assertTrue(data["jpeg"]["is_jpeg"])
        self.assertEqual(data["jpeg"]["container_format"], "JPEG")
        self.assertEqual(data["jpeg"]["quantization_tables"], 2)
        # the IJG table match is accurate to about +/-2 quality steps
        self.assertGreaterEqual(data["jpeg"]["estimated_save_quality"], 88)
        self.assertLessEqual(data["jpeg"]["estimated_save_quality"], 92)
        self.assertIn("ghost_min_error_quality", data["jpeg"])
        for name in data["artifacts"].values():
            self.assertTrue((workdir / name).is_file())
        self.assertIn("do not prove", data["disclaimer"])
        png = _gradient_image(10, size=64, fmt="PNG")
        png_data = techniques.run_all(png, Image.open(io.BytesIO(png)).convert("RGB"),
                                      workdir)
        self.assertFalse(png_data["jpeg"]["is_jpeg"])
        self.assertEqual(png_data["jpeg"]["container_format"], "PNG")

    def test_faiss_embedder_and_index(self):
        self.assertTrue(embedder.status()["available"])
        face = Image.open(FIXTURE_FACE).convert("RGB")
        small = face.resize((320, 220))
        other = Image.open(io.BytesIO(_gradient_image(11, size=160))).convert("RGB")
        vectors = embedder.embed_images([face, small, other])
        self.assertEqual(vectors.shape, (3, 512))
        self.assertTrue(np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4))
        self.assertGreater(float(vectors[0] @ vectors[1]), 0.8)
        self.assertLess(float(vectors[0] @ vectors[2]), float(vectors[0] @ vectors[1]))

        index = faiss_index
        out = index.rebuild({"a": vectors[0], "b": vectors[1], "c": vectors[2]})
        self.assertEqual(out["indexed"], 3)
        hits = index.search(vectors[0], k=2, exclude_id="a")
        self.assertEqual([h["image_id"] for h in hits], ["b", "c"])
        self.assertGreater(hits[0]["score"], hits[1]["score"])

        index.add_image("d", vectors[2])
        self.assertEqual(index.state()["indexed"], 4)
        self.assertTrue(index.remove_image("d")["removed"])
        self.assertEqual(index.state()["indexed"], 3)
        # persistence: a fresh read sees the same neighbours
        self.assertEqual(index.search(vectors[0], k=1, exclude_id="a")[0]["image_id"], "b")

    def test_faiss_missing_and_corrupted_index(self):
        index = faiss_index
        vector = embedder.embed_image(Image.open(FIXTURE_FACE).convert("RGB"))
        vector_y = embedder.embed_image(Image.open(io.BytesIO(_gradient_image(5, size=96))).convert("RGB"))
        embedding = {"x": vector, "y": vector_y}

        def embed_fn(image_id):
            return embedding[image_id]

        folder = Path(common.FAISS_DIR)
        for path in folder.glob("*"):
            path.unlink()
        self.assertFalse(index.state()["corrupted"])
        out = index.ensure_index(["x"], embed_fn)
        self.assertTrue(out["rebuilt"])
        self.assertEqual(out["added"], ["x"])

        # corrupted index file -> detected and rebuilt
        (folder / "index.faiss").write_bytes(b"not a faiss index")
        self.assertTrue(index.state()["corrupted"])
        with self.assertRaises(index.IndexCorrupted):
            index.search(vector, k=1)
        out = index.ensure_index(["x", "y"], embed_fn)
        self.assertTrue(out["recovered_from_corruption"])
        self.assertEqual(sorted(out["added"]), ["x", "y"])
        self.assertEqual(index.state()["indexed"], 2)
        self.assertFalse(index.state()["corrupted"])

        # corrupted metadata -> rebuilt, deleted image removed
        (folder / "meta.json").write_text("{broken", encoding="utf-8")
        self.assertTrue(index.state()["corrupted"])
        out = index.ensure_index(["x"], embed_fn)
        self.assertTrue(out["recovered_from_corruption"])
        # metadata was unreadable, so the index is rebuilt from the one registered image
        self.assertEqual(out["added"], ["x"])
        self.assertEqual(index.state()["indexed"], 1)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        if not auth.is_configured():
            auth.set_password(TEST_PASSWORD)
        res = cls.client.post("/login", data={"password": TEST_PASSWORD})
        assert res.status_code == 302, "test login failed"
        face_bytes = FIXTURE_FACE.read_bytes()
        duplicate = Image.open(io.BytesIO(face_bytes)).convert("RGB").resize((640, 443))
        buf = io.BytesIO()
        duplicate.save(buf, "JPEG", quality=80)
        cls.uploads = {}
        for name, data in (
            ("face.jpg", face_bytes),
            ("face_near_copy.jpg", buf.getvalue()),
            ("no_face.jpg", _gradient_image(21, size=160)),
        ):
            res = cls.client.post("/upload", data={"image": (io.BytesIO(data), name)},
                                  content_type="multipart/form-data", follow_redirects=True)
            assert res.status_code == 200 and b"Registered" in res.data, name
        conn = connect()
        try:
            rows = [dict(r) for r in conn.execute(
                "SELECT * FROM images ORDER BY created_at ASC").fetchall()]
        finally:
            conn.close()
        cls.by_name = {r["original_name"]: r for r in rows}
        cls.face_id = cls.by_name["face.jpg"]["id"]
        cls.no_face_id = cls.by_name["no_face.jpg"]["id"]

    def test_1_full_pipeline_on_face_image(self):
        row = self.by_name["face.jpg"]
        vault_path = Path(row["vault_path"])
        before = hashlib.sha256(vault_path.read_bytes()).hexdigest()

        result = analysis_orchestrator.analyze_image(self.face_id)
        self.assertEqual(result["overall"], "completed", result)
        comps = component_map(result)
        for name in ("existing_search", "faiss", "exif", "forensics", "face_detection",
                     "deepfake", "manipulation_localization", "ai_generated_detection",
                     "ocr"):
            self.assertEqual(comps[name]["state"], "ok", f"{name}: {comps[name]['reason']}")
        self.assertIn(comps["community_ai_detection"]["state"], ("ok", "unavailable"))
        self.assertIn(comps["detectra_ai_detection"]["state"], ("ok", "unavailable"))
        self.assertIn(comps["openfake_ai_detection"]["state"], ("ok", "unavailable"))
        # Google Cloud Vision credentials are not configured in the test env.
        self.assertEqual(comps["reverse_image_search"]["state"], "unavailable")

        # image info: hashes recomputed from the decrypted bytes match the vault
        self.assertTrue(result["image"]["hashes_match"])
        self.assertEqual(result["image"]["sha256"], row["sha256"])

        # existing search: exact + near matches over the registered library
        search = comps["existing_search"]["data"]
        self.assertIn(search["transport"],
                      ("mpi-mpi4py", "serial-single-process", "simulated-ranks"))
        self.assertEqual(search["scanned"], 2)
        exact = [m for m in search["matches"] if m["exact_match"]]
        self.assertEqual(len(exact), 0)  # the duplicate is resized, so not byte-identical
        near = [m for m in search["matches"] if not m["exact_match"]]
        self.assertTrue(near, search)

        # FAISS returns the resized copy as the nearest neighbour
        faiss_data = comps["faiss"]["data"]
        self.assertEqual(faiss_data["dimension"], 512)
        self.assertEqual(faiss_data["indexed"], 3)
        self.assertEqual(faiss_data["results"][0]["image_id"],
                         self.by_name["face_near_copy.jpg"]["id"])
        self.assertNotIn(self.face_id, [h["image_id"] for h in faiss_data["results"]])

        # InsightFace + SBI + CAT-Net produced real results and artifacts
        self.assertGreaterEqual(comps["face_detection"]["data"]["count"], 1)
        self.assertIn(comps["deepfake"]["data"]["label"], ("real", "fake"))
        cat_data = comps["manipulation_localization"]["data"]
        self.assertTrue(cat_data["regions"] or cat_data["max_probability"] >= 0.0)
        workdir = Path(common.ANALYSIS_DIR) / self.face_id
        for name in ("faces.png", "forensics_ela.png", "forensics_noise.png",
                     "catnet_heatmap.png", "catnet_overlay.png"):
            self.assertTrue((workdir / name).is_file(), name)

        # encrypted vault copy unchanged
        self.assertEqual(hashlib.sha256(vault_path.read_bytes()).hexdigest(), before)

        # result persisted and readable
        conn = connect()
        try:
            stored = analysis_results.load_result(conn, self.face_id)
        finally:
            conn.close()
        self.assertEqual(stored["overall"], "completed")
        self.assertEqual(len(stored["components"]), 14)
        self.assertEqual(stored["ai_extended"], result["ai_extended"])

    def test_2_no_face_image(self):
        result = analysis_orchestrator.analyze_image(self.no_face_id)
        self.assertEqual(result["overall"], "completed", result)
        comps = component_map(result)
        self.assertEqual(comps["face_detection"]["data"]["count"], 0)
        self.assertEqual(comps["deepfake"]["state"], "no_faces")
        self.assertEqual(comps["manipulation_localization"]["state"], "ok")

    def test_3_optional_tool_failure_is_isolated(self):
        original = analysis_orchestrator._deepfake_component

        def boom(image, faces):
            raise RuntimeError("simulated optional tool failure")

        analysis_orchestrator._deepfake_component = boom
        try:
            result = analysis_orchestrator.analyze_image(
                self.face_id, enable_localization=False, enable_faiss=False)
        finally:
            analysis_orchestrator._deepfake_component = original
        comps = component_map(result)
        self.assertEqual(result["overall"], "partial")
        self.assertEqual(comps["deepfake"]["state"], "error")
        self.assertIn("simulated optional tool failure", comps["deepfake"]["reason"])
        self.assertEqual(comps["manipulation_localization"]["state"], "skipped")
        self.assertEqual(comps["faiss"]["state"], "skipped")
        self.assertEqual(comps["face_detection"]["state"], "ok")
        self.assertEqual(comps["forensics"]["state"], "ok")
        self.assertEqual(comps["existing_search"]["state"], "ok")

    def test_4_face_disabled_skips_sbi(self):
        result = analysis_orchestrator.analyze_image(
            self.face_id, enable_face=False, enable_deepfake=True,
            enable_localization=False, enable_forensics=False, enable_faiss=False)
        comps = component_map(result)
        self.assertEqual(comps["face_detection"]["state"], "skipped")
        self.assertEqual(comps["deepfake"]["state"], "skipped")
        self.assertEqual(comps["forensics"]["state"], "skipped")

    def test_5_corrupted_image_does_not_crash(self):
        row = self.by_name["no_face.jpg"]
        vault_path = Path(row["vault_path"])
        original = vault_path.read_bytes()
        try:
            vault_path.write_bytes(b"this is not encrypted image data at all")
            result = analysis_orchestrator.analyze_image(self.no_face_id)
        finally:
            vault_path.write_bytes(original)
        self.assertEqual(result["overall"], "failed")
        self.assertEqual(result["components"][0]["name"], "decode")
        self.assertEqual(result["components"][0]["state"], "error")
        # restoring the vault copy works again
        again = analysis_orchestrator.analyze_image(
            self.no_face_id, enable_localization=False)
        self.assertNotEqual(again["overall"], "failed")

    def test_6_missing_weights_reported_as_unavailable(self):
        old = os.environ["SBI_WEIGHTS_PATH"]
        os.environ["SBI_WEIGHTS_PATH"] = str(Path(_TMP_DATA) / "missing_sbi.tar")
        try:
            status = sbi.status()
            self.assertFalse(status["available"])
            self.assertIn("not found", status["reason"])
        finally:
            os.environ["SBI_WEIGHTS_PATH"] = old

    def test_7_analysis_pages_and_artifacts(self):
        res = self.client.get("/analysis")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Integrated image analysis", res.data)
        self.assertIn(b"CAT-Net", res.data)
        res = self.client.post(f"/analysis/{self.face_id}/run",
                               data={"enable_face": "on", "enable_deepfake": "on",
                                     "enable_forensics": "on", "enable_faiss": "on"},
                               follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        for heading in (b"Image information", b"Similarity search", b"SHA-256 exact",
                        b"pHash perceptual", b"FAISS embedding", b"Deepfake analysis",
                        b"Manipulation localization", b"Digital forensics",
                        b"Error Level Analysis", b"Noise residual",
                        b"JPEG compression indicators", b"Face detection",
                        b"Component status"):
            self.assertIn(heading, res.data, heading)
        res = self.client.get(f"/analysis/{self.face_id}/artifact/catnet_overlay.png")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.mimetype, "image/png")
        res = self.client.get(f"/analysis/{self.face_id}/artifact/..%2F..%2Fapp.py")
        self.assertEqual(res.status_code, 404)
        res = self.client.get("/image/doesnotexist/analysis")
        self.assertEqual(res.status_code, 404)
        res = self.client.post("/analysis/faiss/rebuild", follow_redirects=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"FAISS index rebuilt", res.data)

    def test_8_evidence_package_includes_analysis(self):
        analysis_orchestrator.analyze_image(self.face_id, enable_localization=False)
        conn = connect()
        try:
            scan_id = "integration-test-scan"
            conn.execute(
                "INSERT OR REPLACE INTO scans (id, mode, scope, ranks, transport, query_ids,"
                " status, started_at, deepfake_threshold) VALUES (?,?,?,?,?,?,?,?,?)",
                (scan_id, "general", json.dumps(["surface"]), 1, "serial-single-process",
                 json.dumps([self.face_id]), "completed", "2026-12-16T00:00:00Z", 50))
            conn.commit()
        finally:
            conn.close()
        from wallet import report as report_mod
        package = report_mod.build_package(scan_id)
        with zipfile.ZipFile(package["path"]) as zf:
            names = zf.namelist()
            manifest = json.loads(zf.read("manifest.json"))
        self.assertIn(f"analysis/{self.face_id}.json", names)
        self.assertIn("analysis_results", manifest)
        for artifact in ("forensics_ela.png", "forensics_noise.png", "forensics_bitplanes.png", "faces.png"):
            relative_path = f"analysis/{self.face_id}/{artifact}"
            self.assertIn(relative_path, names)
            self.assertIn(relative_path, manifest["analysis_artifacts"][self.face_id])
        stored = manifest["analysis_results"][self.face_id]
        self.assertEqual(stored["overall"], "completed")
        self.assertIn("deepfake", component_map(stored))
        self.assertIn("community_ai_detection", component_map(stored))
        self.assertIn("detectra_ai_detection", component_map(stored))
        self.assertIn("ai_assessment", stored)
        self.assertIn("ai_ensemble", stored)
        self.assertIn("openfake_ai_detection", component_map(stored))
        self.assertIn("ai_extended", stored)
        self.assertTrue(manifest["audit_verification"]["ok"])

    def test_9_existing_pages_still_work(self):
        for path in ("/", "/scan", "/audit", "/benchmarks",
                     f"/image/{self.face_id}/thumb.png"):
            self.assertEqual(self.client.get(path).status_code, 200, path)


class ProtectedModuleTests(unittest.TestCase):
    def test_mpi_and_cuda_files_unchanged(self):
        for rel, expected in PROTECTED.items():
            digest = hashlib.sha256((BASE / rel).read_bytes()).hexdigest()
            self.assertEqual(digest, expected, f"{rel} was modified")


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2, exit=False)
    finally:
        shutil.rmtree(_TMP_DATA, ignore_errors=True)
