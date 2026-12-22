"""Package an allowlist in a new directory. Never copy a live vault or browser evidence ZIP."""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
NAME="SecureDigitalWalletCS426_FINAL_WITH_T4_EVIDENCE"
OUT=ROOT/NAME
ARCHIVE=ROOT/(NAME+".zip")
AUDIT=ROOT/"docs/final_audit"

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def copy(rel,target=None):
    path=ROOT/rel
    assert path.is_file() and path.resolve().is_relative_to(ROOT)
    dest=OUT/(target or rel)
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,dest)

def save(rel,obj):
    dest=OUT/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(obj,indent=2),encoding="utf8")

def load(rel):
    return json.loads((ROOT/rel).read_text(encoding="utf8"))

def filtered(row,keys):
    return {k:row[k] for k in keys if k in row}

def check(rel,source):
    assert not any(x in rel.parts for x in (".git",".venv","__pycache__","vault","reports","scans","testing"))
    assert rel.suffix.lower() not in {".log",".key",".pem",".db",".sqlite",".pyc",".zip",".env",".pfx",".p12",".sqlite3"}
    if rel.suffix in {".py",".json",".txt",".md",".csv",".ipynb",".js",".html"}:
        data=source.read_text(encoding="utf8")
        if re.search(r"-----BEGIN (?:EC |RSA )?PRIVATE KEY-----|[?&](?:X-Amz-Signature|Signature|Key-Pair-Id)=|hf_[A-Za-z0-9]{27,}|AIza[A-Za-z0-9_-]{33,}|ak_[A-Za-z0-9]{42,}|C:[\\/]+Users[\\/]+",data,re.I):
            raise ValueError("Review sensitive content in "+str(rel))

def stage():
    if OUT.exists() or ARCHIVE.exists():
        raise FileExistsError("Choose a new output name. An existing submission is never overwritten.")
    OUT.mkdir()
    copy("static/manrope.woff2")
    copy("static/liquid-glass.png")
    for folder in ("analysis","wallet","integrations","static","templates"):
        for p in (ROOT/folder).rglob("*"):
            if p.suffix in {".py",".txt",".md",".js",".css",".svg",".html"} and p.is_file():
                copy(p.relative_to(ROOT))
    for p in (ROOT/"tests").glob("test_*.py"):
        copy(p.relative_to(ROOT))
    for p in (ROOT/"tests/fixtures").rglob("*"):
        if p.suffix in {".jpg",".json"}:
            copy(p.relative_to(ROOT))
    for name in ("bench_cuda","bench_mpi","kernel_check","run_browser_final","smoke_test","check_ai_detection_browser",
                 "submission_chrome","submission_measurements","submission_benchmark","submission_assets","submission_provider_check",
                 "submission_regression","submission_controls","submission_integrity","serve_local",
                 "submission_correctness","submission_mpi_figures","make_figures","build_final_submission",
                 "verify_colab_t4_evidence"):
        copy("scripts/"+name+".py")
    copy("scripts/protect_wallet_storage.ps1")
    for rel in ("app.py","requirements.txt","requirements-demo.txt","docs/REVERSE_IMAGE_SEARCH_SETUP.md",
                "CS426_SecureDigitalWallet_Assignment_3.pdf","colab/SecureDigitalWallet_CUDA_T4.ipynb",
                "colab/SecureDigitalWalletCS426_T4_Completion.ipynb",
                "docs/screenshots/10_cuda_gpu_colab_cell_6.png","docs/flux_detection/policy.json",
                "docs/eval/cuda_t4_2026-12-09/cuda_detect_20261209T232024Z.json",
                "docs/final_audit/cuda_detect_20261220T203213Z.json",
                "docs/flux_detection/separation.json","docs/flux_detection/images/validation_001.jpg",
                "docs/ai_detection_improvement/images/final_166.jpg","docs/real_world_audit/ai_model_evaluation/test_images/test_001.jpg"):
        copy(rel)
    for name in ("final","replication","validation"):
        copy("docs/flux_detection/predictions_"+name+".csv")
    # Only the score columns used by the test suite. Do not copy signed URLs or data caches.
    rel="docs/ai_ensemble/all_image_predictions.csv"
    keys="id sha256 ufd_score community_score detectra_score ensemble_assessment ensemble_score".split()
    (OUT/rel).parent.mkdir(parents=True,exist_ok=True)
    with (ROOT/rel).open(encoding="utf-8-sig") as src,(OUT/rel).open("w",encoding="utf-8",newline="") as dest:
        w=csv.DictWriter(dest,fieldnames=keys,extrasaction="ignore")
        w.writeheader()
        w.writerows(csv.DictReader(src))
    for sample,manifest,scores in (("validation_001","docs/flux_detection/validation.json","docs/flux_detection/validation_openfake.json"),
            ("final_166","docs/ai_detection_improvement/final_manifest.json","docs/ai_detection_improvement/scores_final_community.json")):
        row=next(r for r in load(manifest) if r["id"]==sample)
        save(manifest,[filtered(row,"id path sha256 generator source_model dataset source_index revision dataset_revision".split())])
        matching=next(r for r in load(scores)["rows"] if r["sha256"]==row["sha256"])
        save(scores,{"rows":[filtered(matching,["sha256","score"])]})
    rel="docs/real_world_audit/ai_model_evaluation/test_community.json"
    item=next(r for r in load(rel)["rows"] if r["id"]=="test_001")
    save(rel,{"rows":[filtered(item,"id path sha256 generator probability dataset".split())]})
    for name in ("controls.json","kernel_check_20261221T131201Z.json","assets.json","browser_model_results.json","browser_model_results.png","counts.json","evidence_check.json",
                 "integrity.json","mpi_search_final.json","page_checks.json","mpi_time_scaling.png","mpi_parallel_costs.png",
                 "protected_before.json","protected_after.json","suites.json","browser/browser_regression.json",
                 "correctness_final.json","reverse_providers_completion.json","completion_changes.md",
                 "colab_t4_verification.json"):
        copy("docs/final_audit/"+name)
    from verify_colab_t4_evidence import verify

    evidence = AUDIT / "colab_t4"
    members = sorted(p.relative_to(evidence).as_posix() for p in evidence.rglob("*") if p.is_file())
    receipt = verify(lambda name: (evidence / name).read_bytes(), members)
    recorded = load("docs/final_audit/colab_t4_verification.json")
    assert all(recorded[key] == value for key, value in receipt.items())
    for name in members:
        copy("docs/final_audit/colab_t4/" + name)
    for folder,ext in (("screens","png"),("browser/screenshots","png"),("licences","txt")):
        for p in (AUDIT/folder).glob("*."+ext):
            copy(p.relative_to(ROOT))
    for p in [AUDIT/"mpi_search_final.json",*AUDIT.glob("cuda_detect_*.json"),
              ROOT/"data/benchmarks/kernel_check_20261209T234114Z.json",ROOT/"data/benchmarks/cuda_detect_20261209T234123Z.json"]:
        copy(p.relative_to(ROOT),"data/benchmarks/"+p.name)
    for rel,meta in load("docs/final_audit/assets.json")["files"].items():
        if rel.startswith(("data/models/community_forensics/","data/models/detectra/","data/models/detectra_openfake/",
                           "data/models/universalfakedetect/","data/models/CAT_full_v2.pth.tar")):
            assert digest(ROOT/rel)==meta["sha256"]
            copy(rel)
    for rel in ("FINAL_PROJECT_USER_GUIDE","FINAL_PROJECT_AUDIT_REPORT","FINAL_PROJECT_TECHNICAL_DOCUMENTATION",
                "FINAL_TEST_RESULTS","FINAL_SUBMISSION_CHECKLIST","FINAL_DEMO_SCRIPT","FINAL_LIMITATIONS"):
        copy(rel+".md")
    copy("README.md")

def finalize():
    expected=load("docs/final_audit/protected_before.json")
    paths=sorted(p for p in OUT.rglob("*") if p.is_file() and p!=OUT/"SHA256SUMS.txt")
    files={}
    for p in paths:
        rel=p.relative_to(OUT)
        check(rel,p)
        files[rel.as_posix()]=digest(p)
    for rel,h in expected.items():
        assert h==files[rel]==digest(ROOT/rel)
    mpi = load("docs/final_audit/colab_t4_verification.json")["original_mpi_sha256"]
    for rel, checksum in mpi.items():
        assert checksum == files[rel] == digest(ROOT / rel)
    for key in ("app.py","templates/analysis.html","static/app.js","data/models/CAT_full_v2.pth.tar",
                "data/models/detectra_openfake/model.onnx","tests/test_integrations.py","docs/final_audit/screens/login.png",
                "wallet/candidate_detection.py","integrations/reverse_image_search/monthly_usage.py",
                "templates/_reverse_search_usage.html","docs/final_audit/correctness_final.json",
                "docs/final_audit/colab_t4/COLAB_T4_CUDA_BENCHMARK_REPORT.md",
                "colab/SecureDigitalWalletCS426_T4_Completion.ipynb"):
        assert key in files
    for folder in ("wallet", "analysis", "integrations", "templates", "static"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".txt", ".md", ".js", ".css", ".svg", ".html"}:
                assert files[path.relative_to(ROOT).as_posix()] == digest(path)
    assert files["app.py"] == digest(ROOT / "app.py")
    for doc in list(OUT.glob("*.md"))+[OUT/"docs/REVERSE_IMAGE_SEARCH_SETUP.md"]:
        for link in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf8")):
            if not link.startswith(("http://","https://","#")):
                assert (doc.parent/link.split("#")[0]).exists(),(doc.name,link)
    (OUT/"SHA256SUMS.txt").write_text("".join(h+"  "+rel+"\n" for rel,h in files.items()),encoding="utf8")
    files["SHA256SUMS.txt"]=digest(OUT/"SHA256SUMS.txt")
    with zipfile.ZipFile(ARCHIVE,"x",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in sorted(files):
            z.write(OUT/name,NAME+"/"+name)
    with zipfile.ZipFile(ARCHIVE) as z:
        assert len(z.infolist())==len(files)==len(set(z.namelist()))
        assert z.testzip() is None
        for name,h in files.items():
            with z.open(NAME+"/"+name) as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==h
    archive_hash=digest(ARCHIVE)
    (ROOT/(ARCHIVE.name+".sha256")).write_text(archive_hash+"  "+ARCHIVE.name+"\n",encoding="ascii")
    summary=dict(archive=ARCHIVE.name,files=len(files),bytes=ARCHIVE.stat().st_size,sha256=archive_hash,
                 crc_ok=True,protected=len(expected),original_mpi_artifacts=len(mpi),verified_colab_t4=True)
    (AUDIT/"package_t4_verified.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(summary)

if __name__=="__main__":
    stage()
    finalize()
