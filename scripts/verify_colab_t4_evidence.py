"""Verify the submitted Colab run without regenerating benchmark measurements."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RELEASE = "6cddcc9e8a46d8d954db0a313fd41cc33255699c0e3f13fb13be160a090709c6"
FFRAW = "e477fc1789f8c1d2147cffe86a47eb37a24adedae10b106b7d47c1eeb73777e2"
MPI_FILES = (
    "docs/final_audit/mpi_search_final.json",
    "docs/final_audit/mpi_time_scaling.png",
    "docs/final_audit/mpi_parallel_costs.png",
    "data/benchmarks/mpi_search_final.json",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(read, names):
    listed = {}
    for line in read("SHA256SUMS.txt").decode("utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        path = PurePosixPath(name)
        assert not path.is_absolute() and ".." not in path.parts and "\\" not in name and ":" not in name
        assert path.as_posix() == name and name not in listed and name != "SHA256SUMS.txt"
        assert digest(read(name)) == checksum, name
        listed[name] = checksum
    assert len(names) == len(set(names)) and set(names) == set(listed) | {"SHA256SUMS.txt"}

    def load(name):
        return json.loads(read(name))

    index = load("evidence_index.json")
    assert index["gpu_evidence_verified"] is True
    assert load("release.json")["archive_sha256"] == index["source_zip_sha256"] == SOURCE_RELEASE
    assert "GPU evidence complete." in read("COLAB_T4_CUDA_BENCHMARK_REPORT.md").decode("utf-8")

    def artifact(stage_name, file):
        stage = index["current_stages"][stage_name]
        assert stage == load(f"stages/{stage_name}.json") and stage["status"] == "passed"
        relative = stage["directory"].removeprefix("evidence/")
        assert stage == load(f"{relative}/stage_status.json")
        return f"{relative}/{file}"

    hardware = load(artifact("t4_hardware", "hardware.json"))
    assert hardware["gpu"] == "Tesla T4" and hardware["compute_capability"] == [7, 5]
    assert hardware["cuda_available"] is True and hardware["simulator"] is False
    assert hardware["processor_device"] == "cuda:0"
    forward_path = artifact("sbi_cuda_forward", "sbi_t4_forward_verification.json")
    forward = load(forward_path)
    provenance = load(artifact("checkpoint", "model_provenance.json"))
    assert forward["weights_sha256"] == provenance["weights_sha256"] == FFRAW
    assert forward["pretrained_gpu_forward_verified"] is True and forward["device"] == hardware["gpu"]
    assert forward["eval_mode"] and forward["inference_mode"] and forward["parameter_devices"] == ["cuda:0"]
    assert forward["input_device"] == forward["output_device"] == "cuda:0"
    assert forward["input_shape"] == [7, 3, 380, 380] and forward["output_shape"] == [7, 2]
    assert forward["forward_synchronized_wall_ms"] > 0 and forward["forward_cuda_event_ms"] > 0
    for fixture in provenance["fixtures"]:
        assert digest((ROOT / fixture["path"]).read_bytes()) == fixture["sha256"]
    assert len(forward["actual_outputs"]) == 7
    for row in forward["actual_outputs"]:
        probability = 1 / (1 + math.exp(row["real_logit"] - row["fake_logit"]))
        assert math.isclose(probability, row["fake_probability"], abs_tol=1e-6)

    native_path = artifact("native_cuda_kernel", "native_project_kernel.json")
    native = load(native_path)
    assert native["device"] == hardware["gpu"] and native["simulated"] is False
    assert native["grid_dimensions"] == [392, 1, 1] and native["block_dimensions"] == [256, 1, 1]
    assert native["total_launched_threads"] == 100352 and native["reference_max_abs_difference"] < 1e-4

    paired_stage = "paired_cuda_benchmark"
    pair = load(artifact(paired_stage, "paired_summary.json"))
    proof = load(artifact(paired_stage, "sbi_device_proof.json"))
    assert proof["pretrained_gpu_forward_verified"] is True and proof["weights_sha256"] == FFRAW
    assert proof["device"] == hardware["gpu"] and proof["shape_sbi_tensor"] == forward["input_shape"]
    assert all(proof["forward_devices"][key] == "cuda:0"
               for key in ("parameter_device", "input_device", "output_device"))
    trial_path = artifact(paired_stage, "paired_trials.csv")
    trials = list(csv.DictReader(io.StringIO(read(trial_path).decode("utf-8"))))
    assert len(trials) == pair["trials"] == 5 and pair["batch_faces"] == 7
    assert [int(row["trial"]) for row in trials] == list(range(1, 6))
    assert set(pair["metrics_ms"]) == set(trials[0]) - {"trial"}
    medians = {}
    for key, summary in pair["metrics_ms"].items():
        values = [float(row[key]) for row in trials]
        assert all(math.isfinite(value) and value >= 0 for value in values)
        medians[key] = statistics.median(values)
        assert summary == {"median": medians[key], "min": min(values), "max": max(values)}, key
    inference_ratio = medians["cpu_resident_inference_wall_ms"] / medians["gpu_resident_inference_synchronized_wall_ms"]
    pipeline_ratio = medians["cpu_pipeline_wall_ms"] / medians["gpu_pipeline_wall_ms"]
    assert math.isclose(inference_ratio, pair["resident_inference_cpu_over_gpu_host_wall"])
    assert math.isclose(pipeline_ratio, pair["pipeline_cpu_over_gpu_host_wall"])
    face_rows = list(csv.DictReader(io.StringIO(read(artifact(paired_stage, "face_scores.csv")).decode("utf-8"))))
    image_rows = list(csv.DictReader(io.StringIO(read(artifact(paired_stage, "image_scores.csv")).decode("utf-8"))))
    for rows, cpu, gpu, count, key in [
        (face_rows, "cpu_fakeness_pct", "cuda_fakeness_pct", 7, "face_matches"),
        (image_rows, "cpu_max_face_pct", "cuda_max_face_pct", 2, "image_matches"),
    ]:
        agreement = sum((float(row[cpu]) >= 50) == (float(row[gpu]) >= 50) for row in rows)
        assert len(rows) == count and agreement == pair["prediction_agreement"][key] == count

    protected = json.loads((ROOT / "docs/final_audit/protected_before.json").read_text(encoding="utf-8"))
    protection = load("protected_files.json")
    assert len(protected) == 7 and protection["before"] == protection["after"] == protected
    for name, checksum in protected.items():
        assert digest((ROOT / name).read_bytes()) == checksum, name
    archived_mpi = load("original_mpi_provenance.json")["original_artifacts_sha256"]
    assert set(archived_mpi) == set(MPI_FILES) and load("mpi_status.json")["status"] == "skipped"
    for name, checksum in archived_mpi.items():
        assert digest((ROOT / name).read_bytes()) == digest(read(f"original_project_mpi/{name}")) == checksum
    mpi = load("original_project_mpi/docs/final_audit/mpi_search_final.json")
    assert len(mpi["trials"]) == 12 and mpi["rows"][-1][3:5] == [2.206, 55.16]

    return {
        "verified_sha256_entries": len(listed),
        "run_utc": index["runtime_utc"],
        "original_project_zip_sha256": SOURCE_RELEASE,
        "device": hardware["gpu"],
        "pretrained_sbi_on_cuda": True,
        "checkpoint_sha256": FFRAW,
        "face_crops": 7,
        "paired_trials": 5,
        "inference_only_speedup": inference_ratio,
        "pipeline_speedup": pipeline_ratio,
        "verified_medians_ms": medians,
        "prediction_agreement": pair["prediction_agreement"],
        "original_mpi_trials": 12,
        "original_mpi_sha256": archived_mpi,
        "colab_mpi": "skipped",
        "protected_files": protected,
        "evidence_paths": {"sbi_cuda_forward": forward_path, "native_cuda_kernel": native_path,
                           "paired_trials": trial_path, "benchmark_plot": artifact(paired_stage, "paired_benchmark.png")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original Colab evidence ZIP or unpacked evidence directory")
    parser.add_argument("--extract-to", type=Path, help="A new directory for the verified raw evidence")
    args = parser.parse_args()
    if args.source.is_dir():
        if args.extract_to:
            parser.error("--extract-to only applies to a ZIP input")
        names = [p.relative_to(args.source).as_posix() for p in args.source.rglob("*") if p.is_file()]
        result = verify(lambda name: (args.source / name).read_bytes(), names)
    else:
        with zipfile.ZipFile(args.source) as archive:
            assert archive.testzip() is None
            result = verify(archive.read, archive.namelist())
            if args.extract_to:
                args.extract_to.mkdir()
                for name in archive.namelist():
                    target = args.extract_to / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(name))
        with args.source.open("rb") as source:
            result["original_colab_evidence_zip_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
