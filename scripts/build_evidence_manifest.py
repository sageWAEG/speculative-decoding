"""Build a checksum inventory of initial experimental evidence."""

import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "docs/evidence_manifest.json"

ARTIFACTS = [
    {
        "evidence_id": "E01-E03",
        "path": (
            "results/setup/"
            "initial_smoke_test.json"
        ),
        "runner": None,
        "classification": "setup_diagnostic",
        "runner_recovered_retrospectively": False,
    },
    {
        "evidence_id": "E01-E03",
        "path": (
            "results/setup/"
            "smoke_test_20261213_210138_614189.json"
        ),
        "runner": "scripts/smoke_test_models.py",
        "classification": "setup_diagnostic",
        "runner_recovered_retrospectively": False,
    },
    {
        "evidence_id": "E04a",
        "path": (
            "results/baseline/"
            "ar_validation_20261214_010727_006015.json"
        ),
        "runner": (
            "experiments/baseline/validate_ar.py"
        ),
        "classification": "single_prompt_validation",
        "runner_recovered_retrospectively": True,
    },
    {
        "evidence_id": "E04b",
        "path": (
            "results/baseline/"
            "paired_validation_20261214_040402_196268.json"
        ),
        "runner": (
            "experiments/baseline/validate_greedy.py"
        ),
        "classification": "single_prompt_paired_validation",
        "runner_recovered_retrospectively": True,
    },
]

ARTIFACTS.append({
    "evidence_id": "E20a",
    "path": (
        "results/baseline/"
        "stochastic_validation_20261214_052948_729344.json"
    ),
    "runner": "experiments/baseline/validate_stochastic.py",
    "classification": "preliminary_stochastic_validation",
    "runner_recovered_retrospectively": False,
})

ARTIFACTS.append({
    "evidence_id": "E11a",
    "path": (
        "results/profiling/"
        "acceptance_validation_20261214_083340_617868.json"
    ),
    "runner": "experiments/profiling/validate_acceptance.py",
    "classification": "pretrained_acceptance_diagnostic",
    "runner_recovered_retrospectively": False,
})

ARTIFACTS.append({
    "evidence_id": "E06/E11b",
    "path": (
        "results/profiling/"
        "gamma_sweep_20261214_095558_943075.json"
    ),
    "runner": "experiments/profiling/sweep_gamma.py",
    "classification": "preliminary_controlled_gamma_sweep",
    "runner_recovered_retrospectively": False,
})

ARTIFACTS.append({
    "evidence_id": "E22",
    "path": (
        "results/evaluation/"
        "input_lengths_20261214_181342_154898.json"
    ),
    "runner": "analysis/analyze_input_lengths.py",
    "classification": "cpu_evaluation_workload_characterization",
    "runner_recovered_retrospectively": False,
})

ARTIFACTS.append({
    "evidence_id": "E23",
    "path": "data/eval/selection_metadata.json",
    "runner": "scripts/prepare_evaluation_subsets.py",
    "classification": "deterministic_evaluation_workload_selection",
    "runner_recovered_retrospectively": False,
})

ARTIFACTS.append({
    "evidence_id": "E23b",
    "path": (
        "results/evaluation/"
        "frozen_benchmark_validation.json"
    ),
    "runner": "scripts/validate_frozen_evaluation.py",
    "classification": "cpu_frozen_benchmark_validation",
    "runner_recovered_retrospectively": False,
})

ARTIFACTS.extend([
    {
        "evidence_id": "E25",
        "path": (
            "results/diagnostics/"
            "primary_inference_validation_"
            "20261215_012153_430747.json"
        ),
        "runner": (
            "experiments/baseline/"
            "validate_primary_inference.py"
        ),
        "classification": "primary_fp16_implementation_validation",
        "runner_recovered_retrospectively": False,
        "primary_performance_measurement": False,
    },
    {
        "evidence_id": "E05a",
        "path": (
            "results/references/"
            "reference_generation_metadata.json"
        ),
        "runner": (
            "experiments/baseline/"
            "generate_references.py"
        ),
        "classification": "frozen_target_ar_references",
        "runner_recovered_retrospectively": False,
        "primary_performance_measurement": False,
    },
    {
        "evidence_id": "E04c/E05b",
        "path": (
            "results/baseline/primary_gamma4/"
            "benchmark_gamma4.json"
        ),
        "runner": (
            "experiments/baseline/"
            "benchmark_primary.py"
        ),
        "classification": "primary_paired_latency_correctness_benchmark",
        "runner_recovered_retrospectively": False,
        "primary_performance_measurement": True,
    },
])


ARTIFACTS.extend([
    {
        "evidence_id": "E07/E08/E09/E11",
        "path": (
            "results/profiling/component_sweep/"
            "component_sweep.json"
        ),
        "runner": (
            "experiments/profiling/"
            "profile_components.py"
        ),
        "classification": "multidomain_component_profiling",
        "runner_recovered_retrospectively": False,
        "primary_performance_measurement": False,
    },
    {
        "evidence_id": "E08b/E10/E12",
        "path": (
            "results/profiling/execution_analysis/"
            "execution_analysis.json"
        ),
        "runner": (
            "experiments/profiling/"
            "profile_execution.py"
        ),
        "classification": "attention_and_execution_diagnostics",
        "runner_recovered_retrospectively": False,
        "primary_performance_measurement": False,
    },
])


NUMERICAL_MANIFEST = (
    ROOT / "docs/numerical_correctness_manifest.json"
)


def load_numerical_entries():

    if not NUMERICAL_MANIFEST.exists():

        raise FileNotFoundError(
            "Generate numerical correctness manifest first."
        )

    manifest = json.loads(
        NUMERICAL_MANIFEST.read_text()
    )

    entries = []

    for artifact in manifest["registered_artifacts"]:

        path = ROOT / artifact["path"]

        assert sha256(path) == artifact["sha256"]

        entries.append({
            "evidence_id": artifact["registration_id"],
            "path": artifact["path"],
            "runner": artifact["runner"],
            "classification": artifact["classification"],

            "runner_recovered_retrospectively": False,

            "execution_runner_sha256":
                artifact["execution_runner_sha256"],

            "execution_git_commit":
                artifact["execution_git_commit"],

            "source_provenance_scope":
                artifact["source_provenance_scope"],

            "primary_performance_measurement": False,
        })

    assert len(entries) == 9

    return entries


PENDING_RUNNERS = []



def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    records = []

    entries = ARTIFACTS + load_numerical_entries()

    assert len({
        entry["path"]
        for entry in entries
    }) == len(entries)

    for entry in entries:

        artifact_path = ROOT / entry["path"]

        assert artifact_path.is_file(), artifact_path

        with artifact_path.open(
            "r",
            encoding="utf-8",
        ) as f:

            artifact = json.load(f)

        record = dict(entry)

        record.update({
            "artifact_sha256": sha256(artifact_path),

            "artifact_size_bytes": (
                artifact_path.stat().st_size
            ),

            "original_timestamp_utc": (
                artifact.get("timestamp_utc")
                or artifact.get("timestamp")
            ),

            "original_git_commit": (
                artifact.get("git_commit")
            ),

            "original_git_status": (
                artifact.get("git_status")
            ),
        })

        if entry["runner"] is not None:

            runner_path = ROOT / entry["runner"]

            assert runner_path.is_file(), runner_path

            record["current_runner_sha256"] = (
                sha256(runner_path)
            )

        else:

            record["current_runner_sha256"] = None

        records.append(record)

        print(
            f"{record['evidence_id']}: "
            f"{record['path']} — PASS"
        )

    pending = []

    for entry in PENDING_RUNNERS:

        record = dict(entry)

        runner_path = ROOT / entry["runner"]

        assert runner_path.is_file(), runner_path

        record["current_runner_sha256"] = (
            sha256(runner_path)
        )

        pending.append(record)

    manifest = {
        "manifest_version": 1,

        "generated_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "artifacts": records,

        "pending_experiments": pending,

        "notes": [
            "Original result files are not modified.",
            "Runner checksums describe current saved runners.",
            "Recovered runners were saved retrospectively.",
            "Missing historical provenance remains null.",
            "This manifest covers registered research evidence.",
            "Historical and current runner checksums may differ.",
            "E24 numerical diagnostics are not primary benchmark measurements.",
        ],
    }

    if OUTPUT.exists():

        with OUTPUT.open("r", encoding="utf-8") as f:
            previous = json.load(f)

        known_hashes = {
            record["path"]: record["artifact_sha256"]
            for record in previous["artifacts"]
        }

        for record in records:

            previous_hash = known_hashes.get(record["path"])

            if previous_hash is not None:

                assert (
                    previous_hash
                    == record["artifact_sha256"]
                ), f"Historical artifact changed: {record['path']}"

    OUTPUT.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nArtifacts registered:", len(records))
    print("Pending experiments:", len(pending))
    print("Manifest:", OUTPUT)
    print("Evidence manifest generation: PASS")


if __name__ == "__main__":
    main()
