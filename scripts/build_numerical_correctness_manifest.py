"""Register E24 numerical correctness investigation evidence.

This is a CPU-only derived evidence generator.
Original experimental artifacts are not modified.
"""

import hashlib
import json
import subprocess

from datetime import datetime, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "docs/numerical_correctness_manifest.json"

PROTOCOL = ROOT / "configs/inference_protocol.yaml"

PROTOCOL_SHA256 = (
    "d4f4a01ec9e8281343073f2053f39a280"
    "142e90c98b6d99efc871b086b8afa76"
)

ARTIFACTS = [
    {
        "registration_id": "E24",
        "path": (
            "results/baseline/"
            "multidomain_pilot_20261214_195744_185862.json"
        ),
        "sha256": (
            "7e2ab95e8abf42163633934e4dec1b81d"
            "481003063e5b1fd3a8a5d1c72a2978d"
        ),
        "runner": "experiments/baseline/multidomain_pilot.py",
        "classification": "bf16_multidomain_feasibility_pilot",
    },
    {
        "registration_id": "E24b",
        "path": (
            "results/baseline/"
            "multidomain_pilot_20261214_215402_752768.json"
        ),
        "sha256": (
            "5ace55a9ae1e38196ca088ee702dff99c"
            "b46906aeaf25009a7da1dad55e4cbac"
        ),
        "runner": "experiments/baseline/multidomain_pilot.py",
        "classification": "bf16_output_repeatability",
    },
    {
        "registration_id": "E24c",
        "path": (
            "results/diagnostics/"
            "first_divergence_20261214_221240_755415.json"
        ),
        "sha256": (
            "6f15cb32b1bc1f7d8d59ad86330da3b091"
            "a2c77accc4ea19f3c3f6d3bf91901d"
        ),
        "runner": "experiments/baseline/diagnose_divergence.py",
        "classification": "first_divergence_target_score_diagnostic",
    },
    {
        "registration_id": "E24c-repeat1",
        "path": (
            "results/diagnostics/"
            "first_divergence_20261214_221252_392135.json"
        ),
        "sha256": (
            "831065d198716e0eacf8cd00e7bfed888"
            "a448b0519e2541a5a0c3285b7795103"
        ),
        "runner": "experiments/baseline/diagnose_divergence.py",
        "classification": "first_divergence_target_score_repeat",
    },
    {
        "registration_id": "E24c-repeat2",
        "path": (
            "results/diagnostics/"
            "first_divergence_20261214_221302_230936.json"
        ),
        "sha256": (
            "17f4ae7fee7deacae7800441f2e852c52"
            "b4818ceca3eb39cf3496c27c922b98f"
        ),
        "runner": "experiments/baseline/diagnose_divergence.py",
        "classification": "first_divergence_target_score_repeat",
    },
    {
        "registration_id": "E24d-1",
        "path": (
            "results/diagnostics/"
            "configuration_sdpa_gamma1_20261214_224126_870810.json"
        ),
        "sha256": (
            "31790f89dff029f5d10bba93f1d0a73a"
            "63e3e24c8345e57e4758ae70fabee10f"
        ),
        "runner": "experiments/baseline/diagnose_configuration.py",
        "classification": "bf16_speculation_length_diagnostic",
    },
    {
        "registration_id": "E24d-2",
        "path": (
            "results/diagnostics/"
            "configuration_eager_gamma4_20261214_224509_213416.json"
        ),
        "sha256": (
            "9e17dcb0354a4aed5bb5d2bda1277e0a"
            "3edc75ba96ea910c9e6e644481e8dd06"
        ),
        "runner": "experiments/baseline/diagnose_configuration.py",
        "classification": "bf16_attention_backend_diagnostic",
    },
    {
        "registration_id": "E24e",
        "path": (
            "results/diagnostics/"
            "configuration_fp16_sdpa_gamma4_20261214_231402_400683.json"
        ),
        "sha256": (
            "75cd4f4fe00f82d082d58f0cc56ed120e"
            "3e36b16474395c63ba0aeea529e9d1a"
        ),
        "runner": "experiments/baseline/diagnose_configuration.py",
        "classification": "fp16_precision_diagnostic",
    },
    {
        "registration_id": "E24e-repeat",
        "path": (
            "results/diagnostics/"
            "configuration_fp16_sdpa_gamma4_20261214_232824_303276.json"
        ),
        "sha256": (
            "7f82a03c750e7def15f7d9d61ae8d7c1"
            "74dbff8a9f9b61822deab3b411369b88"
        ),
        "runner": "experiments/baseline/diagnose_configuration.py",
        "classification": "fp16_output_repeatability",
    },
]


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def descriptor(path):

    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def historical_source_hash(commit, path):

    data = subprocess.check_output(
        ["git", "show", f"{commit}:{path}"],
        cwd=ROOT,
    )

    return hashlib.sha256(data).hexdigest()


def first_mismatch(a, b):

    for i, (x, y) in enumerate(zip(a, b)):

        if x != y:
            return i

    if len(a) != len(b):
        return min(len(a), len(b))

    return None


def index_pairs(artifact):

    rows = artifact["paired_trials"]

    result = {
        row["prompt_id"]: row
        for row in rows
    }

    assert len(result) == len(rows) == 9

    return result


def tokens(row, method):

    ids = row[method]["generated_token_ids"]

    assert len(ids) == row[method]["generated_tokens"]

    return ids


def summarize_configuration(artifact, reference):

    pairs = index_pairs(artifact)

    assert set(pairs) == set(reference)

    summaries = []

    for prompt_id, row in pairs.items():

        original = reference[prompt_id]

        ar = tokens(row, "autoregressive")
        sd = tokens(row, "speculative")

        ar_original = tokens(original, "autoregressive")
        sd_original = tokens(original, "speculative")

        equivalent = ar == sd

        position = first_mismatch(ar, sd)

        assert equivalent == row[
            "comparison"
        ]["same_generated_tokens"]

        assert position == row[
            "comparison"
        ]["first_mismatch"]

        summaries.append({
            "prompt_id": prompt_id,
            "dataset": row["dataset"],
            "input_tokens": row["input_tokens"],

            "ar_output_tokens": len(ar),
            "sd_output_tokens": len(sd),

            "exact_equivalence": equivalent,
            "first_mismatch": position,

            "ar_matches_original_bf16_ar":
                ar == ar_original,

            "sd_matches_original_bf16_sd":
                sd == sd_original,

            "sd_matches_original_bf16_ar":
                sd == ar_original,

            "previous_mismatch_resolved": (
                ar_original != sd_original
                and equivalent
            ),

            "new_mismatch_introduced": (
                ar_original == sd_original
                and not equivalent
            ),

            "ar_latency_ms_per_token":
                row["autoregressive"]["latency_ms_per_token"],

            "sd_latency_ms_per_token":
                row["speculative"]["latency_ms_per_token"],

            "speedup":
                row["comparison"]["speedup"],

            "ar_peak_allocated_gib":
                row["autoregressive"]["peak_allocated_gib"],

            "sd_peak_allocated_gib":
                row["speculative"]["peak_allocated_gib"],
        })

    summary = {
        "precision": artifact["precision"],
        "attention_implementation":
            artifact["attention_implementation"],
        "gamma": artifact["gamma"],

        "completed_pairs": len(summaries),

        "exact_equivalence_pairs": sum(
            row["exact_equivalence"]
            for row in summaries
        ),

        "ar_matches_original_bf16_ar": sum(
            row["ar_matches_original_bf16_ar"]
            for row in summaries
        ),

        "sd_matches_original_bf16_sd": sum(
            row["sd_matches_original_bf16_sd"]
            for row in summaries
        ),

        "sd_matches_original_bf16_ar": sum(
            row["sd_matches_original_bf16_ar"]
            for row in summaries
        ),

        "previous_mismatches_resolved": sum(
            row["previous_mismatch_resolved"]
            for row in summaries
        ),

        "new_mismatches_introduced": sum(
            row["new_mismatch_introduced"]
            for row in summaries
        ),

        "maximum_peak_allocated_gib": max(
            max(
                row["ar_peak_allocated_gib"],
                row["sd_peak_allocated_gib"],
            )
            for row in summaries
        ),

        "prompts_with_lower_sd_latency": sum(
            row["speedup"] > 1
            for row in summaries
        ),

        "mean_individual_prompt_speedup": (
            sum(
                row["speedup"]
                for row in summaries
            ) / len(summaries)
        ),

        "prompt_results": summaries,
    }

    assert summary["exact_equivalence_pairs"] == (
        artifact["summary"]["exact_equivalence_pairs"]
    )

    return summary


def compare_repeated_outputs(first, second):

    a = index_pairs(first)
    b = index_pairs(second)

    assert set(a) == set(b)

    ar = 0
    sd = 0

    for prompt_id in a:

        for field in [
            "input_tokens",
            "execution_order",
        ]:

            assert a[prompt_id][field] == b[prompt_id][field]

        ar += (
            tokens(a[prompt_id], "autoregressive")
            == tokens(b[prompt_id], "autoregressive")
        )

        sd += (
            tokens(a[prompt_id], "speculative")
            == tokens(b[prompt_id], "speculative")
        )

    return {
        "prompts": len(a),
        "ar_exact_repeatability": ar,
        "sd_exact_repeatability": sd,
        "all_generated_sequences_reproduced": (
            ar == sd == len(a)
        ),
    }


def main():

    assert sha256(PROTOCOL) == PROTOCOL_SHA256

    protocol = yaml.safe_load(
        PROTOCOL.read_text()
    )

    assert protocol["protocol_version"] == 2

    loaded = {}

    registered = []

    source_checks = 0

    unique_sources = set()

    for entry in ARTIFACTS:

        path = ROOT / entry["path"]

        assert sha256(path) == entry["sha256"]

        artifact = json.loads(path.read_text())

        commit = artifact["git_commit"]

        sources = artifact.get("source_sha256")

        if sources is None:

            sources = {
                entry["runner"]: artifact["runner_sha256"]
            }

        for name, expected in sources.items():

            actual = historical_source_hash(
                commit,
                name,
            )

            assert actual == expected, (
                commit,
                name,
            )

            source_checks += 1

            unique_sources.add((commit, name))

        historical_runner = historical_source_hash(
            commit,
            entry["runner"],
        )

        assert historical_runner == sources[
            entry["runner"]
        ]

        record = {
            **entry,
            "bytes": path.stat().st_size,
            "execution_git_commit": commit,

            "execution_runner_sha256":
                historical_runner,

            "current_runner_sha256":
                sha256(ROOT / entry["runner"]),

            "recorded_source_sha256": sources,

            "recorded_source_checks_verified":
                len(sources),

            "source_provenance_scope": (
                "runner_only"
                if len(sources) == 1
                else "recorded_source_inventory"
            ),

            "hardware": artifact["hardware"],

            "timestamp_utc": artifact["timestamp_utc"],

            "status": artifact.get("status"),

            "primary_performance_measurement": False,
        }

        loaded[entry["registration_id"]] = artifact

        registered.append(record)

        print(
            entry["registration_id"],
            "artifact and source provenance: PASS",
        )

    assert source_checks == 73
    assert len(unique_sources) == 36

    reference = index_pairs(loaded["E24"])

    paired_ids = [
        "E24",
        "E24b",
        "E24d-1",
        "E24d-2",
        "E24e",
        "E24e-repeat",
    ]

    configurations = {
        name: summarize_configuration(
            loaded[name],
            reference,
        )
        for name in paired_ids
    }

    assert [
        configurations[name]["exact_equivalence_pairs"]
        for name in paired_ids
    ] == [4, 4, 5, 5, 9, 9]

    bf16_repeat = compare_repeated_outputs(
        loaded["E24"],
        loaded["E24b"],
    )

    fp16_repeat = compare_repeated_outputs(
        loaded["E24e"],
        loaded["E24e-repeat"],
    )

    assert bf16_repeat[
        "all_generated_sequences_reproduced"
    ]

    assert fp16_repeat[
        "all_generated_sequences_reproduced"
    ]

    diagnostics = loaded["E24c"]["results"]

    for name in ["E24c-repeat1", "E24c-repeat2"]:

        assert loaded[name]["results"] == diagnostics

    assert len(diagnostics) == 2

    diagnostic_generations = 0

    for row in diagnostics:

        assert row["ar_historical_output_match"]
        assert row["sd_historical_output_match"]

        diagnostic_generations += 2

    assert diagnostic_generations == 4

    diagnostics_sha256 = hashlib.sha256(
        json.dumps(
            diagnostics,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    assert diagnostics_sha256 == (
        "648ce23bccfe4d8d4ddbca1911f150ba4"
        "940eeddd70fe239837e35387330367b"
    )

    manifest = {
        "manifest_version": 1,

        "evidence_series": "E24",

        "classification":
            "numerical_correctness_investigation",

        "generated_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "protocol_amendment": descriptor(PROTOCOL),

        "protocol_commit":
            "8164a12",

        "frozen_dataset_manifest": descriptor(
            ROOT / "docs/evaluation_dataset_manifest.json"
        ),

        "frozen_validation_manifest": descriptor(
            ROOT / "docs/evaluation_validation_manifest.json"
        ),

        "manifest_generator": descriptor(
            Path(__file__).resolve()
        ),

        "registered_artifacts": registered,

        "diagnostic_workload": [
            {
                "prompt_id": prompt_id,
                "dataset": row["dataset"],
                "source_index": row["source_index"],
                "input_tokens": row["input_tokens"],
                "prompt_sha256": row["prompt_sha256"],
            }
            for prompt_id, row in reference.items()
        ],

        "configuration_results": configurations,

        "bf16_repeatability": bf16_repeat,

        "fp16_repeatability": fp16_repeat,

        "score_diagnostics": {
            "executions": 3,
            "prompts_per_execution": 2,
            "generations": 12,
            "recorded_results_identical": True,
            "recorded_results_sha256": diagnostics_sha256,
            "results": diagnostics,
        },

        "validation": {
            "raw_artifacts_verified": len(registered),
            "historical_source_checks": source_checks,
            "unique_commit_source_combinations":
                len(unique_sources),

            "paired_executions": len(paired_ids),

            "paired_generations": (
                len(paired_ids) * 9 * 2
            ),

            "score_collection_generations": 12,

            "model_weights_loaded": False,
            "gpu_execution": False,
        },

        "decision": {
            "primary_inference_precision": "float16",
            "attention_implementation": "sdpa",
            "primary_gamma": 4,

            "diagnostic_subset_size": 9,
            "previously_unused_subset_size": 291,
            "complete_benchmark_size": 300,

            "preserve_original_bf16_evidence": True,

            "pool_bf16_and_fp16_timings": False,

            "universal_exact_equivalence_established":
                False,

            "further_preliminary_precision_search":
                "not_planned",
        },

        "scientific_observations": {
            "first": "O48",
            "last": "O87",
            "count": 40,
        },

        "limitations": [
            "Nine prompts were used for configuration selection.",
            "Remaining 291 prompts require independent evaluation.",
            "Repeated runs are not additional independent prompts.",
            "Only one of five original failing prompts received detailed score diagnostics.",
            "The E24c executions overlapped within one allocation.",
            "E24c retained numerical summaries, not full raw logit vectors.",
            "E24c recorded runner-only source checksums.",
            "Kernel-level cause of BF16 divergence remains unresolved.",
            "FP16 changes three original BF16 AR sequences.",
            "Diagnostic timings are not primary benchmark estimates.",
            "FP16 exactness at other gamma values is unverified.",
            "Distilled and optimized inference equivalence remains unverified.",
            "The incomplete earlier E24 execution is outside this completed-artifact inventory.",
        ],

        "figure_generation_complete": False,

        "regeneration_command": (
            "python scripts/build_numerical_correctness_manifest.py"
        ),
    }

    if OUTPUT.exists():

        previous = json.loads(OUTPUT.read_text())

        assert previous["registered_artifacts"] == (
            manifest["registered_artifacts"]
        ), "Historical numerical evidence changed"

    OUTPUT.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n===== FINAL RESULT =====")

    print("Registered artifacts:", len(registered))

    print("Historical source checks:", source_checks)

    print("Unique commit/source combinations:",
          len(unique_sources))

    print("Paired executions:", len(paired_ids))

    print("Paired generations:", len(paired_ids) * 18)

    print("Score-collection generations: 12")

    print("FP16 repeatability: PASS")

    print("Diagnostic summary repeatability: PASS")

    print("Manifest:", OUTPUT)

    print("Manifest SHA256:", sha256(OUTPUT))

    print("Numerical correctness manifest: PASS")


if __name__ == "__main__":
    main()
