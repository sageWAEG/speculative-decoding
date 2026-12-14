"""Prepare deterministic held-out evaluation subsets.

Uses revision-pinned source datasets and verified
historical token lengths.

No model inference, retokenization, prompt truncation,
or performance-based sample selection is performed.
"""

import hashlib
import json
import platform
import subprocess

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.evaluation_data import (
    EvaluationRecord,
    load_evaluation_config,
    load_source_manifest,
    iter_evaluation_records,
    sha256_file,
)

from src.evaluation_selection import (
    load_length_artifact,
    build_length_index,
    attach_verified_lengths,
    select_evaluation_subset,
)

from src.model_loader import load_model_config


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data/eval"

DATASET_NAMES = [
    "humaneval",
    "gsm8k",
    "cnn_dailymail",
]


# ==================================================
# Git and provenance utilities
# ==================================================

def git_revision():

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def git_status():

    return subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        text=True,
    ).strip()


def describe_file(path):

    path = Path(path)

    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


# ==================================================
# Statistical summaries
# ==================================================

def summarize_records(records):

    lengths = np.asarray(
        [record.input_tokens for record in records],
        dtype=np.int64,
    )

    assert len(lengths) > 1
    assert np.all(lengths > 0)

    quantiles = np.percentile(
        lengths,
        [25, 50, 75, 90, 95, 99],
        method="linear",
    )

    return {
        "num_records": len(lengths),
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "mean": float(lengths.mean()),
        "median": float(quantiles[1]),
        "sample_std": float(lengths.std(ddof=1)),
        "p25": float(quantiles[0]),
        "p75": float(quantiles[2]),
        "p90": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "p99": float(quantiles[5]),
        "iqr": float(quantiles[2] - quantiles[0]),
        "total_input_tokens": int(lengths.sum()),
    }


def compare_distributions(eligible, selected):

    eligible_mean = eligible["mean"]
    selected_mean = selected["mean"]

    difference = selected_mean - eligible_mean

    return {
        "sampling_fraction": (
            selected["num_records"]
            / eligible["num_records"]
        ),
        "mean_difference_tokens": difference,
        "relative_mean_difference_percent": (
            100 * difference / eligible_mean
        ),
        "median_difference_tokens": (
            selected["median"] - eligible["median"]
        ),
        "std_difference_tokens": (
            selected["sample_std"]
            - eligible["sample_std"]
        ),
        "p95_difference_tokens": (
            selected["p95"] - eligible["p95"]
        ),
    }


# ==================================================
# Configuration validation
# ==================================================

def validate_protocol(config, artifact):

    selection = config["selection"]
    policy = config["input_policy"]

    expected_selection = {
        "seed": 42,
        "samples_per_dataset": 100,
        "without_replacement": True,
        "algorithm": "python_random_sample",
        "rng_scope": "independent_per_dataset",
        "duplicate_policy": "keep_lowest_source_index",
        "duplicate_scope": "within_dataset",
        "sampling_population_order":
            "ascending_source_index",
        "serialization_order":
            "ascending_source_index",
        "performance_based_selection": False,
        "allow_posthoc_resampling": False,
    }

    for key, expected in expected_selection.items():

        if selection[key] != expected:

            raise ValueError(
                f"Unexpected selection policy: {key}"
            )

    assert set(config["datasets"]) == set(DATASET_NAMES)

    assert policy["truncation_policy"] == "none"
    assert policy["max_input_tokens"] is None
    assert policy["enforce_model_context_limit"] is True

    assert policy["shared_model_context_limit"] == (
        artifact["shared_context_limit"]
    )

    assert config["generation"]["max_new_tokens"] == (
        artifact["max_new_tokens"]
    )

    assert config["generation"]["batch_size"] == 1

    # Verify that the historical lengths were measured
    # using the currently configured tokenizer source.

    model_config = load_model_config()

    tokenizer_role = model_config["tokenizer"]["source"]

    tokenizer_config = model_config[tokenizer_role]

    assert artifact["tokenizer"]["model_id"] == (
        tokenizer_config["model_id"]
    )

    assert artifact["tokenizer"]["revision"] == (
        tokenizer_config["revision"]
    )

    assert artifact["tokenizer"]["tokenization_kwargs"] == {
        "return_tensors": "pt",
        "return_attention_mask": True,
    }

    print("Selection protocol: PASS")
    print("Tokenizer provenance: PASS")
    print("Context policy: PASS")


# ==================================================
# Output serialization
# ==================================================

def write_jsonl(path, records):

    with path.open("x", encoding="utf-8", newline="\n") as file:

        for record in records:

            file.write(
                json.dumps(
                    record.to_dict(),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )


def validate_jsonl(path, expected_records):

    with path.open(encoding="utf-8") as file:

        restored = [
            EvaluationRecord(**json.loads(line))
            for line in file
        ]

    assert restored == list(expected_records)

    assert len({
        record.prompt_id for record in restored
    }) == len(restored)

    assert len({
        record.prompt for record in restored
    }) == len(restored)

    return len(restored)


# ==================================================
# Main
# ==================================================

def main():

    revision = git_revision()

    status = git_status()

    if status:

        raise RuntimeError(
            "Commit the preparation implementation "
            "before generating the evaluation subsets."
        )

    config = load_evaluation_config()

    source_manifest = load_source_manifest()

    selection = config["selection"]

    policy = config["input_policy"]

    artifact_path = ROOT / policy["length_analysis_artifact"]

    artifact = load_length_artifact(
        artifact_path,
        policy["length_analysis_sha256"],
    )

    validate_protocol(config, artifact)

    # Prevent accidental overwrite or post-hoc resampling.

    expected_outputs = [
        OUTPUT_DIR / f"{name}.jsonl"
        for name in DATASET_NAMES
    ]

    expected_outputs.append(
        OUTPUT_DIR / "selection_metadata.json"
    )

    existing = [
        path for path in expected_outputs
        if path.exists()
    ]

    if existing:

        raise FileExistsError(
            "Evaluation output already exists: "
            + ", ".join(str(path) for path in existing)
        )

    print("\n===== EVALUATION SUBSET PREPARATION =====")

    print("Git revision:", revision)

    print("Git working tree clean:", not bool(status))

    print("Python:", platform.python_version())

    print("Selection seed:", selection["seed"])

    print(
        "Samples per dataset:",
        selection["samples_per_dataset"],
    )

    prepared = {}

    metadata = {}

    global_ids = set()

    total_source = 0
    total_eligible = 0
    total_duplicates = 0
    total_context_exclusions = 0
    total_selected = 0
    total_selected_tokens = 0

    for name in DATASET_NAMES:

        print(f"\n===== {name.upper()} =====")

        dataset = config["datasets"][name]

        source_records = list(
            iter_evaluation_records(
                name,
                config=config,
                manifest=source_manifest,
            )
        )

        assert len(source_records) == (
            dataset["expected_test_records"]
        )

        index = build_length_index(
            name,
            dataset["revision"],
            artifact,
        )

        records = attach_verified_lengths(
            source_records,
            index,
        )

        result = select_evaluation_subset(
            records=records,
            sample_count=selection["samples_per_dataset"],
            seed=selection["seed"],
            context_limit=policy["shared_model_context_limit"],
            max_new_tokens=config["generation"]["max_new_tokens"],
        )

        summary = result.summary()

        eligible_stats = summarize_records(
            result.eligible
        )

        selected_stats = summarize_records(
            result.selected
        )

        comparison = compare_distributions(
            eligible_stats,
            selected_stats,
        )

        selected_ids = {
            record.prompt_id
            for record in result.selected
        }

        assert not (global_ids & selected_ids)

        global_ids.update(selected_ids)

        prepared[name] = result.selected

        metadata[name] = {
            "repository": dataset["repository"],
            "configuration": dataset["configuration"],
            "revision": dataset["revision"],
            "split": dataset["split"],
            "selection_summary": summary,
            "duplicate_exclusions": list(
                result.duplicate_exclusions
            ),
            "context_exclusions": list(
                result.context_exclusions
            ),
            "eligible_statistics": eligible_stats,
            "selected_statistics": selected_stats,
            "distribution_comparison": comparison,
            "selected_records": [
                {
                    "prompt_id": record.prompt_id,
                    "source_id": record.source_id,
                    "source_index": record.source_index,
                    "prompt_sha256": record.prompt_sha256,
                    "input_tokens": record.input_tokens,
                }
                for record in result.selected
            ],
        }

        total_source += summary["source_count"]

        total_eligible += summary["eligible_count"]

        total_duplicates += (
            summary["duplicate_exclusion_count"]
        )

        total_context_exclusions += (
            summary["context_exclusion_count"]
        )

        total_selected += summary["selected_count"]

        total_selected_tokens += (
            selected_stats["total_input_tokens"]
        )

        print("Source records:", summary["source_count"])

        print("Eligible records:", summary["eligible_count"])

        print(
            "Duplicate exclusions:",
            summary["duplicate_exclusion_count"],
        )

        print(
            "Context exclusions:",
            summary["context_exclusion_count"],
        )

        print("Selected records:", summary["selected_count"])

        print("Eligible mean:", eligible_stats["mean"])

        print("Selected mean:", selected_stats["mean"])

        print("Selected median:", selected_stats["median"])

        print("Selected sample SD:", selected_stats["sample_std"])

        print("Selected P95:", selected_stats["p95"])

        print("Selected maximum:", selected_stats["max"])

        print(
            "Selected input tokens:",
            selected_stats["total_input_tokens"],
        )

        print(
            "Relative mean difference (%):",
            comparison["relative_mean_difference_percent"],
        )

        print(
            "Selected source indices:",
            [
                record.source_index
                for record in result.selected
            ],
        )

        if result.duplicate_exclusions:

            print(
                "Duplicate exclusion records:",
                result.duplicate_exclusions,
            )

        print("Selection: PASS")

    # Verify all three selections before writing files.

    assert total_source == 12973

    assert total_eligible == 12971

    assert total_duplicates == 2

    assert total_context_exclusions == 0

    assert total_selected == 300

    assert len(global_ids) == 300

    assert (
        total_eligible
        + total_duplicates
        + total_context_exclusions
        == total_source
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n===== SERIALIZE EVALUATION SUBSETS =====")

    for name in DATASET_NAMES:

        path = OUTPUT_DIR / f"{name}.jsonl"

        records = prepared[name]

        write_jsonl(path, records)

        count = validate_jsonl(path, records)

        assert count == 100

        metadata[name]["output_artifact"] = (
            describe_file(path)
        )

        print("Saved:", path.relative_to(ROOT))

        print("Records:", count)

        print("Bytes:", path.stat().st_size)

        print("SHA256:", sha256_file(path))

        print("JSONL round-trip validation: PASS")

    source_paths = [
        "scripts/prepare_evaluation_subsets.py",
        "src/evaluation_data.py",
        "src/evaluation_selection.py",
        "tests/test_evaluation_selection.py",
        "configs/evaluation.yaml",
        "configs/models.yaml",
        "docs/evaluation_source_manifest.json",
        "docs/input_length_analysis_manifest.json",
    ]

    manifest = {
        "preparation_type":
            "deterministic_held_out_evaluation_selection",

        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "git_commit": revision,

        "git_working_tree_clean": True,

        "source_sha256": {
            path: sha256_file(ROOT / path)
            for path in source_paths
        },

        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },

        "selection_policy": selection,

        "input_policy": policy,

        "length_analysis_artifact":
            describe_file(artifact_path),

        "tokenizer": artifact["tokenizer"],

        "datasets": metadata,

        "totals": {
            "source_records": total_source,
            "eligible_records": total_eligible,
            "duplicate_exclusions": total_duplicates,
            "context_exclusions": total_context_exclusions,
            "selected_records": total_selected,
            "selected_input_tokens": total_selected_tokens,
        },

        "limitations": [
            "Equal sample counts do not imply equal token counts.",
            "Within-domain input-length distributions may differ "
            "from the full eligible populations by sampling variation.",
            "No latency or acceptance measurements were used "
            "for sample selection.",
            "No distillation training overlap check performed yet.",
            "No inference or GPU memory feasibility testing performed.",
        ],
    }

    metadata_path = OUTPUT_DIR / "selection_metadata.json"

    with metadata_path.open("x", encoding="utf-8") as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

        file.write("\n")

    print("\n===== FINAL RESULT =====")

    print("Source records:", total_source)

    print("Eligible records:", total_eligible)

    print("Duplicate exclusions:", total_duplicates)

    print("Context exclusions:", total_context_exclusions)

    print("Selected records:", total_selected)

    print("Selected input tokens:", total_selected_tokens)

    print("Selection metadata:", metadata_path.relative_to(ROOT))

    print("Metadata SHA256:", sha256_file(metadata_path))

    print("Dataset accounting: PASS")
    print("Evaluation subset generation: PASS")
    print("Retokenization: NOT PERFORMED")
    print("Model inference: NOT PERFORMED")
    print("GPU execution: NOT PERFORMED")


if __name__ == "__main__":
    main()
