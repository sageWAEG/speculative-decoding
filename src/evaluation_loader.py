"""Offline loader for the frozen evaluation benchmark.

Load and validate selected evaluation records without
accessing source datasets, the Hugging Face Hub,
or language-model weights.
"""

import json

from pathlib import Path
from typing import List, Optional

from src.evaluation_data import (
    EvaluationRecord,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT / "docs/evaluation_dataset_manifest.json"
)

DATASET_NAMES = (
    "humaneval",
    "gsm8k",
    "cnn_dailymail",
)

REFERENCE_FIELDS = {
    "humaneval": {
        "canonical_solution",
        "test",
        "entry_point",
    },

    "gsm8k": {
        "answer",
    },

    "cnn_dailymail": {
        "highlights",
    },
}


# ==================================================
# Manifest validation
# ==================================================

def load_frozen_evaluation_manifest(
    path: Optional[Path] = None,
) -> dict:

    if path is None:
        path = MANIFEST_PATH

    manifest = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    if manifest["manifest_version"] != 1:
        raise ValueError(
            "Unsupported evaluation manifest version"
        )

    if manifest["evidence_id"] != "E23":
        raise ValueError(
            "Unexpected evaluation evidence identifier"
        )

    if manifest["benchmark_frozen"] is not True:
        raise ValueError(
            "Evaluation benchmark is not frozen"
        )

    if set(manifest["datasets"]) != set(DATASET_NAMES):
        raise ValueError(
            "Unexpected evaluation dataset inventory"
        )

    selection = manifest["selection_policy"]

    if selection["samples_per_dataset"] != 100:
        raise ValueError(
            "Unexpected evaluation sample count"
        )

    if selection["seed"] != 42:
        raise ValueError(
            "Unexpected evaluation selection seed"
        )

    if selection["without_replacement"] is not True:
        raise ValueError(
            "Evaluation must sample without replacement"
        )

    if selection["performance_based_selection"] is not False:
        raise ValueError(
            "Performance-based selection is prohibited"
        )

    if selection["allow_posthoc_resampling"] is not False:
        raise ValueError(
            "Post-hoc resampling is prohibited"
        )

    policy = manifest["input_policy"]

    if policy["truncation_policy"] != "none":
        raise ValueError(
            "Evaluation prompt truncation is prohibited"
        )

    if policy["max_input_tokens"] is not None:
        raise ValueError(
            "Unexpected benchmark-specific input cap"
        )

    if policy["enforce_model_context_limit"] is not True:
        raise ValueError(
            "Model context limits must be enforced"
        )

    if manifest["totals"]["selected_records"] != 300:
        raise ValueError(
            "Unexpected total evaluation record count"
        )

    if manifest["totals"]["selected_input_tokens"] != 109456:
        raise ValueError(
            "Unexpected total evaluation input-token count"
        )

    return manifest


# ==================================================
# Individual record validation
# ==================================================

def validate_frozen_record(
    record: EvaluationRecord,
    registered: dict,
    dataset_name: str,
    dataset_manifest: dict,
    context_limit: int,
    max_new_tokens: int,
) -> None:

    if record.dataset != dataset_name:
        raise ValueError(
            f"Dataset mismatch: {record.prompt_id}"
        )

    if record.dataset_revision != dataset_manifest["revision"]:
        raise ValueError(
            f"Dataset revision mismatch: {record.prompt_id}"
        )

    if record.split != dataset_manifest["split"]:
        raise ValueError(
            f"Dataset split mismatch: {record.prompt_id}"
        )

    for field in [
        "prompt_id",
        "source_id",
        "source_index",
        "prompt_sha256",
        "input_tokens",
    ]:

        if getattr(record, field) != registered[field]:
            raise ValueError(
                f"Registered {field} mismatch: "
                f"{record.prompt_id}"
            )

    count = record.input_tokens

    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
    ):
        raise ValueError(
            f"Invalid input token count: {record.prompt_id}"
        )

    if count + max_new_tokens > context_limit:
        raise ValueError(
            f"Context limit exceeded: {record.prompt_id}"
        )

    expected_fields = REFERENCE_FIELDS[dataset_name]

    if not isinstance(record.reference, dict):
        raise ValueError(
            f"Invalid reference data: {record.prompt_id}"
        )

    if set(record.reference) != expected_fields:
        raise ValueError(
            f"Reference field mismatch: {record.prompt_id}"
        )

    for field, value in record.reference.items():

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Invalid reference field {field}: "
                f"{record.prompt_id}"
            )


# ==================================================
# Frozen dataset loader
# ==================================================

def load_frozen_evaluation_dataset(
    dataset_name: str,
    manifest_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> List[EvaluationRecord]:

    if dataset_name not in DATASET_NAMES:
        raise ValueError(
            f"Unsupported evaluation dataset: {dataset_name}"
        )

    if project_root is None:
        project_root = ROOT

    project_root = Path(project_root).resolve()

    if manifest_path is None:
        manifest_path = (
            project_root / "docs/evaluation_dataset_manifest.json"
        )

    manifest = load_frozen_evaluation_manifest(
        manifest_path
    )

    dataset = manifest["datasets"][dataset_name]

    output = dataset["output_artifact"]

    path = (
        project_root / output["path"]
    ).resolve()

    expected_path = (
        project_root / "data/eval" / f"{dataset_name}.jsonl"
    ).resolve()

    if path != expected_path:
        raise ValueError(
            f"Unexpected evaluation dataset path: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen evaluation dataset missing: {path}"
        )

    if path.stat().st_size != output["bytes"]:
        raise ValueError(
            f"Frozen dataset size mismatch: {dataset_name}"
        )

    if sha256_file(path) != output["sha256"]:
        raise ValueError(
            f"Frozen dataset checksum mismatch: {dataset_name}"
        )

    records = []

    with path.open(encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                raise ValueError(
                    f"Unexpected empty JSONL line: {dataset_name}"
                )

            record = EvaluationRecord(
                **json.loads(line)
            )

            records.append(record)

    expected_count = manifest[
        "selection_policy"
    ]["samples_per_dataset"]

    registered = dataset["selected_records"]

    if len(records) != expected_count:
        raise ValueError(
            f"Unexpected record count: {dataset_name}"
        )

    if len(registered) != expected_count:
        raise ValueError(
            f"Manifest record count mismatch: {dataset_name}"
        )

    context_limit = manifest[
        "input_policy"
    ]["shared_model_context_limit"]

    max_new_tokens = manifest[
        "generation_configuration"
    ]["max_new_tokens"]

    for record, identity in zip(records, registered):

        validate_frozen_record(
            record=record,
            registered=identity,
            dataset_name=dataset_name,
            dataset_manifest=dataset,
            context_limit=context_limit,
            max_new_tokens=max_new_tokens,
        )

    if len({
        record.prompt_id for record in records
    }) != expected_count:
        raise ValueError(
            f"Duplicate prompt identifiers: {dataset_name}"
        )

    if len({
        record.prompt for record in records
    }) != expected_count:
        raise ValueError(
            f"Duplicate evaluation prompts: {dataset_name}"
        )

    indices = [
        record.source_index
        for record in records
    ]

    if len(set(indices)) != expected_count:
        raise ValueError(
            f"Duplicate source indices: {dataset_name}"
        )

    if indices != sorted(indices):
        raise ValueError(
            f"Unexpected serialization order: {dataset_name}"
        )

    token_count = sum(
        record.input_tokens
        for record in records
    )

    expected_tokens = dataset[
        "selected_statistics"
    ]["total_input_tokens"]

    if token_count != expected_tokens:
        raise ValueError(
            f"Input token inventory mismatch: {dataset_name}"
        )

    return records


# ==================================================
# Complete benchmark loader
# ==================================================

def load_frozen_evaluation_benchmark(
    manifest_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> List[EvaluationRecord]:

    records = []

    for name in DATASET_NAMES:

        records.extend(
            load_frozen_evaluation_dataset(
                name,
                manifest_path=manifest_path,
                project_root=project_root,
            )
        )

    if len(records) != 300:
        raise ValueError(
            "Unexpected complete benchmark size"
        )

    if len({
        record.prompt_id for record in records
    }) != 300:
        raise ValueError(
            "Duplicate global prompt identifiers"
        )

    if len({
        record.prompt_sha256 for record in records
    }) != 300:
        raise ValueError(
            "Duplicate global prompt hashes"
        )

    if sum(
        record.input_tokens for record in records
    ) != 109456:
        raise ValueError(
            "Complete benchmark token inventory mismatch"
        )

    return records
