"""Regression tests for the frozen evaluation loader.

Uses synthetic records and temporary files.
Does not require cached datasets, models, or GPUs.
"""

import copy
import json

from dataclasses import replace

import pytest

from src.evaluation_data import (
    EvaluationRecord,
    sha256_file,
    sha256_text,
)

from src.evaluation_loader import (
    DATASET_NAMES,
    load_frozen_evaluation_manifest,
    load_frozen_evaluation_dataset,
    load_frozen_evaluation_benchmark,
    validate_frozen_record,
)


# ==================================================
# Synthetic fixtures
# ==================================================

def make_record(index):

    prompt = f"Question: Synthetic question {index}?\n\nAnswer:"

    return EvaluationRecord(
        prompt_id=f"gsm8k:{index}",
        dataset="gsm8k",
        dataset_revision="a" * 40,
        split="test",
        source_id=str(index),
        source_index=index,
        domain="mathematical_reasoning",
        prompt_template="question_answer",
        prompt=prompt,
        prompt_sha256=sha256_text(prompt),
        reference={
            "answer": f"Reference answer {index}",
        },
        input_tokens=10,
    )


def identity(record):

    return {
        "prompt_id": record.prompt_id,
        "source_id": record.source_id,
        "source_index": record.source_index,
        "prompt_sha256": record.prompt_sha256,
        "input_tokens": record.input_tokens,
    }


@pytest.fixture
def record():

    return make_record(0)


@pytest.fixture
def dataset_manifest():

    return {
        "revision": "a" * 40,
        "split": "test",
    }


@pytest.fixture
def manifest():

    return {
        "manifest_version": 1,

        "evidence_id": "E23",

        "benchmark_frozen": True,

        "datasets": {
            name: {}
            for name in DATASET_NAMES
        },

        "selection_policy": {
            "samples_per_dataset": 100,
            "seed": 42,
            "without_replacement": True,
            "performance_based_selection": False,
            "allow_posthoc_resampling": False,
        },

        "input_policy": {
            "truncation_policy": "none",
            "max_input_tokens": None,
            "enforce_model_context_limit": True,
            "shared_model_context_limit": 131072,
        },

        "generation_configuration": {
            "max_new_tokens": 64,
        },

        "totals": {
            "selected_records": 300,
            "selected_input_tokens": 109456,
        },
    }


# ==================================================
# Manifest validation
# ==================================================

def write_manifest(path, manifest):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return path


def test_valid_manifest(tmp_path, manifest):

    path = write_manifest(
        tmp_path / "manifest.json",
        manifest,
    )

    assert load_frozen_evaluation_manifest(
        path
    ) == manifest


@pytest.mark.parametrize(
    "field,value",
    [
        ("manifest_version", 2),
        ("evidence_id", "incorrect"),
        ("benchmark_frozen", False),
        ("datasets", {"gsm8k": {}}),
    ],
)
def test_invalid_manifest_fields(
    tmp_path,
    manifest,
    field,
    value,
):

    manifest[field] = value

    path = write_manifest(
        tmp_path / "manifest.json",
        manifest,
    )

    with pytest.raises(ValueError):

        load_frozen_evaluation_manifest(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("samples_per_dataset", 99),
        ("seed", 123),
        ("without_replacement", False),
        ("performance_based_selection", True),
        ("allow_posthoc_resampling", True),
    ],
)
def test_invalid_selection_policy(
    tmp_path,
    manifest,
    field,
    value,
):

    manifest["selection_policy"][field] = value

    path = write_manifest(
        tmp_path / "manifest.json",
        manifest,
    )

    with pytest.raises(ValueError):

        load_frozen_evaluation_manifest(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("truncation_policy", "truncate"),
        ("max_input_tokens", 512),
        ("enforce_model_context_limit", False),
    ],
)
def test_invalid_input_policy(
    tmp_path,
    manifest,
    field,
    value,
):

    manifest["input_policy"][field] = value

    path = write_manifest(
        tmp_path / "manifest.json",
        manifest,
    )

    with pytest.raises(ValueError):

        load_frozen_evaluation_manifest(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("selected_records", 299),
        ("selected_input_tokens", 109455),
    ],
)
def test_invalid_manifest_totals(
    tmp_path,
    manifest,
    field,
    value,
):

    manifest["totals"][field] = value

    path = write_manifest(
        tmp_path / "manifest.json",
        manifest,
    )

    with pytest.raises(ValueError):

        load_frozen_evaluation_manifest(path)


# ==================================================
# Individual record validation
# ==================================================

def check_record(record, registered, dataset_manifest):

    validate_frozen_record(
        record=record,
        registered=registered,
        dataset_name="gsm8k",
        dataset_manifest=dataset_manifest,
        context_limit=100,
        max_new_tokens=10,
    )


def test_valid_record(record, dataset_manifest):

    check_record(
        record,
        identity(record),
        dataset_manifest,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset", "humaneval"),
        ("dataset_revision", "b" * 40),
        ("split", "train"),
    ],
)
def test_record_provenance_mismatch(
    record,
    dataset_manifest,
    field,
    value,
):

    changed = replace(
        record,
        **{field: value},
    )

    with pytest.raises(ValueError):

        check_record(
            changed,
            identity(record),
            dataset_manifest,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("prompt_id", "incorrect"),
        ("source_id", "incorrect"),
        ("source_index", 99),
        ("prompt_sha256", "0" * 64),
        ("input_tokens", 999),
    ],
)
def test_registered_identity_mismatch(
    record,
    dataset_manifest,
    field,
    value,
):

    registered = identity(record)

    registered[field] = value

    with pytest.raises(
        ValueError,
        match="Registered",
    ):

        check_record(
            record,
            registered,
            dataset_manifest,
        )


def test_exact_context_boundary(
    record,
    dataset_manifest,
):

    changed = replace(
        record,
        input_tokens=90,
    )

    check_record(
        changed,
        identity(changed),
        dataset_manifest,
    )


def test_context_violation(
    record,
    dataset_manifest,
):

    changed = replace(
        record,
        input_tokens=91,
    )

    with pytest.raises(
        ValueError,
        match="Context limit exceeded",
    ):

        check_record(
            changed,
            identity(changed),
            dataset_manifest,
        )


@pytest.mark.parametrize(
    "count",
    [None, True, 2.5],
)
def test_invalid_input_token_count(
    record,
    dataset_manifest,
    count,
):

    changed = replace(
        record,
        input_tokens=count,
    )

    with pytest.raises(
        ValueError,
        match="Invalid input token count",
    ):

        check_record(
            changed,
            identity(changed),
            dataset_manifest,
        )


@pytest.mark.parametrize(
    "reference",
    [
        {},
        {"unexpected": "value"},
        {"answer": ""},
        {"answer": "  "},
        {"answer": 123},
        {"answer": "valid", "extra": "invalid"},
        ["invalid"],
    ],
)
def test_invalid_reference_fields(
    record,
    dataset_manifest,
    reference,
):

    changed = replace(
        record,
        reference=reference,
    )

    with pytest.raises(ValueError):

        check_record(
            changed,
            identity(changed),
            dataset_manifest,
        )


# ==================================================
# Frozen JSONL loading
# ==================================================

@pytest.fixture
def frozen_dataset(tmp_path, manifest):

    records = [
        make_record(index)
        for index in range(100)
    ]

    path = tmp_path / "data/eval/gsm8k.jsonl"

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(record.to_dict())
                + "\n"
            )

    manifest["datasets"]["gsm8k"] = {
        "revision": "a" * 40,
        "split": "test",

        "output_artifact": {
            "path": "data/eval/gsm8k.jsonl",
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        },

        "selected_records": [
            identity(record)
            for record in records
        ],

        "selected_statistics": {
            "total_input_tokens": 1000,
        },
    }

    manifest_path = write_manifest(
        tmp_path / "docs/evaluation_dataset_manifest.json",
        manifest,
    )

    return {
        "root": tmp_path,
        "path": path,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "records": records,
    }


def load_fixture(fixture):

    return load_frozen_evaluation_dataset(
        "gsm8k",
        project_root=fixture["root"],
        manifest_path=fixture["manifest_path"],
    )


def update_fixture_manifest(fixture):

    write_manifest(
        fixture["manifest_path"],
        fixture["manifest"],
    )


def test_frozen_dataset_round_trip(frozen_dataset):

    assert load_fixture(
        frozen_dataset
    ) == frozen_dataset["records"]


def test_unsupported_dataset():

    with pytest.raises(
        ValueError,
        match="Unsupported evaluation dataset",
    ):

        load_frozen_evaluation_dataset("unsupported")


def test_missing_dataset_file(frozen_dataset):

    frozen_dataset["path"].unlink()

    with pytest.raises(FileNotFoundError):

        load_fixture(frozen_dataset)


def test_dataset_size_mismatch(frozen_dataset):

    with frozen_dataset["path"].open("a") as file:

        file.write("\n")

    with pytest.raises(
        ValueError,
        match="size mismatch",
    ):

        load_fixture(frozen_dataset)


def test_dataset_checksum_mismatch(frozen_dataset):

    path = frozen_dataset["path"]

    original = path.read_bytes()

    changed = original.replace(
        b"Synthetic",
        b"synthetic",
        1,
    )

    assert len(original) == len(changed)
    assert original != changed

    path.write_bytes(changed)

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):

        load_fixture(frozen_dataset)


def test_unexpected_dataset_path(frozen_dataset):

    output = frozen_dataset["manifest"][
        "datasets"
    ]["gsm8k"]["output_artifact"]

    output["path"] = "data/eval/incorrect.jsonl"

    update_fixture_manifest(frozen_dataset)

    with pytest.raises(
        ValueError,
        match="Unexpected evaluation dataset path",
    ):

        load_fixture(frozen_dataset)


def test_manifest_record_count_mismatch(frozen_dataset):

    frozen_dataset["manifest"]["datasets"]["gsm8k"][
        "selected_records"
    ].pop()

    update_fixture_manifest(frozen_dataset)

    with pytest.raises(
        ValueError,
        match="Manifest record count mismatch",
    ):

        load_fixture(frozen_dataset)


def test_token_inventory_mismatch(frozen_dataset):

    frozen_dataset["manifest"]["datasets"]["gsm8k"][
        "selected_statistics"
    ]["total_input_tokens"] = 999

    update_fixture_manifest(frozen_dataset)

    with pytest.raises(
        ValueError,
        match="Input token inventory mismatch",
    ):

        load_fixture(frozen_dataset)


def test_registered_record_mismatch(frozen_dataset):

    frozen_dataset["manifest"]["datasets"]["gsm8k"][
        "selected_records"
    ][0]["source_id"] = "incorrect"

    update_fixture_manifest(frozen_dataset)

    with pytest.raises(
        ValueError,
        match="Registered source_id mismatch",
    ):

        load_fixture(frozen_dataset)
