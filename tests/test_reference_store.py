"""CPU-only regression tests for reference checkpoint storage."""

import copy
import json
import multiprocessing
import subprocess
import sys

from pathlib import Path

import pytest

from src.reference_store import (
    DATASET_NAMES,
    SCHEMA_VERSION,
    ReferenceStore,
    atomic_write_json,
    checkpoint_filename,
    json_sha256,
    seal_record,
    verify_record_checksum,
)


@pytest.fixture
def signature():

    return {
        "experiment_id": "E05a",

        "target_model_id":
            "meta-llama/Llama-3.1-8B",

        "target_revision":
            "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",

        "target_dtype": "float16",

        "attention_implementation": "sdpa",

        "protocol_sha256": "a" * 64,

        "benchmark_manifest_sha256": "b" * 64,

        "generation_config": {
            "max_new_tokens": 64,
            "do_sample": False,
            "seed": 42,
            "use_cache": True,
        },

        "eos_token_id": 128001,
    }


@pytest.fixture
def identity():

    return {
        "dataset": "humaneval",

        "prompt_id": "humaneval:HumanEval/23",

        "source_index": 23,

        "prompt_sha256": "c" * 64,

        "input_tokens": 39,

        "input_token_ids_sha256": "d" * 64,
    }


@pytest.fixture
def store(tmp_path, signature):

    result = ReferenceStore(
        tmp_path / "references",
        signature,
    )

    result.initialize()

    return result


def make_record(store, identity, ids=None):

    if ids is None:

        ids = [100, 200, 128001]

    return seal_record({
        **identity,

        "schema_version": SCHEMA_VERSION,

        "experiment_signature_sha256":
            store.signature_sha256,

        "method": "autoregressive",

        "generated_token_ids": ids,

        "generated_token_ids_sha256":
            json_sha256(ids),

        "generated_tokens": len(ids),

        "generated_text": "Synthetic test output",

        "ended_with_eos":
            ids[-1] == 128001 if ids else False,

        "reached_token_cap":
            len(ids) == 64,

        "execution": {
            "test": True,
            "git_commit": "synthetic",
        },
    })


@pytest.fixture
def record(store, identity):

    return make_record(
        store,
        identity,
    )


# ==================================================
# Canonical serialization and checksums
# ==================================================

def test_canonical_json_hash_order_independent():

    assert json_sha256({
        "a": 1,
        "b": 2,
    }) == json_sha256({
        "b": 2,
        "a": 1,
    })


def test_hash_changes_with_content():

    assert json_sha256([1, 2]) != (
        json_sha256([1, 3])
    )


def test_seal_record_does_not_modify_input():

    original = {
        "values": [1, 2, 3],
    }

    sealed = seal_record(original)

    assert "record_sha256" not in original

    sealed["values"].append(4)

    assert original["values"] == [1, 2, 3]


def test_record_checksum_passes(record):

    verify_record_checksum(record)


def test_resealing_is_stable(record):

    assert seal_record(record) == record


@pytest.mark.parametrize(
    "field,value",
    [
        ("generated_text", "Altered text"),
        ("generated_tokens", 100),
        ("source_index", 999),
        ("generated_token_ids", [1, 2, 128001]),
        ("execution", {"modified": True}),
        ("ended_with_eos", False),
        ("record_sha256", "0" * 64),
    ],
)
def test_record_tampering_rejected(
    store,
    identity,
    record,
    field,
    value,
):

    record[field] = value

    with pytest.raises(
        ValueError,
        match="record checksum mismatch",
    ):

        store.validate_record(
            record,
            identity,
        )


# ==================================================
# Atomic publication
# ==================================================

def test_atomic_publication(tmp_path):

    path = tmp_path / "record.json"

    value = {
        "record": [1, 2, 3],
    }

    atomic_write_json(
        path,
        value,
    )

    assert json.loads(
        path.read_text()
    ) == value

    assert not list(
        tmp_path.glob("*.tmp")
    )


def test_atomic_publication_no_overwrite(tmp_path):

    path = tmp_path / "record.json"

    atomic_write_json(
        path,
        {"original": True},
    )

    original_bytes = path.read_bytes()

    with pytest.raises(FileExistsError):

        atomic_write_json(
            path,
            {"original": False},
        )

    assert path.read_bytes() == original_bytes

    assert not list(
        tmp_path.glob("*.tmp")
    )


def test_invalid_json_does_not_publish(tmp_path):

    path = tmp_path / "record.json"

    with pytest.raises(ValueError):

        atomic_write_json(
            path,
            {"invalid": float("nan")},
        )

    assert not path.exists()

    assert not list(
        tmp_path.glob("*.tmp")
    )


# ==================================================
# Experiment initialization and compatibility
# ==================================================

def test_store_initialization(store):

    assert store.signature_path.is_file()

    for dataset in DATASET_NAMES:

        assert (
            store.progress_root / dataset
        ).is_dir()


def test_repeated_initialization(store):

    original = store.signature_path.read_bytes()

    store.initialize()

    assert store.signature_path.read_bytes() == original


def test_signature_is_independent_of_input(
    tmp_path,
    signature,
):

    store = ReferenceStore(
        tmp_path,
        signature,
    )

    signature["target_dtype"] = "bfloat16"

    assert store.experiment_signature[
        "target_dtype"
    ] == "float16"


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_dtype", "bfloat16"),

        ("attention_implementation", "eager"),

        ("target_revision", "0" * 40),

        ("protocol_sha256", "1" * 64),

        ("benchmark_manifest_sha256", "2" * 64),

        ("eos_token_id", 128000),
    ],
)
def test_incompatible_resume_rejected(
    store,
    signature,
    field,
    value,
):

    signature[field] = value

    resumed = ReferenceStore(
        store.root,
        signature,
    )

    with pytest.raises(
        ValueError,
        match="experiment signature",
    ):

        resumed.initialize()


def test_changed_generation_config_rejected(
    store,
    signature,
):

    signature["generation_config"][
        "max_new_tokens"
    ] = 128

    with pytest.raises(ValueError):

        ReferenceStore(
            store.root,
            signature,
        ).initialize()


# ==================================================
# Checkpoint identity
# ==================================================

def test_checkpoint_name_is_filesystem_safe():

    filename = checkpoint_filename(
        "humaneval:HumanEval/23"
    )

    assert len(filename) == 69

    assert filename.endswith(".json")

    assert "/" not in filename

    assert ":" not in filename


def test_checkpoint_name_is_deterministic():

    assert checkpoint_filename("prompt") == (
        checkpoint_filename("prompt")
    )


def test_distinct_prompt_names():

    assert checkpoint_filename("prompt1") != (
        checkpoint_filename("prompt2")
    )


@pytest.mark.parametrize(
    "prompt_id",
    ["", " ", None, 123],
)
def test_invalid_prompt_id(prompt_id):

    with pytest.raises(ValueError):

        checkpoint_filename(prompt_id)


def test_unknown_dataset_rejected(store):

    with pytest.raises(ValueError):

        store.checkpoint_path(
            "unknown",
            "prompt",
        )


# ==================================================
# Reference persistence and resumption
# ==================================================

def test_missing_reference(store, identity):

    assert store.load(identity) is None


def test_save_and_reload(
    store,
    identity,
    record,
):

    path = store.save(
        record,
        identity,
    )

    assert path.is_file()

    assert store.load(identity) == record


def test_identical_resubmission(
    store,
    identity,
    record,
):

    path = store.save(
        record,
        identity,
    )

    original = path.read_bytes()

    assert store.save(
        record,
        identity,
    ) == path

    assert path.read_bytes() == original


def test_conflicting_resubmission_rejected(
    store,
    identity,
    record,
):

    store.save(
        record,
        identity,
    )

    conflicting = make_record(
        store,
        identity,
        [101, 200, 128001],
    )

    with pytest.raises(
        ValueError,
        match="Conflicting existing reference",
    ):

        store.save(
            conflicting,
            identity,
        )

    assert store.load(identity) == record


def test_resume_completed_reference(
    store,
    signature,
    identity,
    record,
):

    store.save(
        record,
        identity,
    )

    resumed = ReferenceStore(
        store.root,
        signature,
    )

    resumed.initialize()

    assert resumed.load(identity) == record


def test_resume_missing_reference(
    store,
    identity,
    record,
):

    store.save(
        record,
        identity,
    )

    other = {
        **identity,
        "prompt_id": "humaneval:HumanEval/24",
        "source_index": 24,
    }

    assert store.completed_records(
        [identity, other]
    ) == [record]


def test_duplicate_expected_identity_rejected(
    store,
    identity,
):

    with pytest.raises(
        ValueError,
        match="Duplicate expected identity",
    ):

        store.completed_records(
            [identity, identity]
        )


def test_unexpected_checkpoint_rejected(
    store,
    identity,
    record,
):

    store.save(
        record,
        identity,
    )

    with pytest.raises(
        ValueError,
        match="Unexpected reference checkpoints",
    ):

        store.completed_records([])


def test_corrupted_checkpoint_rejected(
    store,
    identity,
    record,
):

    path = store.save(
        record,
        identity,
    )

    path.write_text(
        '{"invalid_json":'
    )

    with pytest.raises(json.JSONDecodeError):

        store.load(identity)


# ==================================================
# Semantic reference validation
# ==================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 99),

        ("experiment_signature_sha256", "0" * 64),

        ("dataset", "gsm8k"),

        ("prompt_id", "different"),

        ("source_index", 999),

        ("prompt_sha256", "0" * 64),

        ("input_tokens", 999),

        ("input_token_ids_sha256", "0" * 64),

        ("method", "speculative"),

        ("generated_tokens", 999),

        ("generated_token_ids_sha256", "0" * 64),

        ("ended_with_eos", False),

        ("reached_token_cap", True),

        ("generated_text", None),

        ("execution", {}),

        ("execution", None),
    ],
)
def test_invalid_reference_fields(
    store,
    identity,
    record,
    field,
    value,
):

    record[field] = value

    # Recompute the record checksum so the test reaches
    # semantic validation rather than checksum rejection.
    record = seal_record(record)

    with pytest.raises(ValueError):

        store.validate_record(
            record,
            identity,
        )


@pytest.mark.parametrize(
    "ids",
    [
        [],

        [-1, 128001],

        [128256, 128001],

        [True, 128001],

        [1.5, 128001],

        ["1", 128001],

        [1, 2, 3],

        [128001, 1, 128001],

        [100] * 64 + [128001],
    ],
)
def test_invalid_output_sequences(
    store,
    identity,
    ids,
):

    record = make_record(
        store,
        identity,
        ids,
    )

    with pytest.raises(ValueError):

        store.validate_record(
            record,
            identity,
        )


def test_valid_early_eos(
    store,
    identity,
):

    record = make_record(
        store,
        identity,
        [128001],
    )

    assert store.validate_record(
        record,
        identity,
    ) == record


def test_valid_token_cap(
    store,
    identity,
):

    record = make_record(
        store,
        identity,
        [100] * 64,
    )

    assert store.validate_record(
        record,
        identity,
    ) == record


def test_valid_eos_at_token_cap(
    store,
    identity,
):

    record = make_record(
        store,
        identity,
        [100] * 63 + [128001],
    )

    assert store.validate_record(
        record,
        identity,
    ) == record


# ==================================================
# Single-writer locking
# ==================================================

def test_writer_lock_acquisition(store):

    with store.exclusive_writer():

        assert (
            store.root / ".writer.lock"
        ).exists()


def test_second_writer_rejected(
    store,
    signature,
):

    another = ReferenceStore(
        store.root,
        signature,
    )

    with store.exclusive_writer():

        with pytest.raises(
            RuntimeError,
            match="Another reference writer is active",
        ):

            with another.exclusive_writer():

                pytest.fail(
                    "Concurrent writer acquired the lock"
                )


def test_writer_lock_released(store):

    with store.exclusive_writer():

        pass

    with store.exclusive_writer():

        pass


def test_writer_lock_released_after_exception(store):

    with pytest.raises(ValueError):

        with store.exclusive_writer():

            raise ValueError(
                "Synthetic interruption"
            )

    with store.exclusive_writer():

        pass


def test_lock_released_after_process_exit(store):

    program = """
import sys
from src.reference_store import ReferenceStore

store = ReferenceStore(sys.argv[1], {})

with store.exclusive_writer():
    print("LOCKED", flush=True)
    import time
    time.sleep(60)
"""

    process = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            program,
            str(store.root),
        ],

        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:

        assert process.stdout.readline().strip() == (
            "LOCKED"
        )

        with pytest.raises(RuntimeError):

            with store.exclusive_writer():

                pytest.fail(
                    "Parent acquired child's lock"
                )

        process.kill()

        process.wait(timeout=10)

        with store.exclusive_writer():

            pass

    finally:

        if process.poll() is None:

            process.kill()

            process.wait(timeout=10)
