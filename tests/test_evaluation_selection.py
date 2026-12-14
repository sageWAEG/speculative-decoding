"""Tests for deterministic evaluation subset selection.

All fixtures are synthetic. No downloaded datasets,
model weights, network access, or GPU are required.
"""

import json
import random

from dataclasses import replace

import pytest

from src.evaluation_data import (
    EvaluationRecord,
    sha256_text,
    sha256_file,
)

from src.evaluation_selection import (
    load_length_artifact,
    build_length_index,
    attach_verified_lengths,
    select_evaluation_subset,
)


# ==================================================
# Fixtures
# ==================================================

def make_record(index, text=None, count=10):

    if text is None:
        text = f"Prompt {index}"

    return EvaluationRecord(
        prompt_id=f"synthetic:{index}",
        dataset="synthetic",
        dataset_revision="a" * 40,
        split="test",
        source_id=str(index),
        source_index=index,
        domain="synthetic",
        prompt_template="synthetic",
        prompt=text,
        prompt_sha256=sha256_text(text),
        reference={"answer": f"Reference {index}"},
        input_tokens=count,
    )


@pytest.fixture
def records():

    return [
        make_record(0, "Prompt A", 10),
        make_record(1, "Prompt B", 15),
        make_record(2, "Prompt A", 10),
        make_record(3, "Prompt C", 20),
        make_record(4, "Long prompt D", 95),
        make_record(5, "Prompt E", 25),
    ]


@pytest.fixture
def selection_kwargs():

    return {
        "sample_count": 3,
        "seed": 42,
        "context_limit": 100,
        "max_new_tokens": 10,
    }


@pytest.fixture
def length_artifact():

    records = [
        make_record(0),
        make_record(1, count=20),
        make_record(2, count=30),
    ]

    return {
        "analysis_type":
            "evaluation_source_input_length_analysis",

        "datasets": {
            "synthetic": {
                "dataset_revision": "a" * 40,

                "summary": {
                    "num_records": len(records),
                },

                "records": [
                    {
                        "prompt_id": record.prompt_id,
                        "source_id": record.source_id,
                        "source_index": record.source_index,
                        "prompt_sha256": record.prompt_sha256,
                        "input_tokens": record.input_tokens,
                    }
                    for record in records
                ],
            },
        },
    }


# ==================================================
# Deterministic selection
# ==================================================

def test_deterministic_selection(
    records,
    selection_kwargs,
):

    first = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    second = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert first == second


def test_reversed_input_order(
    records,
    selection_kwargs,
):

    first = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    second = select_evaluation_subset(
        reversed(records),
        **selection_kwargs,
    )

    assert first == second


def test_shuffled_input_order(
    records,
    selection_kwargs,
):

    shuffled = list(records)

    random.Random(123).shuffle(shuffled)

    first = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    second = select_evaluation_subset(
        shuffled,
        **selection_kwargs,
    )

    assert first == second


def test_expected_sample_indices(
    records,
    selection_kwargs,
):

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert [
        record.source_index
        for record in result.selected
    ] == [0, 1, 5]


def test_sampling_without_replacement(
    records,
    selection_kwargs,
):

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert len(result.selected) == 3

    assert len({
        record.prompt_id
        for record in result.selected
    }) == 3

    assert len({
        record.prompt
        for record in result.selected
    }) == 3


def test_global_rng_unchanged(
    records,
    selection_kwargs,
):

    state_before = random.getstate()

    select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert random.getstate() == state_before


def test_serialization_order(
    records,
    selection_kwargs,
):

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    indices = [
        record.source_index
        for record in result.selected
    ]

    assert indices == sorted(indices)


def test_record_preservation(
    records,
    selection_kwargs,
):

    original = {
        record.prompt_id: record
        for record in records
    }

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    for record in result.selected:

        assert record == original[record.prompt_id]


# ==================================================
# Duplicate handling
# ==================================================

def test_lowest_source_index_retained(
    records,
    selection_kwargs,
):

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert [
        record.source_index
        for record in result.eligible
    ] == [0, 1, 3, 5]

    exclusion = result.duplicate_exclusions[0]

    assert exclusion["source_index"] == 2

    assert exclusion["retained_source_index"] == 0

    assert exclusion["reason"] == "exact_duplicate_prompt"


def test_duplicate_token_count_mismatch(
    records,
    selection_kwargs,
):

    records[2] = replace(
        records[2],
        input_tokens=11,
    )

    with pytest.raises(
        ValueError,
        match="Identical prompts have different",
    ):

        select_evaluation_subset(
            records,
            **selection_kwargs,
        )


def test_distinct_whitespace_preserved():

    records = [
        make_record(0, "Prompt", 10),
        make_record(1, "Prompt ", 10),
    ]

    result = select_evaluation_subset(
        records,
        sample_count=2,
        seed=42,
        context_limit=100,
        max_new_tokens=10,
    )

    assert len(result.eligible) == 2

    assert not result.duplicate_exclusions


# ==================================================
# Context validity
# ==================================================

def test_exact_context_boundary_accepted():

    record = make_record(0, count=90)

    result = select_evaluation_subset(
        [record],
        sample_count=1,
        seed=42,
        context_limit=100,
        max_new_tokens=10,
    )

    assert result.selected == (record,)


def test_context_violation_excluded(
    records,
    selection_kwargs,
):

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert len(result.context_exclusions) == 1

    exclusion = result.context_exclusions[0]

    assert exclusion["source_index"] == 4

    assert exclusion["input_tokens"] == 95

    assert exclusion["reason"] == "context_limit_exceeded"


def test_context_filter_does_not_truncate(
    records,
    selection_kwargs,
):

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert records[4].input_tokens == 95

    assert records[4].prompt == "Long prompt D"

    assert records[4] not in result.eligible


def test_source_accounting(
    records,
    selection_kwargs,
):

    result = select_evaluation_subset(
        records,
        **selection_kwargs,
    )

    assert result.summary() == {
        "source_count": 6,
        "eligible_count": 4,
        "duplicate_exclusion_count": 1,
        "context_exclusion_count": 1,
        "selected_count": 3,
        "seed": 42,
        "requested_samples": 3,
    }


# ==================================================
# Invalid selection inputs
# ==================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("sample_count", 0),
        ("sample_count", -1),
        ("sample_count", True),
        ("sample_count", 2.5),
        ("seed", True),
        ("seed", 2.5),
        ("context_limit", 0),
        ("context_limit", True),
        ("max_new_tokens", 0),
        ("max_new_tokens", True),
    ],
)
def test_invalid_parameters(
    records,
    selection_kwargs,
    field,
    value,
):

    selection_kwargs[field] = value

    with pytest.raises(ValueError):

        select_evaluation_subset(
            records,
            **selection_kwargs,
        )


def test_empty_population(selection_kwargs):

    with pytest.raises(
        ValueError,
        match="Source records cannot be empty",
    ):

        select_evaluation_subset(
            [],
            **selection_kwargs,
        )


def test_insufficient_eligible_records(
    records,
    selection_kwargs,
):

    selection_kwargs["sample_count"] = 5

    with pytest.raises(
        ValueError,
        match="Insufficient eligible prompts",
    ):

        select_evaluation_subset(
            records,
            **selection_kwargs,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset", "other"),
        ("dataset_revision", "b" * 40),
        ("split", "train"),
        ("prompt_id", "synthetic:0"),
        ("source_index", 0),
    ],
)
def test_inconsistent_source_inventory(
    records,
    selection_kwargs,
    field,
    value,
):

    records[1] = replace(
        records[1],
        **{field: value},
    )

    with pytest.raises(ValueError):

        select_evaluation_subset(
            records,
            **selection_kwargs,
        )


def test_missing_input_length(
    records,
    selection_kwargs,
):

    records[0] = replace(
        records[0],
        input_tokens=None,
    )

    with pytest.raises(
        ValueError,
        match="Invalid or missing input length",
    ):

        select_evaluation_subset(
            records,
            **selection_kwargs,
        )


# ==================================================
# Length artifact integrity
# ==================================================

def test_length_artifact_loading(
    tmp_path,
    length_artifact,
):

    path = tmp_path / "lengths.json"

    path.write_text(
        json.dumps(length_artifact)
    )

    loaded = load_length_artifact(
        path,
        sha256_file(path),
    )

    assert loaded == length_artifact


def test_length_artifact_checksum_rejection(
    tmp_path,
    length_artifact,
):

    path = tmp_path / "lengths.json"

    path.write_text(
        json.dumps(length_artifact)
    )

    with pytest.raises(
        ValueError,
        match="artifact checksum mismatch",
    ):

        load_length_artifact(
            path,
            "0" * 64,
        )


def test_wrong_artifact_type(
    tmp_path,
    length_artifact,
):

    length_artifact["analysis_type"] = "incorrect"

    path = tmp_path / "lengths.json"

    path.write_text(
        json.dumps(length_artifact)
    )

    with pytest.raises(
        ValueError,
        match="Unexpected length-analysis artifact type",
    ):

        load_length_artifact(
            path,
            sha256_file(path),
        )


# ==================================================
# Length index validation
# ==================================================

def test_length_index_construction(length_artifact):

    index = build_length_index(
        "synthetic",
        "a" * 40,
        length_artifact,
    )

    assert set(index) == {
        "synthetic:0",
        "synthetic:1",
        "synthetic:2",
    }

    assert index["synthetic:1"]["input_tokens"] == 20


def test_length_revision_mismatch(length_artifact):

    with pytest.raises(
        ValueError,
        match="Dataset revision mismatch",
    ):

        build_length_index(
            "synthetic",
            "b" * 40,
            length_artifact,
        )


def test_duplicate_length_id(length_artifact):

    rows = length_artifact["datasets"]["synthetic"]["records"]

    rows.append(dict(rows[0]))

    with pytest.raises(
        ValueError,
        match="Duplicate length record",
    ):

        build_length_index(
            "synthetic",
            "a" * 40,
            length_artifact,
        )


@pytest.mark.parametrize(
    "count",
    [0, -1, True, None, 2.5, "10"],
)
def test_invalid_measured_token_count(
    length_artifact,
    count,
):

    length_artifact["datasets"]["synthetic"]["records"][0][
        "input_tokens"
    ] = count

    with pytest.raises(
        ValueError,
        match="Invalid token count",
    ):

        build_length_index(
            "synthetic",
            "a" * 40,
            length_artifact,
        )


def test_length_inventory_count_mismatch(
    length_artifact,
):

    length_artifact["datasets"]["synthetic"]["summary"][
        "num_records"
    ] = 4

    with pytest.raises(
        ValueError,
        match="Length inventory count mismatch",
    ):

        build_length_index(
            "synthetic",
            "a" * 40,
            length_artifact,
        )


# ==================================================
# Verified length attachment
# ==================================================

@pytest.fixture
def attachment_fixture(length_artifact):

    records = [
        make_record(0, count=None),
        make_record(1, count=None),
        make_record(2, count=None),
    ]

    index = build_length_index(
        "synthetic",
        "a" * 40,
        length_artifact,
    )

    return records, index


def test_verified_length_attachment(
    attachment_fixture,
):

    records, index = attachment_fixture

    updated = attach_verified_lengths(
        records,
        index,
    )

    assert [
        record.input_tokens
        for record in updated
    ] == [10, 20, 30]

    for original, result in zip(records, updated):

        assert replace(
            result,
            input_tokens=None,
        ) == original


def test_missing_length_record(
    attachment_fixture,
):

    records, index = attachment_fixture

    del index["synthetic:1"]

    with pytest.raises(
        ValueError,
        match="Missing token length",
    ):

        attach_verified_lengths(
            records,
            index,
        )


def test_extra_length_record(
    attachment_fixture,
):

    records, index = attachment_fixture

    index["synthetic:extra"] = dict(
        index["synthetic:0"]
    )

    with pytest.raises(
        ValueError,
        match="inventories differ",
    ):

        attach_verified_lengths(
            records,
            index,
        )


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("source_id", "incorrect", "Source ID mismatch"),
        ("source_index", 99, "Source index mismatch"),
        ("prompt_sha256", "0" * 64, "Prompt checksum mismatch"),
        ("input_tokens", True, "Invalid token count"),
    ],
)
def test_length_attachment_mismatch(
    attachment_fixture,
    field,
    value,
    message,
):

    records, index = attachment_fixture

    index["synthetic:0"][field] = value

    with pytest.raises(
        ValueError,
        match=message,
    ):

        attach_verified_lengths(
            records,
            index,
        )


def test_existing_token_count_mismatch(
    attachment_fixture,
):

    records, index = attachment_fixture

    records[0] = replace(
        records[0],
        input_tokens=999,
    )

    with pytest.raises(
        ValueError,
        match="Existing token count mismatch",
    ):

        attach_verified_lengths(
            records,
            index,
        )


def test_duplicate_source_prompt_id(
    attachment_fixture,
):

    records, index = attachment_fixture

    records.append(records[0])

    with pytest.raises(
        ValueError,
        match="Duplicate source prompt ID",
    ):

        attach_verified_lengths(
            records,
            index,
        )
