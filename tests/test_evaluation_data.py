"""Unit tests for standardized evaluation records.

These tests use synthetic records and do not require
downloaded datasets, language models, or a GPU.
"""

import hashlib
import json

from dataclasses import replace

import pytest

from src.evaluation_data import (
    EvaluationRecord,
    format_humaneval,
    format_gsm8k,
    format_cnn_dailymail,
    require_text,
    sha256_text,
    standardize_record,
)


# ==================================================
# Synthetic fixtures
# ==================================================

@pytest.fixture
def dataset_configs():

    return {
        "humaneval": {
            "revision": "a" * 40,
            "split": "test",
            "domain": "code_generation",
            "prompt_template": "original_prompt",
        },

        "gsm8k": {
            "revision": "b" * 40,
            "split": "test",
            "domain": "mathematical_reasoning",
            "prompt_template": "question_answer",
        },

        "cnn_dailymail": {
            "revision": "c" * 40,
            "split": "test",
            "domain": "summarization",
            "prompt_template": "article_summary",
        },
    }


@pytest.fixture
def humaneval_record():

    return {
        "task_id": "HumanEval/0",
        "prompt": (
            'def f(x):\n'
            '    """Return x."""\n'
            '    '
        ),
        "canonical_solution": "return x",
        "test": "assert f(1) == 1",
        "entry_point": "f",
    }


@pytest.fixture
def gsm8k_record():

    return {
        "question": "What is 2 + 3?",
        "answer": "2 + 3 = 5.\n#### 5",
    }


@pytest.fixture
def cnn_record():

    return {
        "id": "article_001",
        "article": (
            "First paragraph.\n"
            "Second paragraph."
        ),
        "highlights": "Reference summary.",
    }


# ==================================================
# Prompt formatting
# ==================================================

def test_humaneval_exact_prompt(
    humaneval_record,
):

    assert format_humaneval(
        humaneval_record
    ) == humaneval_record["prompt"]


def test_humaneval_trailing_indentation(
    humaneval_record,
):

    prompt = format_humaneval(
        humaneval_record
    )

    assert prompt.endswith("\n    ")


def test_gsm8k_exact_template(
    gsm8k_record,
):

    assert format_gsm8k(
        gsm8k_record
    ) == (
        "Question: What is 2 + 3?\n\n"
        "Answer:"
    )


def test_cnn_exact_template(
    cnn_record,
):

    assert format_cnn_dailymail(
        cnn_record
    ) == (
        "Article:\n"
        "First paragraph.\n"
        "Second paragraph.\n\n"
        "Summary:"
    )


def test_unicode_preservation():

    question = "Janet’s apples cost €2."

    assert format_gsm8k({
        "question": question,
    }) == (
        f"Question: {question}\n\n"
        "Answer:"
    )


def test_source_whitespace_preservation():

    article = "  First paragraph.\n\nLast line.  "

    assert format_cnn_dailymail({
        "article": article,
    }) == (
        f"Article:\n{article}\n\n"
        "Summary:"
    )


# ==================================================
# Required fields and invalid inputs
# ==================================================

@pytest.mark.parametrize(
    "value",
    ["", " ", "\n\t"],
)
def test_empty_text_rejected(value):

    with pytest.raises(ValueError):

        require_text(
            {"field": value},
            "field",
        )


@pytest.mark.parametrize(
    "value",
    [None, 123, [], {}],
)
def test_nonstring_text_rejected(value):

    with pytest.raises(TypeError):

        require_text(
            {"field": value},
            "field",
        )


def test_missing_text_field_rejected():

    with pytest.raises(KeyError):

        require_text({}, "field")


def test_negative_source_index_rejected(
    dataset_configs,
    gsm8k_record,
):

    with pytest.raises(ValueError):

        standardize_record(
            "gsm8k",
            dataset_configs["gsm8k"],
            gsm8k_record,
            -1,
        )


def test_unsupported_dataset_rejected():

    with pytest.raises(ValueError):

        standardize_record(
            "unsupported",
            {},
            {},
            0,
        )


# ==================================================
# Reference separation
# ==================================================

def test_humaneval_reference_fields(
    dataset_configs,
    humaneval_record,
):

    result = standardize_record(
        "humaneval",
        dataset_configs["humaneval"],
        humaneval_record,
        0,
    )

    assert result.reference == {
        "canonical_solution":
            humaneval_record["canonical_solution"],

        "test":
            humaneval_record["test"],

        "entry_point":
            humaneval_record["entry_point"],
    }

    assert result.prompt == humaneval_record["prompt"]


def test_gsm8k_reference_separation(
    dataset_configs,
    gsm8k_record,
):

    result = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        0,
    )

    assert result.reference == {
        "answer": gsm8k_record["answer"],
    }

    assert gsm8k_record["answer"] not in result.prompt


def test_cnn_reference_separation(
    dataset_configs,
    cnn_record,
):

    result = standardize_record(
        "cnn_dailymail",
        dataset_configs["cnn_dailymail"],
        cnn_record,
        0,
    )

    assert result.reference == {
        "highlights": cnn_record["highlights"],
    }

    assert cnn_record["highlights"] not in result.prompt


# ==================================================
# Record identity and provenance
# ==================================================

def test_humaneval_identity(
    dataset_configs,
    humaneval_record,
):

    result = standardize_record(
        "humaneval",
        dataset_configs["humaneval"],
        humaneval_record,
        7,
    )

    assert result.prompt_id == (
        "humaneval:HumanEval/0"
    )

    assert result.source_id == "HumanEval/0"

    assert result.source_index == 7


def test_gsm8k_identity(
    dataset_configs,
    gsm8k_record,
):

    result = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        12,
    )

    assert result.prompt_id == "gsm8k:12"

    assert result.source_id == "12"

    assert result.source_index == 12


def test_cnn_identity(
    dataset_configs,
    cnn_record,
):

    result = standardize_record(
        "cnn_dailymail",
        dataset_configs["cnn_dailymail"],
        cnn_record,
        25,
    )

    assert result.prompt_id == (
        "cnn_dailymail:article_001"
    )

    assert result.source_id == "article_001"

    assert result.source_index == 25


def test_provenance_preservation(
    dataset_configs,
    gsm8k_record,
):

    config = dataset_configs["gsm8k"]

    result = standardize_record(
        "gsm8k",
        config,
        gsm8k_record,
        0,
    )

    assert result.dataset == "gsm8k"

    assert result.dataset_revision == config["revision"]

    assert result.split == config["split"]

    assert result.domain == config["domain"]

    assert result.prompt_template == (
        config["prompt_template"]
    )


# ==================================================
# Record integrity
# ==================================================

def test_sha256_utf8():

    text = "Example: 中文, €, café.\n"

    expected = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    assert sha256_text(text) == expected


def test_prompt_hash_preserved(
    dataset_configs,
    gsm8k_record,
):

    result = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        0,
    )

    assert result.prompt_sha256 == (
        sha256_text(result.prompt)
    )


def test_invalid_prompt_hash_rejected(
    dataset_configs,
    gsm8k_record,
):

    result = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        0,
    )

    with pytest.raises(ValueError):

        replace(
            result,
            prompt_sha256="0" * 64,
        )


def test_input_tokens_initially_none(
    dataset_configs,
    gsm8k_record,
):

    result = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        0,
    )

    assert result.input_tokens is None


@pytest.mark.parametrize(
    "count",
    [0, -1],
)
def test_invalid_token_count_rejected(
    dataset_configs,
    gsm8k_record,
    count,
):

    result = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        0,
    )

    with pytest.raises(ValueError):

        replace(
            result,
            input_tokens=count,
        )


def test_positive_token_count_accepted(
    dataset_configs,
    gsm8k_record,
):

    result = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        0,
    )

    updated = replace(
        result,
        input_tokens=20,
    )

    assert updated.input_tokens == 20

    assert updated.prompt == result.prompt

    assert updated.prompt_sha256 == (
        result.prompt_sha256
    )


def test_json_round_trip(
    dataset_configs,
    humaneval_record,
):

    result = standardize_record(
        "humaneval",
        dataset_configs["humaneval"],
        humaneval_record,
        0,
    )

    encoded = json.dumps(
        result.to_dict(),
        ensure_ascii=False,
    )

    restored = EvaluationRecord(
        **json.loads(encoded)
    )

    assert restored == result


def test_deterministic_standardization(
    dataset_configs,
    gsm8k_record,
):

    first = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        4,
    )

    second = standardize_record(
        "gsm8k",
        dataset_configs["gsm8k"],
        gsm8k_record,
        4,
    )

    assert first == second


def test_duplicate_prompts_keep_distinct_ids(
    dataset_configs,
    cnn_record,
):

    second_source = dict(cnn_record)

    second_source["id"] = "article_002"

    first = standardize_record(
        "cnn_dailymail",
        dataset_configs["cnn_dailymail"],
        cnn_record,
        0,
    )

    second = standardize_record(
        "cnn_dailymail",
        dataset_configs["cnn_dailymail"],
        second_source,
        1,
    )

    assert first.prompt == second.prompt

    assert first.prompt_sha256 == (
        second.prompt_sha256
    )

    assert first.prompt_id != second.prompt_id



# ==================================================
# Source provenance validation
# ==================================================

import pyarrow as pa
import pyarrow.parquet as pq

import src.evaluation_data as evaluation_data


@pytest.fixture
def synthetic_source(
    tmp_path,
    monkeypatch,
):

    path = tmp_path / "test.parquet"

    table = pa.table({
        "question": ["Question one?", "Question two?"],
        "answer": ["Answer one.", "Answer two."],
    })

    pq.write_table(table, path)

    dataset = {
        "repository": "example/dataset",
        "configuration": "main",
        "revision": "a" * 40,
        "split": "test",
        "test_file": "main/test.parquet",
        "domain": "mathematical_reasoning",
        "prompt_template": "question_answer",
    }

    config = {
        "datasets": {
            "gsm8k": dataset,
        },
    }

    provenance = {
        "dataset": "gsm8k",
        **dataset,
        "file_size_bytes": path.stat().st_size,
        "sha256": evaluation_data.sha256_file(path),
        "num_rows": 2,
        "columns": ["question", "answer"],
    }

    manifest = {
        "datasets": [provenance],
    }

    def fake_download(**kwargs):

        assert kwargs["local_files_only"] is True

        assert kwargs["revision"] == dataset["revision"]

        assert kwargs["repo_type"] == "dataset"

        return str(path)

    monkeypatch.setattr(
        evaluation_data,
        "hf_hub_download",
        fake_download,
    )

    return config, manifest


def test_verified_source_loading(
    synthetic_source,
):

    config, manifest = synthetic_source

    table = evaluation_data.load_source_table(
        "gsm8k",
        config=config,
        manifest=manifest,
    )

    assert table.num_rows == 2

    assert table.column_names == [
        "question",
        "answer",
    ]


@pytest.mark.parametrize(
    "field",
    [
        "repository",
        "configuration",
        "revision",
        "split",
        "test_file",
    ],
)
def test_source_provenance_mismatch(
    synthetic_source,
    field,
):

    config, manifest = synthetic_source

    manifest["datasets"][0][field] = "incorrect"

    with pytest.raises(
        ValueError,
        match="Source provenance mismatch",
    ):

        evaluation_data.load_source_table(
            "gsm8k",
            config=config,
            manifest=manifest,
        )


def test_source_checksum_mismatch(
    synthetic_source,
):

    config, manifest = synthetic_source

    manifest["datasets"][0]["sha256"] = "0" * 64

    with pytest.raises(
        ValueError,
        match="Source checksum mismatch",
    ):

        evaluation_data.load_source_table(
            "gsm8k",
            config=config,
            manifest=manifest,
        )


def test_source_size_mismatch(
    synthetic_source,
):

    config, manifest = synthetic_source

    manifest["datasets"][0]["file_size_bytes"] += 1

    with pytest.raises(
        ValueError,
        match="Source file size mismatch",
    ):

        evaluation_data.load_source_table(
            "gsm8k",
            config=config,
            manifest=manifest,
        )


def test_source_row_count_mismatch(
    synthetic_source,
):

    config, manifest = synthetic_source

    manifest["datasets"][0]["num_rows"] = 3

    with pytest.raises(
        ValueError,
        match="Source row count mismatch",
    ):

        evaluation_data.load_source_table(
            "gsm8k",
            config=config,
            manifest=manifest,
        )


def test_source_schema_mismatch(
    synthetic_source,
):

    config, manifest = synthetic_source

    manifest["datasets"][0]["columns"] = [
        "incorrect",
    ]

    with pytest.raises(
        ValueError,
        match="Source schema mismatch",
    ):

        evaluation_data.load_source_table(
            "gsm8k",
            config=config,
            manifest=manifest,
        )


def test_source_record_iteration(
    synthetic_source,
):

    config, manifest = synthetic_source

    records = list(
        evaluation_data.iter_evaluation_records(
            "gsm8k",
            config=config,
            manifest=manifest,
        )
    )

    assert len(records) == 2

    assert [
        record.source_index
        for record in records
    ] == [0, 1]

    assert [
        record.prompt_id
        for record in records
    ] == ["gsm8k:0", "gsm8k:1"]

    assert records[0].prompt == (
        "Question: Question one?\n\n"
        "Answer:"
    )

    assert records[0].reference == {
        "answer": "Answer one.",
    }

