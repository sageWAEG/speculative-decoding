"""Revision-pinned evaluation dataset preprocessing.

Construct standardized evaluation records while
preserving source text, identifiers, and references.

This module does not load language models, tokenize
prompts, truncate inputs, or select evaluation subsets.
"""

import hashlib
import json

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import pyarrow.parquet as pq
import yaml

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/evaluation.yaml"

SOURCE_MANIFEST_PATH = (
    ROOT / "docs/evaluation_source_manifest.json"
)


# ==================================================
# Utilities
# ==================================================

def sha256_text(text: str) -> str:

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def require_text(
    record: Dict[str, Any],
    field: str,
) -> str:

    value = record[field]

    if not isinstance(value, str):

        raise TypeError(
            f"{field} must be a string"
        )

    if not value.strip():

        raise ValueError(
            f"{field} must not be empty"
        )

    # Validate whitespace without modifying it.
    return value


# ==================================================
# Standardized record
# ==================================================

@dataclass(frozen=True)
class EvaluationRecord:

    prompt_id: str

    dataset: str

    dataset_revision: str

    split: str

    source_id: str

    source_index: int

    domain: str

    prompt_template: str

    prompt: str

    prompt_sha256: str

    reference: Dict[str, Any]

    input_tokens: Optional[int] = None

    def __post_init__(self):

        if not self.prompt.strip():

            raise ValueError(
                "Prompt must not be empty"
            )

        if self.source_index < 0:

            raise ValueError(
                "Source index must be nonnegative"
            )

        if self.prompt_sha256 != sha256_text(
            self.prompt
        ):

            raise ValueError(
                "Prompt checksum mismatch"
            )

        if self.input_tokens is not None:

            if self.input_tokens <= 0:

                raise ValueError(
                    "Input token count must be positive"
                )

    def to_dict(self) -> Dict[str, Any]:

        return asdict(self)


# ==================================================
# Dataset-specific prompt formatting
# ==================================================

def format_humaneval(
    record: Dict[str, Any],
) -> str:

    return require_text(
        record,
        "prompt",
    )


def format_gsm8k(
    record: Dict[str, Any],
) -> str:

    question = require_text(
        record,
        "question",
    )

    return (
        f"Question: {question}\n\n"
        "Answer:"
    )


def format_cnn_dailymail(
    record: Dict[str, Any],
) -> str:

    article = require_text(
        record,
        "article",
    )

    return (
        f"Article:\n{article}\n\n"
        "Summary:"
    )


# ==================================================
# Standardization
# ==================================================

def standardize_record(
    dataset_name: str,
    dataset_config: Dict[str, Any],
    record: Dict[str, Any],
    source_index: int,
) -> EvaluationRecord:

    if source_index < 0:

        raise ValueError(
            "Source index must be nonnegative"
        )

    if dataset_name == "humaneval":

        source_id = require_text(
            record,
            "task_id",
        )

        prompt = format_humaneval(record)

        reference = {
            "canonical_solution":
                require_text(
                    record,
                    "canonical_solution",
                ),

            "test":
                require_text(record, "test"),

            "entry_point":
                require_text(
                    record,
                    "entry_point",
                ),
        }

    elif dataset_name == "gsm8k":

        source_id = str(source_index)

        prompt = format_gsm8k(record)

        reference = {
            "answer":
                require_text(record, "answer"),
        }

    elif dataset_name == "cnn_dailymail":

        source_id = require_text(
            record,
            "id",
        )

        prompt = format_cnn_dailymail(record)

        reference = {
            "highlights":
                require_text(
                    record,
                    "highlights",
                ),
        }

    else:

        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    return EvaluationRecord(

        prompt_id=(
            f"{dataset_name}:{source_id}"
        ),

        dataset=dataset_name,

        dataset_revision=dataset_config[
            "revision"
        ],

        split=dataset_config["split"],

        source_id=source_id,

        source_index=source_index,

        domain=dataset_config["domain"],

        prompt_template=dataset_config[
            "prompt_template"
        ],

        prompt=prompt,

        prompt_sha256=sha256_text(prompt),

        reference=reference,

        input_tokens=None,
    )


# ==================================================
# Source dataset loading
# ==================================================

def load_evaluation_config(
    path: Path = CONFIG_PATH,
) -> Dict[str, Any]:

    return yaml.safe_load(
        path.read_text()
    )


def load_source_manifest(
    path: Path = SOURCE_MANIFEST_PATH,
) -> Dict[str, Any]:

    return json.loads(
        path.read_text()
    )


def load_source_table(
    dataset_name: str,
    config: Optional[Dict[str, Any]] = None,
    manifest: Optional[Dict[str, Any]] = None,
):

    if config is None:

        config = load_evaluation_config()

    if manifest is None:

        manifest = load_source_manifest()

    dataset = config["datasets"][
        dataset_name
    ]

    provenance = next(
        record
        for record in manifest["datasets"]
        if record["dataset"] == dataset_name
    )

    for key in [
        "repository",
        "configuration",
        "revision",
        "split",
        "test_file",
    ]:

        if dataset[key] != provenance[key]:

            raise ValueError(
                f"Source provenance mismatch: "
                f"{dataset_name}/{key}"
            )

    path = Path(
        hf_hub_download(
            repo_id=dataset["repository"],
            repo_type="dataset",
            revision=dataset["revision"],
            filename=dataset["test_file"],
            local_files_only=True,
            cache_dir=str(
                ROOT / "cache/huggingface/hub"
            ),
        )
    )

    if path.stat().st_size != provenance[
        "file_size_bytes"
    ]:

        raise ValueError(
            f"Source file size mismatch: "
            f"{dataset_name}"
        )

    if sha256_file(path) != provenance[
        "sha256"
    ]:

        raise ValueError(
            f"Source checksum mismatch: "
            f"{dataset_name}"
        )

    table = pq.read_table(path)

    if table.num_rows != provenance[
        "num_rows"
    ]:

        raise ValueError(
            f"Source row count mismatch: "
            f"{dataset_name}"
        )

    if table.column_names != provenance[
        "columns"
    ]:

        raise ValueError(
            f"Source schema mismatch: "
            f"{dataset_name}"
        )

    return table


def iter_evaluation_records(
    dataset_name: str,
    config: Optional[Dict[str, Any]] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> Iterator[EvaluationRecord]:

    if config is None:

        config = load_evaluation_config()

    dataset_config = config["datasets"][
        dataset_name
    ]

    table = load_source_table(
        dataset_name,
        config=config,
        manifest=manifest,
    )

    source_index = 0

    for batch in table.to_batches(
        max_chunksize=256
    ):

        for record in batch.to_pylist():

            yield standardize_record(
                dataset_name=dataset_name,
                dataset_config=dataset_config,
                record=record,
                source_index=source_index,
            )

            source_index += 1


