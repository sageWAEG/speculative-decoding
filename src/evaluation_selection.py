"""Deterministic evaluation subset selection.

Preserve source identities, verified token lengths,
exact prompt text, and reference information.

No model inference, GPU execution, prompt truncation,
or performance-based selection is performed.
"""

import json
import random

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from src.evaluation_data import (
    EvaluationRecord,
    sha256_file,
)


# ==================================================
# Selection result
# ==================================================

@dataclass(frozen=True)
class SelectionResult:

    selected: Tuple[EvaluationRecord, ...]

    eligible: Tuple[EvaluationRecord, ...]

    duplicate_exclusions: Tuple[dict, ...]

    context_exclusions: Tuple[dict, ...]

    source_count: int

    seed: int

    requested_samples: int

    def summary(self):

        return {
            "source_count": self.source_count,

            "eligible_count": len(self.eligible),

            "duplicate_exclusion_count": len(
                self.duplicate_exclusions
            ),

            "context_exclusion_count": len(
                self.context_exclusions
            ),

            "selected_count": len(self.selected),

            "seed": self.seed,

            "requested_samples":
                self.requested_samples,
        }


# ==================================================
# Verified token-length artifact
# ==================================================

def load_length_artifact(
    path: Path,
    expected_sha256: str,
) -> dict:

    path = Path(path)

    if sha256_file(path) != expected_sha256:

        raise ValueError(
            "Input-length artifact checksum mismatch"
        )

    artifact = json.loads(
        path.read_text()
    )

    if artifact["analysis_type"] != (
        "evaluation_source_input_length_analysis"
    ):

        raise ValueError(
            "Unexpected length-analysis artifact type"
        )

    return artifact


def build_length_index(
    dataset_name: str,
    dataset_revision: str,
    artifact: dict,
) -> Dict[str, dict]:

    dataset = artifact["datasets"][dataset_name]

    if dataset["dataset_revision"] != dataset_revision:

        raise ValueError(
            f"Dataset revision mismatch: {dataset_name}"
        )

    index = {}

    for record in dataset["records"]:

        prompt_id = record["prompt_id"]

        if prompt_id in index:

            raise ValueError(
                f"Duplicate length record: {prompt_id}"
            )

        count = record["input_tokens"]

        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):

            raise ValueError(
                f"Invalid token count: {prompt_id}"
            )

        index[prompt_id] = record

    if len(index) != dataset["summary"]["num_records"]:

        raise ValueError(
            "Length inventory count mismatch"
        )

    return index


# ==================================================
# Attach previously measured token counts
# ==================================================

def attach_verified_lengths(
    records: Iterable[EvaluationRecord],
    length_index: Dict[str, dict],
) -> List[EvaluationRecord]:

    updated = []

    seen_ids = set()

    for record in records:

        prompt_id = record.prompt_id

        if prompt_id in seen_ids:

            raise ValueError(
                f"Duplicate source prompt ID: {prompt_id}"
            )

        seen_ids.add(prompt_id)

        if prompt_id not in length_index:

            raise ValueError(
                f"Missing token length: {prompt_id}"
            )

        measured = length_index[prompt_id]

        if measured["source_id"] != record.source_id:

            raise ValueError(
                f"Source ID mismatch: {prompt_id}"
            )

        if measured["source_index"] != record.source_index:

            raise ValueError(
                f"Source index mismatch: {prompt_id}"
            )

        if measured["prompt_sha256"] != record.prompt_sha256:

            raise ValueError(
                f"Prompt checksum mismatch: {prompt_id}"
            )

        count = measured["input_tokens"]

        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):

            raise ValueError(
                f"Invalid token count: {prompt_id}"
            )

        if (
            record.input_tokens is not None
            and record.input_tokens != count
        ):

            raise ValueError(
                f"Existing token count mismatch: {prompt_id}"
            )

        updated.append(
            replace(
                record,
                input_tokens=count,
            )
        )

    if seen_ids != set(length_index):

        raise ValueError(
            "Source and measured prompt inventories differ"
        )

    return updated


# ==================================================
# Deterministic selection
# ==================================================

def select_evaluation_subset(
    records: Iterable[EvaluationRecord],
    sample_count: int,
    seed: int,
    context_limit: int,
    max_new_tokens: int,
) -> SelectionResult:

    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count < 1
    ):

        raise ValueError(
            "Sample count must be a positive integer"
        )

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
    ):

        raise ValueError(
            "Seed must be an integer"
        )

    for name, value in [
        ("context_limit", context_limit),
        ("max_new_tokens", max_new_tokens),
    ]:

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):

            raise ValueError(
                f"{name} must be a positive integer"
            )

    ordered = sorted(
        records,
        key=lambda record: record.source_index,
    )

    if not ordered:

        raise ValueError(
            "Source records cannot be empty"
        )

    if len({
        record.dataset for record in ordered
    }) != 1:

        raise ValueError(
            "Selection requires exactly one dataset"
        )

    if len({
        record.dataset_revision for record in ordered
    }) != 1:

        raise ValueError(
            "Mixed dataset revisions"
        )

    if len({
        record.split for record in ordered
    }) != 1:

        raise ValueError(
            "Mixed dataset splits"
        )

    if len({
        record.prompt_id for record in ordered
    }) != len(ordered):

        raise ValueError(
            "Duplicate prompt identifiers"
        )

    if len({
        record.source_index for record in ordered
    }) != len(ordered):

        raise ValueError(
            "Duplicate source indices"
        )

    eligible = []

    duplicate_exclusions = []

    context_exclusions = []

    seen_prompts = {}

    for record in ordered:

        count = record.input_tokens

        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 1
        ):

            raise ValueError(
                f"Invalid or missing input length: "
                f"{record.prompt_id}"
            )

        # Preserve the earliest original source
        # record for every exact prompt.

        if record.prompt in seen_prompts:

            retained = seen_prompts[record.prompt]

            if count != retained.input_tokens:

                raise ValueError(
                    "Identical prompts have different "
                    "measured token lengths"
                )

            duplicate_exclusions.append({
                "prompt_id": record.prompt_id,

                "source_id": record.source_id,

                "source_index": record.source_index,

                "prompt_sha256": record.prompt_sha256,

                "retained_prompt_id":
                    retained.prompt_id,

                "retained_source_index":
                    retained.source_index,

                "reason": "exact_duplicate_prompt",
            })

            continue

        seen_prompts[record.prompt] = record

        # Enforce capacity without truncation.

        if count + max_new_tokens > context_limit:

            context_exclusions.append({
                "prompt_id": record.prompt_id,

                "source_index": record.source_index,

                "input_tokens": count,

                "max_new_tokens": max_new_tokens,

                "context_limit": context_limit,

                "reason": "context_limit_exceeded",
            })

            continue

        eligible.append(record)

    if len(eligible) < sample_count:

        raise ValueError(
            f"Insufficient eligible prompts: "
            f"{len(eligible)} available, "
            f"{sample_count} requested"
        )

    rng = random.Random(seed)

    sampled = rng.sample(
        eligible,
        sample_count,
    )

    selected = sorted(
        sampled,
        key=lambda record: record.source_index,
    )

    if len({
        record.prompt for record in selected
    }) != sample_count:

        raise RuntimeError(
            "Selected prompts are not unique"
        )

    if (
        len(eligible)
        + len(duplicate_exclusions)
        + len(context_exclusions)
        != len(ordered)
    ):

        raise RuntimeError(
            "Source record accounting mismatch"
        )

    return SelectionResult(
        selected=tuple(selected),

        eligible=tuple(eligible),

        duplicate_exclusions=tuple(
            duplicate_exclusions
        ),

        context_exclusions=tuple(
            context_exclusions
        ),

        source_count=len(ordered),

        seed=seed,

        requested_samples=sample_count,
    )
