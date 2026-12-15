"""Frozen workload and provenance utilities for E05a.

This module connects the primary inference protocol,
frozen benchmark, verified input identities, and
immutable reference checkpoint storage.
"""

import json
import math

from collections import Counter
from pathlib import Path

import torch
import transformers

from src.config import (
    PROJECT_ROOT,
    load_model_config,
)

from src.evaluation_loader import (
    load_frozen_evaluation_benchmark,
)

from src.inference_protocol import (
    load_inference_protocol,
)

from src.reference_store import (
    SCHEMA_VERSION,
    DATASET_NAMES,
    file_sha256,
    json_sha256,
    require_equal,
    seal_record,
)


VALIDATION_PATH = PROJECT_ROOT / (
    "results/evaluation/"
    "frozen_benchmark_validation.json"
)

EXPECTED_VALIDATION_SHA256 = (
    "aef67689c94b6fad9c634525f6ad18a10"
    "f91c96e8a34dec94f58ea78eeb0149d"
)

E25_PATH = PROJECT_ROOT / (
    "results/diagnostics/"
    "primary_inference_validation_20261215_012153_430747.json"
)

EXPECTED_E25_SHA256 = (
    "1984a55d4f3e2ada495ebc8d840a5a1"
    "9925200730151f1666b348f13037371e6"
)

EOS_TOKEN_ID = 128001

VOCAB_SIZE = 128256

SOURCE_FILES = (
    "src/config.py",
    "src/model_loader.py",
    "src/inference_protocol.py",
    "src/primary_inference.py",
    "src/autoregressive.py",
    "src/speculative.py",
    "src/generation.py",
    "src/metrics.py",
    "src/evaluation_data.py",
    "src/evaluation_loader.py",
    "src/reference_store.py",
    "src/reference_workload.py",
    "configs/models.yaml",
    "configs/evaluation.yaml",
    "configs/inference_protocol.yaml",
)


def load_reference_workload(protocol=None):
    """Load the exact frozen benchmark and verified input hashes."""

    if protocol is None:

        protocol = load_inference_protocol()

    require_equal(
        file_sha256(VALIDATION_PATH),
        EXPECTED_VALIDATION_SHA256,
        "frozen input validation checksum",
    )

    validation = json.loads(
        VALIDATION_PATH.read_text()
    )

    require_equal(
        validation["benchmark_manifest_sha256"],
        protocol.benchmark_manifest_sha256,
        "validated benchmark checksum",
    )

    require_equal(
        validation["verified_records"],
        protocol.total_prompts,
        "validated record count",
    )

    require_equal(
        validation["token_length_mismatches"],
        0,
        "historical input-token mismatches",
    )

    rows = validation["results"]

    verified = {
        row["prompt_id"]: row
        for row in rows
    }

    if len(verified) != len(rows):

        raise ValueError(
            "Duplicate historical validation identities"
        )

    records = load_frozen_evaluation_benchmark()

    if len(records) != protocol.total_prompts:

        raise ValueError(
            "Unexpected frozen benchmark size"
        )

    workload = []

    seen = set()

    counts = Counter()

    for record in records:

        if record.prompt_id in seen:

            raise ValueError(
                f"Duplicate prompt: {record.prompt_id}"
            )

        seen.add(record.prompt_id)

        historical = verified[record.prompt_id]

        require_equal(
            historical["dataset"],
            record.dataset,
            "dataset",
        )

        require_equal(
            historical["prompt_sha256"],
            record.prompt_sha256,
            "prompt checksum",
        )

        require_equal(
            historical["verified_input_tokens"],
            record.input_tokens,
            "input-token count",
        )

        require_equal(
            historical["match"],
            True,
            "historical token validation",
        )

        identity = {
            "dataset": record.dataset,

            "prompt_id": record.prompt_id,

            "source_index": record.source_index,

            "prompt_sha256":
                record.prompt_sha256,

            "input_tokens":
                record.input_tokens,

            "input_token_ids_sha256":
                historical["input_token_ids_sha256"],
        }

        workload.append({
            "record": record,
            "identity": identity,
        })

        counts[record.dataset] += 1

    if seen != set(verified):

        raise ValueError(
            "Frozen and validated prompt inventories differ"
        )

    if dict(counts) != {
        name: 100
        for name in DATASET_NAMES
    }:

        raise ValueError(
            f"Unexpected dataset counts: {counts}"
        )

    workload.sort(
        key=lambda item: (
            DATASET_NAMES.index(
                item["identity"]["dataset"]
            ),

            item["identity"]["source_index"],
        )
    )

    return workload


def load_e25_references():
    """Load the validated target-only diagnostic references."""

    require_equal(
        file_sha256(E25_PATH),
        EXPECTED_E25_SHA256,
        "E25 artifact checksum",
    )

    artifact = json.loads(
        E25_PATH.read_text()
    )

    require_equal(
        artifact["experiment_id"],
        "E25",
        "E25 experiment identity",
    )

    require_equal(
        artifact["status"],
        "completed",
        "E25 execution status",
    )

    require_equal(
        artifact["summary"]["validation_passed"],
        True,
        "E25 validation status",
    )

    references = {}

    for row in artifact["trials"]:

        prompt_id = row["prompt_id"]

        if prompt_id in references:

            raise ValueError(
                "Duplicate E25 reference identity"
            )

        result = row["target_only_ar"]["result"]

        references[prompt_id] = {
            "prompt_id": prompt_id,

            "prompt_sha256": row["prompt_sha256"],

            "generated_token_ids":
                result["generated_token_ids"],

            "generated_text":
                result["generated_text"],
        }

    if len(references) != 9:

        raise ValueError(
            "Expected nine E25 diagnostic references"
        )

    return references


def build_experiment_signature(
    protocol,
    workload,
    additional_source_files=(),
):
    """Build the stable signature required for compatible resume."""

    model_config = load_model_config()

    identities = [
        item["identity"]
        for item in workload
    ]

    sources = {}

    for name in (
        *SOURCE_FILES,
        *additional_source_files,
    ):

        sources[name] = file_sha256(
            PROJECT_ROOT / name
        )

    target = model_config["target"]

    tokenizer_role = model_config["tokenizer"]["source"]

    tokenizer_model = model_config[tokenizer_role]

    return {
        "experiment_id": "E05a",

        "reference_schema_version": SCHEMA_VERSION,

        "method": "autoregressive",

        "target_model_id": target["model_id"],

        "target_revision": target["revision"],

        "target_dtype": protocol.target_dtype,

        "draft_resident": False,

        "attention_implementation":
            protocol.attention_implementation,

        "device": protocol.device,

        "gpu_family": "NVIDIA_A100_40GB",

        "batch_size": protocol.batch_size,

        "tokenizer_model_id":
            tokenizer_model["model_id"],

        "tokenizer_revision":
            tokenizer_model["revision"],

        "tokenizer_configuration":
            model_config["tokenizer"],

        "eos_token_id": EOS_TOKEN_ID,

        "vocabulary_size": VOCAB_SIZE,

        "protocol_version": protocol.version,

        "protocol_sha256":
            protocol.source_sha256,

        "benchmark_manifest_sha256":
            protocol.benchmark_manifest_sha256,

        "input_validation_sha256":
            EXPECTED_VALIDATION_SHA256,

        "e25_artifact_sha256":
            EXPECTED_E25_SHA256,

        "workload_sha256":
            json_sha256(identities),

        "total_prompts": len(identities),

        "generation_config":
            protocol.generation.to_dict(),

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                transformers.__version__,

            "cuda_runtime":
                torch.version.cuda,
        },

        "source_sha256": sources,

        "primary_performance_measurement": False,
    }


def verify_reference_inputs(
    generator,
    item,
    protocol,
):
    """Verify the actual tokenized input before generation."""

    record = item["record"]

    identity = item["identity"]

    inputs = generator.prepare_inputs(
        record.prompt
    )

    ids = inputs["input_ids"]

    mask = inputs["attention_mask"]

    if ids.shape != mask.shape:

        raise ValueError(
            "Input and attention mask shapes differ"
        )

    if ids.ndim != 2 or ids.shape[0] != 1:

        raise ValueError(
            "Reference generation requires batch size one"
        )

    token_ids = (
        ids[0]
        .detach()
        .cpu()
        .tolist()
    )

    require_equal(
        len(token_ids),
        identity["input_tokens"],
        "actual input-token count",
    )

    require_equal(
        int(mask.sum().item()),
        len(token_ids),
        "attention mask token count",
    )

    require_equal(
        json_sha256(token_ids),
        identity["input_token_ids_sha256"],
        "actual input-token checksum",
    )

    generator.validate_context_length(
        len(token_ids),
        protocol.generation.max_new_tokens,
    )

    return {
        "input_tokens": len(token_ids),

        "input_token_ids_sha256":
            json_sha256(token_ids),

        "input_token_hash_match": True,

        "context_valid": True,
    }


def create_reference_record(
    item,
    result,
    store,
    execution,
    diagnostic_references,
):
    """Convert one real generation result into a sealed record."""

    identity = item["identity"]

    source_record = item["record"]

    signature = store.experiment_signature

    require_equal(
        result.method,
        "autoregressive",
        "result method",
    )

    require_equal(
        result.gamma,
        None,
        "autoregressive gamma",
    )

    require_equal(
        result.prompt_id,
        identity["prompt_id"],
        "result prompt identity",
    )

    require_equal(
        result.prompt,
        source_record.prompt,
        "result prompt",
    )

    require_equal(
        result.input_tokens,
        identity["input_tokens"],
        "result input length",
    )

    ids = result.generated_token_ids

    require_equal(
        result.generated_tokens,
        len(ids),
        "result output length",
    )

    if not ids:

        raise ValueError(
            "Reference generated no tokens"
        )

    if (
        not math.isfinite(result.wall_time_seconds)
        or result.wall_time_seconds <= 0
    ):

        raise ValueError(
            "Invalid generation wall time"
        )

    for field in (
        "cuda_event_seconds",
        "peak_allocated_gib",
        "peak_reserved_gib",
    ):

        value = getattr(result, field)

        if (
            value is None
            or not math.isfinite(value)
            or value < 0
        ):

            raise ValueError(
                f"Invalid GPU diagnostic metric: {field}"
            )

    maximum = signature[
        "generation_config"
    ]["max_new_tokens"]

    eos = signature["eos_token_id"]

    diagnostic = diagnostic_references.get(
        identity["prompt_id"]
    )

    historical_comparison = {
        "diagnostic_prompt":
            diagnostic is not None,

        "exact_historical_token_match":
            None,

        "exact_historical_text_match":
            None,
    }

    if diagnostic is not None:

        require_equal(
            diagnostic["prompt_sha256"],
            identity["prompt_sha256"],
            "E25 prompt checksum",
        )

        historical_comparison.update({
            "exact_historical_token_match":
                ids == diagnostic["generated_token_ids"],

            "exact_historical_text_match":
                result.generated_text
                == diagnostic["generated_text"],
        })

    record = seal_record({
        **identity,

        "schema_version": SCHEMA_VERSION,

        "experiment_signature_sha256":
            store.signature_sha256,

        "method": "autoregressive",

        "generated_token_ids": ids,

        "generated_token_ids_sha256":
            json_sha256(ids),

        "generated_tokens": len(ids),

        "generated_text":
            result.generated_text,

        "ended_with_eos":
            ids[-1] == eos,

        "reached_token_cap":
            len(ids) == maximum,

        "historical_comparison":
            historical_comparison,

        "diagnostic_metrics": {
            "wall_time_seconds":
                result.wall_time_seconds,

            "cuda_event_seconds":
                result.cuda_event_seconds,

            "latency_ms_per_token":
                result.latency_ms_per_token,

            "peak_allocated_gib":
                result.peak_allocated_gib,

            "peak_reserved_gib":
                result.peak_reserved_gib,
        },

        "execution": execution,
    })

    return store.validate_record(
        record,
        identity,
    )


def summarize_reference_progress(
    records,
    total_prompts=300,
):
    """Summarize actual completed reference records."""

    counts = Counter()

    output_tokens = Counter()

    ended_with_eos = Counter()

    reached_cap = Counter()

    diagnostic_count = 0

    historical_token_matches = 0

    historical_text_matches = 0

    for record in records:

        dataset = record["dataset"]

        counts[dataset] += 1

        output_tokens[dataset] += (
            record["generated_tokens"]
        )

        ended_with_eos[dataset] += (
            record["ended_with_eos"]
        )

        reached_cap[dataset] += (
            record["reached_token_cap"]
        )

        historical = record[
            "historical_comparison"
        ]

        if historical["diagnostic_prompt"]:

            diagnostic_count += 1

            historical_token_matches += (
                historical["exact_historical_token_match"]
                is True
            )

            historical_text_matches += (
                historical["exact_historical_text_match"]
                is True
            )

    return {
        "completed_prompts": len(records),

        "remaining_prompts":
            total_prompts - len(records),

        "complete":
            len(records) == total_prompts,

        "dataset_counts": {
            name: counts[name]
            for name in DATASET_NAMES
        },

        "dataset_output_tokens": {
            name: output_tokens[name]
            for name in DATASET_NAMES
        },

        "total_output_tokens":
            sum(output_tokens.values()),

        "ended_with_eos": {
            name: ended_with_eos[name]
            for name in DATASET_NAMES
        },

        "reached_token_cap": {
            name: reached_cap[name]
            for name in DATASET_NAMES
        },

        "completed_diagnostic_prompts":
            diagnostic_count,

        "historical_token_matches":
            historical_token_matches,

        "historical_text_matches":
            historical_text_matches,
    }
