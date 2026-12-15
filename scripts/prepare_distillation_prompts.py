"""Prepare deterministic SlimOrca prompts for response distillation."""

import hashlib
import json
import random
import re
import unicodedata

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset

from src.config import PROJECT_ROOT
from src.model_loader import load_tokenizer

from src.evaluation_loader import (
    load_frozen_evaluation_benchmark,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
)


ROOT = PROJECT_ROOT
OUTPUT = ROOT / "data/train"

SOURCE_METADATA = OUTPUT / "slimorca_source.json"

DATASET_ID = "Open-Orca/SlimOrca"
REVISION = "ce9ed009ef3292bac33d3520afaf5ec804066120"

SEED = 42

MIN_PROMPT_TOKENS = 8
MAX_PROMPT_TOKENS = 512

TRAIN_COUNT = 10000
VALIDATION_COUNT = 500
RESERVE_COUNT = 9500
PILOT_COUNT = 100

TOTAL_COUNT = (
    TRAIN_COUNT
    + VALIDATION_COUNT
    + RESERVE_COUNT
)

SHINGLE_SIZE = 12


def normalize(text):
    """Normalize text for lexical overlap screening."""

    text = unicodedata.normalize("NFKC", text)

    text = text.casefold()

    return " ".join(
        re.findall(r"\w+", text)
    )


def text_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def shingles(text):

    words = text.split()

    return {
        tuple(words[i:i + SHINGLE_SIZE])
        for i in range(
            max(0, len(words) - SHINGLE_SIZE + 1)
        )
    }


def evaluation_content(record):
    """Extract formatted and underlying benchmark content."""

    texts = [record.prompt]

    prompt = record.prompt

    if record.dataset == "gsm8k":

        if prompt.startswith("Question: "):

            question = prompt[len("Question: "):]

            question = question.removesuffix(
                "\n\nAnswer:"
            )

            texts.append(question)

    elif record.dataset == "cnn_dailymail":

        if prompt.startswith("Article:\n"):

            article = prompt[len("Article:\n"):]

            article = article.removesuffix(
                "\n\nSummary:"
            )

            texts.append(article)

    return {
        normalize(text)
        for text in texts
        if normalize(text)
    }


def build_overlap_index():

    records = load_frozen_evaluation_benchmark()

    assert len(records) == 300

    exact = set()
    fragments = set()

    for record in records:

        for text in evaluation_content(record):

            exact.add(text)

            fragments.update(
                shingles(text)
            )

    return exact, fragments


def extract_prompt(row):

    messages = row.get("conversations")

    if not isinstance(messages, list):

        return None

    roles = []
    values = []

    for message in messages:

        if not isinstance(message, dict):

            return None

        role = message.get("from")
        value = message.get("value")

        if role not in ("system", "human", "gpt"):

            return None

        if not isinstance(value, str):

            return None

        roles.append(role)
        values.append(value.strip())

    if roles == ["system", "human", "gpt"]:

        system = values[0]
        human = values[1]

    elif roles == ["human", "gpt"]:

        system = ""
        human = values[0]

    else:

        return None

    if not human:

        return None

    if system:

        prompt = (
            f"System: {system}\n\n"
            f"Question: {human}\n\n"
            "Answer:"
        )

    else:

        prompt = (
            f"Question: {human}\n\n"
            "Answer:"
        )

    return {
        "system": system,
        "human": human,
        "prompt": prompt,
    }


def write_jsonl(path, records):

    # Exclusive creation protects frozen subsets
    # against accidental overwriting.

    with path.open("x", encoding="utf-8") as file:

        for row in records:

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )


def describe(path, rows):

    lengths = [
        row["input_tokens"]
        for row in rows
    ]

    return {
        "path": str(
            path.relative_to(ROOT)
        ),

        "records": len(rows),

        "bytes": path.stat().st_size,

        "sha256": file_sha256(path),

        "minimum_input_tokens": min(lengths),

        "maximum_input_tokens": max(lengths),

        "mean_input_tokens":
            sum(lengths) / len(lengths),

        "total_input_tokens": sum(lengths),
    }


def main():

    source = json.loads(
        SOURCE_METADATA.read_text()
    )

    assert source["dataset_id"] == DATASET_ID

    assert source["revision"] == REVISION

    assert source["records"] == 517982

    output_paths = {
        "train": OUTPUT / "distillation_train.jsonl",

        "validation":
            OUTPUT / "distillation_validation.jsonl",

        "reserve":
            OUTPUT / "distillation_reserve.jsonl",

        "pilot":
            OUTPUT / "teacher_pilot.jsonl",
    }

    metadata_path = (
        OUTPUT / "distillation_prompt_manifest.json"
    )

    for path in [
        *output_paths.values(),
        metadata_path,
    ]:

        if path.exists():

            raise FileExistsError(
                f"Frozen output already exists: {path}"
            )

    dataset = load_dataset(
        DATASET_ID,
        revision=REVISION,
        split="train",
    )

    assert len(dataset) == source["records"]

    tokenizer = load_tokenizer()

    exact_eval, eval_fragments = (
        build_overlap_index()
    )

    indices = list(range(len(dataset)))

    random.Random(SEED).shuffle(indices)

    selected = []

    seen_prompts = set()
    seen_human = set()

    counts = Counter()

    print("===== PROMPT PREPARATION =====")

    for source_index in indices:

        counts["scanned"] += 1

        extracted = extract_prompt(
            dataset[source_index]
        )

        if extracted is None:

            counts["malformed_or_multiturn"] += 1

            continue

        prompt = extracted["prompt"]

        normalized_prompt = normalize(prompt)

        normalized_human = normalize(
            extracted["human"]
        )

        if not normalized_human:

            counts["empty_normalized_instruction"] += 1

            continue

        if (
            normalized_prompt in seen_prompts
            or normalized_human in seen_human
        ):

            counts["duplicate"] += 1

            continue

        # Reject exact normalized overlap, substantial
        # containment, or a shared 12-word fragment.
        #
        # This is lexical screening, not semantic
        # contamination detection.

        overlap = (
            normalized_prompt in exact_eval

            or normalized_human in exact_eval

            or bool(
                shingles(normalized_human)
                & eval_fragments
            )

            or bool(
                shingles(normalized_prompt)
                & eval_fragments
            )
        )

        if not overlap:

            overlap = any(
                len(text.split()) >= 8
                and (
                    f" {text} "
                    in f" {normalized_human} "
                )
                for text in exact_eval
            )

        if overlap:

            counts["evaluation_overlap"] += 1

            continue

        ids = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]

        length = len(ids)

        if length < MIN_PROMPT_TOKENS:

            counts["too_short"] += 1

            continue

        if length > MAX_PROMPT_TOKENS:

            counts["too_long"] += 1

            continue

        seen_prompts.add(normalized_prompt)

        seen_human.add(normalized_human)

        selected.append({
            "prompt_id": (
                f"slimorca:{source_index}"
            ),

            "dataset": DATASET_ID,

            "dataset_revision": REVISION,

            "source_index": source_index,

            "prompt": prompt,

            "prompt_sha256":
                text_hash(prompt),

            "human_sha256":
                text_hash(normalized_human),

            "input_tokens": length,

            "input_token_ids": ids,

            "input_token_ids_sha256":
                json_sha256(ids),
        })

        counts["selected"] += 1

        if len(selected) % 1000 == 0:

            print(
                f"Selected {len(selected)}/{TOTAL_COUNT}"
                f" | scanned={counts['scanned']}",
                flush=True,
            )

        if len(selected) == TOTAL_COUNT:

            break

    assert len(selected) == TOTAL_COUNT

    train = selected[:TRAIN_COUNT]

    validation = selected[
        TRAIN_COUNT:
        TRAIN_COUNT + VALIDATION_COUNT
    ]

    reserve = selected[
        TRAIN_COUNT + VALIDATION_COUNT:
    ]

    pilot = train[:PILOT_COUNT]

    subsets = {
        "train": train,
        "validation": validation,
        "reserve": reserve,
        "pilot": pilot,
    }

    # Train, validation and reserve are disjoint.
    # Pilot is intentionally a subset of train.

    assert len({
        row["prompt_id"]
        for row in selected
    }) == TOTAL_COUNT

    assert len({
        row["human_sha256"]
        for row in selected
    }) == TOTAL_COUNT

    manifest = {
        "experiment_id": "E13_prompt_preparation",

        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "dataset_id": DATASET_ID,

        "dataset_revision": REVISION,

        "dataset_fingerprint":
            dataset._fingerprint,

        "source_records": len(dataset),

        "source_metadata_sha256":
            file_sha256(SOURCE_METADATA),

        "runner_sha256":
            file_sha256(Path(__file__)),

        "evaluation_manifest_sha256":
            file_sha256(
                ROOT / "docs/evaluation_dataset_manifest.json"
            ),

        "seed": SEED,

        "minimum_prompt_tokens": MIN_PROMPT_TOKENS,

        "maximum_prompt_tokens": MAX_PROMPT_TOKENS,

        "unique_selected_prompts": TOTAL_COUNT,

        "selection_method":
            "seeded_random_traversal_first_eligible",

        "filter_counts": dict(counts),

        "evaluation_prompts_screened": 300,

        "overlap_shingle_words": SHINGLE_SIZE,

        "existing_gpt_responses_used": False,

        "pilot_is_training_subset": True,

        "model_weights_loaded": False,

        "gpu_execution": False,

        "files": {},

        "limitations": [
            "Single-turn conversations only.",
            "Lexical overlap screening is not semantic deduplication.",
            "Original model pretraining contamination is unknown.",
            "Filter counts describe scanned records only.",
        ],
    }

    for name, rows in subsets.items():

        path = output_paths[name]

        write_jsonl(path, rows)

        manifest["files"][name] = describe(
            path,
            rows,
        )

    atomic_write_json(
        metadata_path,
        manifest,
    )

    print("\n===== FILTER COUNTS =====")

    print(json.dumps(
        dict(counts),
        indent=2,
    ))

    print("\n===== FROZEN SUBSETS =====")

    print(json.dumps(
        manifest["files"],
        indent=2,
    ))

    print(
        "\nUnique selected prompts:",
        TOTAL_COUNT,
    )

    print(
        "Manifest:",
        metadata_path.relative_to(ROOT),
    )

    print(
        "Manifest SHA256:",
        file_sha256(metadata_path),
    )

    print("Distillation prompt preparation: COMPLETE")


if __name__ == "__main__":
    main()
