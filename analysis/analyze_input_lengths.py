"""Analyze evaluation input lengths using the pinned tokenizer.

No model weights, GPU execution, prompt truncation,
or evaluation subset selection are required.
"""

import hashlib
import json
import platform
import statistics
import subprocess

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import transformers

from transformers import AutoConfig

from src.evaluation_data import (
    load_evaluation_config,
    load_source_manifest,
    iter_evaluation_records,
)

from src.model_loader import (
    load_tokenizer,
    load_model_config,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "results/evaluation"


# ==================================================
# Utilities
# ==================================================

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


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


# ==================================================
# Tokenization
# ==================================================

def count_input_tokens(tokenizer, prompt):

    # Match AutoregressiveGenerator.prepare_inputs().
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        return_attention_mask=True,
    )

    ids = inputs["input_ids"]
    mask = inputs["attention_mask"]

    assert ids.ndim == 2
    assert ids.shape[0] == 1
    assert ids.shape == mask.shape

    count = int(ids.shape[1])

    assert count > 0

    # No padding is expected for a single unpadded prompt.
    assert int(mask.sum().item()) == count

    return count


def get_context_limits(model_config):

    limits = {}

    for role in ["target", "draft"]:

        entry = model_config[role]

        config = AutoConfig.from_pretrained(
            entry["model_id"],
            revision=entry["revision"],
            local_files_only=True,
            trust_remote_code=False,
        )

        limit = int(config.max_position_embeddings)

        assert limit > 0

        limits[role] = limit

    return limits


# ==================================================
# Descriptive statistics
# ==================================================

def summarize_lengths(
    lengths,
    context_limit,
    max_new_tokens,
):

    assert len(lengths) > 1
    assert all(value > 0 for value in lengths)

    array = np.asarray(
        lengths,
        dtype=np.int64,
    )

    quantiles = np.percentile(
        array,
        [25, 50, 75, 90, 95, 99],
        method="linear",
    )

    thresholds = [
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
    ]

    threshold_counts = {}

    for threshold in thresholds:

        count = int(
            np.sum(array > threshold)
        )

        threshold_counts[str(threshold)] = {
            "count": count,
            "percent": (
                100 * count / len(lengths)
            ),
        }

    return {
        "num_records": len(lengths),

        "min": int(array.min()),
        "max": int(array.max()),

        "mean": float(array.mean()),

        "median": float(
            statistics.median(lengths)
        ),

        "sample_std": float(
            statistics.stdev(lengths)
        ),

        "p25": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p75": float(quantiles[2]),
        "p90": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "p99": float(quantiles[5]),

        "iqr": float(
            quantiles[2] - quantiles[0]
        ),

        "total_input_tokens": int(array.sum()),

        "context_limit_violations": int(
            np.sum(
                array + max_new_tokens
                > context_limit
            )
        ),

        "above_input_thresholds":
            threshold_counts,
    }


# ==================================================
# Main
# ==================================================

def main():

    revision = git_revision()
    status = git_status()

    config = load_evaluation_config()

    source_manifest = load_source_manifest()

    model_config = load_model_config()

    tokenizer = load_tokenizer()

    context_limits = get_context_limits(
        model_config
    )

    context_limit = min(
        context_limits.values()
    )

    max_new_tokens = config[
        "generation"
    ]["max_new_tokens"]

    tokenizer_role = model_config[
        "tokenizer"
    ]["source"]

    tokenizer_source = model_config[
        tokenizer_role
    ]

    historical_prompt = (
        "The future of artificial intelligence is"
    )

    assert count_input_tokens(
        tokenizer,
        historical_prompt,
    ) == 7

    print("===== INPUT TOKEN-LENGTH ANALYSIS =====")

    print("Git revision:", revision)
    print("Git working tree clean:", not bool(status))
    print("Target context limit:", context_limits["target"])
    print("Draft context limit:", context_limits["draft"])
    print("Shared context limit:", context_limit)
    print("Maximum new tokens:", max_new_tokens)

    dataset_results = {}

    all_lengths = []

    global_ids = set()

    for name, dataset in config["datasets"].items():

        print(f"\n===== {name.upper()} =====")

        records = []
        lengths = []

        hashes = set()

        for index, record in enumerate(
            iter_evaluation_records(
                name,
                config=config,
                manifest=source_manifest,
            )
        ):

            assert record.source_index == index

            assert record.prompt_id not in global_ids

            global_ids.add(record.prompt_id)

            count = count_input_tokens(
                tokenizer,
                record.prompt,
            )

            lengths.append(count)

            hashes.add(record.prompt_sha256)

            records.append({
                "prompt_id": record.prompt_id,
                "source_id": record.source_id,
                "source_index": record.source_index,
                "prompt_sha256": record.prompt_sha256,
                "input_tokens": count,
            })

            if (index + 1) % 1000 == 0:

                print(
                    "Processed:",
                    index + 1,
                    flush=True,
                )

        assert len(records) == (
            dataset["expected_test_records"]
        )

        summary = summarize_lengths(
            lengths,
            context_limit,
            max_new_tokens,
        )

        summary["unique_prompt_hashes"] = len(hashes)

        summary["duplicate_prompt_occurrences"] = (
            len(records) - len(hashes)
        )

        dataset_results[name] = {
            "dataset_revision": dataset["revision"],
            "summary": summary,
            "records": records,
        }

        all_lengths.extend(lengths)

        print("Records:", len(records))
        print("Unique prompt hashes:", len(hashes))

        for key in [
            "min",
            "max",
            "mean",
            "median",
            "sample_std",
            "p25",
            "p75",
            "p90",
            "p95",
            "p99",
            "iqr",
            "total_input_tokens",
            "context_limit_violations",
        ]:

            print(f"{key}: {summary[key]}")

        print("Above input thresholds:")

        for threshold, values in summary[
            "above_input_thresholds"
        ].items():

            print(
                f"  > {threshold}:",
                values["count"],
                f"({values['percent']:.4f}%)",
            )

        print("Length measurement: PASS")

    assert len(all_lengths) == 12973

    assert len(global_ids) == 12973

    combined_summary = summarize_lengths(
        all_lengths,
        context_limit,
        max_new_tokens,
    )

    print("\n===== COMBINED INVENTORY =====")

    print("Source prompts:", len(all_lengths))

    print(
        "Total input tokens:",
        combined_summary["total_input_tokens"],
    )

    print(
        "Maximum input length:",
        combined_summary["max"],
    )

    print(
        "Context-limit violations:",
        combined_summary["context_limit_violations"],
    )

    source_paths = [
        "analysis/analyze_input_lengths.py",
        "src/evaluation_data.py",
        "src/autoregressive.py",
        "src/model_loader.py",
        "configs/evaluation.yaml",
        "configs/models.yaml",
        "docs/evaluation_source_manifest.json",
    ]

    timestamp = datetime.now(timezone.utc)

    artifact = {
        "analysis_type":
            "evaluation_source_input_length_analysis",

        "timestamp_utc": timestamp.isoformat(),

        "git_commit": revision,

        "git_working_tree_clean": not bool(status),

        "git_status": status,

        "source_sha256": {
            name: sha256(ROOT / name)
            for name in source_paths
        },

        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "transformers": transformers.__version__,
        },

        "tokenizer": {
            "model_id": tokenizer_source["model_id"],
            "revision": tokenizer_source["revision"],
            "class": type(tokenizer).__name__,
            "is_fast": tokenizer.is_fast,
            "vocab_size": len(tokenizer),
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "padding_side": tokenizer.padding_side,
            "tokenization_kwargs": {
                "return_tensors": "pt",
                "return_attention_mask": True,
            },
        },

        "context_limits": context_limits,

        "shared_context_limit": context_limit,

        "max_new_tokens": max_new_tokens,

        "percentile_method": "linear",

        "datasets": dataset_results,

        "combined_summary": combined_summary,

        "limitations": [
            "All source records are included.",
            "Within-dataset duplicates are retained.",
            "No evaluation subset has been selected.",
            "No prompt truncation has been applied.",
            "No model inference was performed.",
            "Input length alone does not establish latency.",
            "Combined statistics are weighted by source dataset sizes.",
        ],
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = timestamp.strftime(
        "input_lengths_%Y%m%d_%H%M%S_%f.json"
    )

    output = OUTPUT_DIR / filename

    with output.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            artifact,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n===== ARTIFACT =====")

    print("Saved:", output.relative_to(ROOT))
    print("Bytes:", output.stat().st_size)
    print("SHA256:", sha256(output))

    print("\n===== FINAL RESULT =====")

    print("Datasets analyzed: 3 / 3")
    print("Prompts measured:", len(all_lengths))
    print("Historical tokenizer consistency: PASS")
    print("Input token-length analysis: PASS")
    print("Subset selection: NOT PERFORMED")
    print("Truncation: NOT PERFORMED")
    print("Model weights loaded: NO")
    print("GPU execution: NOT PERFORMED")


if __name__ == "__main__":
    main()
