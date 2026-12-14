"""Paired greedy AR/SD GPU baseline validation.

Evidence ID: E04b

Originally executed interactively in the terminal.
Recovered retrospectively as a standalone experiment runner.

Original artifact:
results/baseline/paired_validation_20261214_040402_196268.json

Reproduction:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        python -u -m experiments.baseline.validate_greedy
"""

import hashlib
import json
import os
import socket
import statistics
import subprocess
import time

from pathlib import Path
from datetime import datetime, timezone

import torch
import transformers

from src.config import load_model_config
from src.generation import GenerationConfig
from src.autoregressive import AutoregressiveGenerator
from src.speculative import SpeculativeGenerator

from src.metrics import (
    get_gpu_memory,
    compare_generation_results,
)


# ==================================================
# Experimental configuration
# ==================================================

PROMPT = "The future of artificial intelligence is"
PROMPT_ID = "paired_validation_0001"

DEVICE = "cuda:0"

GAMMA = 4
REPETITIONS = 5

GENERATION_CONFIG = GenerationConfig(
    max_new_tokens=64,
    do_sample=False,
    seed=42,
)

WARMUP_CONFIG = GenerationConfig(
    max_new_tokens=8,
    do_sample=False,
    seed=42,
)

WARMUP_ITERATIONS = 2

REFERENCE_PATH = Path(
    "results/baseline/"
    "ar_validation_20261214_010727_006015.json"
)

OUTPUT_DIR = Path("results/baseline")

RUNNER_PATH = (
    "experiments/baseline/validate_greedy.py"
)


# ==================================================
# Performance summary
# ==================================================

def summarize_method(trials, method):

    records = [
        trial[method]
        for trial in trials
    ]

    latencies = [
        r["latency_ms_per_token"]
        for r in records
    ]

    mean = statistics.mean(latencies)
    std = statistics.stdev(latencies)

    return {
        "mean_latency_ms_per_token": mean,

        "median_latency_ms_per_token": (
            statistics.median(latencies)
        ),

        "std_latency_ms_per_token": std,

        "min_latency_ms_per_token": min(latencies),

        "max_latency_ms_per_token": max(latencies),

        "latency_cv_percent": 100 * std / mean,

        "mean_throughput_tokens_per_second": (
            statistics.mean(
                r["throughput_tokens_per_second"]
                for r in records
            )
        ),

        "max_peak_allocated_gib": max(
            r["peak_allocated_gib"]
            for r in records
        ),

        "max_peak_reserved_gib": max(
            r["peak_reserved_gib"]
            for r in records
        ),
    }


# ==================================================
# Main experiment
# ==================================================

def main():

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()

    config = GENERATION_CONFIG
    warmup_config = WARMUP_CONFIG

    # 1. Record experimental environment

    print("===== EXPERIMENT ENVIRONMENT =====")

    print("Hostname:", socket.gethostname())
    print("Slurm Job ID:", os.environ.get("SLURM_JOB_ID"))
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("CUDA runtime:", torch.version.cuda)

    # 2. Load target and draft

    print("\n===== MODEL LOADING =====")

    memory_before = get_gpu_memory(DEVICE)

    start = time.perf_counter()

    sd_generator = SpeculativeGenerator.from_pretrained(
        device=DEVICE,
        attn_implementation="sdpa",
        gamma=GAMMA,
    )

    torch.cuda.synchronize()

    loading_seconds = time.perf_counter() - start

    ar_generator = AutoregressiveGenerator(
        model=sd_generator.model,
        tokenizer=sd_generator.tokenizer,
        device=DEVICE,
    )

    assert ar_generator.model is sd_generator.model

    target_parameters = sum(
        p.numel()
        for p in sd_generator.model.parameters()
    )

    draft_parameters = sum(
        p.numel()
        for p in sd_generator.draft_model.parameters()
    )

    assert target_parameters == 8030261248
    assert draft_parameters == 1235814400

    assert next(
        sd_generator.model.parameters()
    ).dtype == torch.bfloat16

    assert next(
        sd_generator.draft_model.parameters()
    ).dtype == torch.bfloat16

    print(f"Loading time: {loading_seconds:.3f}s")

    print("Target parameters:", target_parameters)
    print("Draft parameters:", draft_parameters)
    print("Shared target model: PASS")

    memory_loaded = get_gpu_memory(DEVICE)

    print("\n===== GPU MEMORY AFTER LOADING =====")

    print(json.dumps(
        memory_loaded.to_dict(),
        indent=2,
    ))

    # 3. Warm-up

    print("\n===== WARM-UP =====")

    for _ in range(WARMUP_ITERATIONS):

        ar_generator.warmup(
            prompt=PROMPT,
            config=warmup_config,
            iterations=1,
        )

        sd_generator.warmup(
            prompt=PROMPT,
            config=warmup_config,
            iterations=1,
        )

    print("AR warm-up: PASS")
    print("SD warm-up: PASS")

    # 4. Paired measurements

    print("\n===== PAIRED MEASUREMENTS =====")

    generators = {
        "autoregressive": ar_generator,
        "speculative": sd_generator,
    }

    trials = []

    for repetition in range(REPETITIONS):

        if repetition % 2 == 0:
            order = [
                "autoregressive",
                "speculative",
            ]
        else:
            order = [
                "speculative",
                "autoregressive",
            ]

        measured = {}

        print(
            f"\nTrial {repetition + 1}: "
            f"{' -> '.join(order)}"
        )

        for method in order:

            result = generators[method].generate(
                prompt=PROMPT,
                prompt_id=PROMPT_ID,
                config=config,
            )

            measured[method] = result

            print(
                f"  {method}: "
                f"tokens={result.generated_tokens}, "
                f"wall={result.wall_time_seconds:.4f}s, "
                f"cuda={result.cuda_event_seconds:.4f}s, "
                f"latency={result.latency_ms_per_token:.4f}ms/token, "
                f"throughput={result.throughput_tokens_per_second:.4f}tok/s, "
                f"peak={result.peak_allocated_gib:.4f}GiB"
            )

        comparison = compare_generation_results(
            measured["autoregressive"],
            measured["speculative"],
        )

        print(
            f"  Speedup: {comparison['speedup']:.4f}x"
        )

        print(
            "  Exact token equivalence:",
            comparison["same_generated_tokens"],
        )

        trials.append({
            "repetition": repetition + 1,

            "execution_order": order,

            "autoregressive": (
                measured["autoregressive"].to_dict()
            ),

            "speculative": (
                measured["speculative"].to_dict()
            ),

            "comparison": comparison,
        })

    # 5. Correctness against previous AR baseline

    print("\n===== CORRECTNESS VALIDATION =====")

    with REFERENCE_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        reference = json.load(f)

    reference_ids = reference["results"][0][
        "generated_token_ids"
    ]

    paired_equivalence = all(
        trial["comparison"]["same_generated_tokens"]
        for trial in trials
    )

    ar_reference_equivalence = all(
        trial["autoregressive"]["generated_token_ids"]
        == reference_ids
        for trial in trials
    )

    sd_reference_equivalence = all(
        trial["speculative"]["generated_token_ids"]
        == reference_ids
        for trial in trials
    )

    print(
        "Paired AR/SD equivalence:",
        paired_equivalence,
    )

    print(
        "AR reference equivalence:",
        ar_reference_equivalence,
    )

    print(
        "SD reference equivalence:",
        sd_reference_equivalence,
    )

    # 6. Performance summary

    ar_summary = summarize_method(
        trials,
        "autoregressive",
    )

    sd_summary = summarize_method(
        trials,
        "speculative",
    )

    ar_mean = ar_summary[
        "mean_latency_ms_per_token"
    ]

    sd_mean = sd_summary[
        "mean_latency_ms_per_token"
    ]

    paired_speedups = [
        trial["comparison"]["speedup"]
        for trial in trials
    ]

    summary = {
        "repetitions": REPETITIONS,

        "autoregressive": ar_summary,

        "speculative": sd_summary,

        "speedup_ratio_of_means": (
            ar_mean / sd_mean
        ),

        "mean_paired_speedup": (
            statistics.mean(paired_speedups)
        ),

        "std_paired_speedup": (
            statistics.stdev(paired_speedups)
        ),

        "latency_reduction_percent": (
            100 * (1 - sd_mean / ar_mean)
        ),

        "paired_token_equivalence": (
            paired_equivalence
        ),

        "ar_reference_equivalence": (
            ar_reference_equivalence
        ),

        "sd_reference_equivalence": (
            sd_reference_equivalence
        ),
    }

    print("\n===== PERFORMANCE SUMMARY =====")

    print(json.dumps(summary, indent=2))

    # 7. Preserve experimental provenance

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip()

    source_paths = [
        RUNNER_PATH,
        "src/autoregressive.py",
        "src/speculative.py",
        "src/generation.py",
        "src/metrics.py",
        "src/model_loader.py",
        "src/config.py",
        "configs/models.yaml",
    ]

    source_hashes = {
        path: hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()
        for path in source_paths
    }

    artifact = {
        "experiment_id": "E04b_SD_PAIRED_VALIDATION",

        "experiment_type": (
            "single_prompt_paired_baseline_validation"
        ),

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "experiment_runner": RUNNER_PATH,

        "git_commit": git_commit,

        "git_working_tree_clean": not bool(git_status),

        "git_status": git_status,

        "source_sha256": source_hashes,

        "hardware": {
            "hostname": socket.gethostname(),

            "slurm_job_id": os.environ.get(
                "SLURM_JOB_ID"
            ),

            "gpu": torch.cuda.get_device_name(0),

            "gpu_count": torch.cuda.device_count(),

            "cuda_runtime": torch.version.cuda,
        },

        "software": {
            "torch": torch.__version__,

            "transformers": transformers.__version__,
        },

        "models": load_model_config(),

        "target_parameters": target_parameters,

        "draft_parameters": draft_parameters,

        "batch_size": 1,

        "attention_implementation": "sdpa",

        "prompt": PROMPT,

        "prompt_id": PROMPT_ID,

        "generation_config": config.to_dict(),

        "gamma": GAMMA,

        "assistant_configuration": {
            "num_assistant_tokens": (
                sd_generator.draft_model
                .generation_config
                .num_assistant_tokens
            ),

            "num_assistant_tokens_schedule": (
                sd_generator.draft_model
                .generation_config
                .num_assistant_tokens_schedule
            ),

            "assistant_confidence_threshold": (
                sd_generator.draft_model
                .generation_config
                .assistant_confidence_threshold
            ),
        },

        "warmup_config": {
            "iterations_per_method": (
                WARMUP_ITERATIONS
            ),

            "generation_config": (
                warmup_config.to_dict()
            ),
        },

        "model_loading_seconds": loading_seconds,

        "both_models_resident_during_ar": True,

        "memory_before_loading": (
            memory_before.to_dict()
        ),

        "memory_after_loading": (
            memory_loaded.to_dict()
        ),

        "trials": trials,

        "summary": summary,

        "reference_artifact": str(REFERENCE_PATH),

        "limitations": [
            "Single evaluation prompt",
            "Five paired repetitions",
            "Greedy decoding only",
            "Both models resident during AR",
            "Actual candidate lengths not measured",
            "Acceptance statistics not measured",
            "Component-level latency not measured",
            "Not a dataset-level benchmark",
        ],
    }

    # 8. Save results

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        OUTPUT_DIR
        / f"paired_validation_{timestamp}.json"
    )

    with output_path.open(
        "x",
        encoding="utf-8",
    ) as f:

        json.dump(
            artifact,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n===== ARTIFACT =====")

    print("Saved:", output_path)

    # 9. Final validation

    assert paired_equivalence, (
        "AR and SD token mismatch"
    )

    assert ar_reference_equivalence, (
        "AR differs from previous reference"
    )

    assert sd_reference_equivalence, (
        "SD differs from previous AR reference"
    )

    assert all(
        trial[method]["generated_tokens"] == 64
        for trial in trials
        for method in generators
    )

    assert all(
        trial[method]["cuda_event_seconds"] > 0
        for trial in trials
        for method in generators
    )

    assert all(
        trial[method]["peak_allocated_gib"] > 0
        for trial in trials
        for method in generators
    )

    print("\n===== FINAL RESULT =====")

    print("Paired greedy GPU baseline validation: PASS")


if __name__ == "__main__":
    main()
