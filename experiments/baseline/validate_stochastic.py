"""Preliminary stochastic AR/SD GPU validation.

Evidence ID: E20a

This runner is intended to be committed before execution.

Purpose:
    1. Validate stochastic autoregressive generation.
    2. Validate stochastic speculative decoding.
    3. Check same-method seed reproducibility.
    4. Collect preliminary latency and memory measurements.

This experiment does not establish distributional equivalence.

Execution:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        python -u -m experiments.baseline.validate_stochastic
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
    compare_generation_results,
    get_gpu_memory,
)


# ==================================================
# Experimental configuration
# ==================================================

PROMPT = "The future of artificial intelligence is"
PROMPT_ID = "stochastic_validation_0001"

DEVICE = "cuda:0"

GAMMA = 4

SEEDS = [42, 123, 2026]

TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 0

MAX_NEW_TOKENS = 64

WARMUP_ITERATIONS = 2
WARMUP_NEW_TOKENS = 8

ATTENTION_IMPLEMENTATION = "sdpa"

OUTPUT_DIR = Path("results/baseline")

RUNNER_PATH = (
    "experiments/baseline/validate_stochastic.py"
)


# ==================================================
# Configuration utilities
# ==================================================

def make_config(
    seed,
    max_new_tokens=MAX_NEW_TOKENS,
):

    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        seed=seed,
    )


def configure_sampling(ar, sd):
    """Set sampling parameters on both models."""

    for model in [
        ar.model,
        sd.draft_model,
    ]:

        config = model.generation_config

        config.do_sample = True
        config.temperature = TEMPERATURE
        config.top_p = TOP_P
        config.top_k = TOP_K

    sd.set_gamma(GAMMA)


# ==================================================
# Performance statistics
# ==================================================

def summarize_method(trials, method):

    records = [
        trial[method]
        for trial in trials
    ]

    latencies = [
        record["latency_ms_per_token"]
        for record in records
    ]

    mean = statistics.mean(latencies)
    std = statistics.stdev(latencies)

    return {
        "mean_latency_ms_per_token": mean,

        "median_latency_ms_per_token": (
            statistics.median(latencies)
        ),

        "std_latency_ms_per_token": std,

        "latency_cv_percent": (
            100 * std / mean
        ),

        "min_latency_ms_per_token": min(latencies),

        "max_latency_ms_per_token": max(latencies),

        "mean_throughput_tokens_per_second": (
            statistics.mean(
                record["throughput_tokens_per_second"]
                for record in records
            )
        ),

        "generated_token_counts": [
            record["generated_tokens"]
            for record in records
        ],

        "max_peak_allocated_gib": max(
            record["peak_allocated_gib"]
            for record in records
        ),

        "max_peak_reserved_gib": max(
            record["peak_reserved_gib"]
            for record in records
        ),
    }


# ==================================================
# Main experiment
# ==================================================

def main():

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()

    # 1. Record environment

    print("===== EXPERIMENT ENVIRONMENT =====")

    print("Hostname:", socket.gethostname())
    print("Slurm Job ID:", os.environ.get("SLURM_JOB_ID"))
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("CUDA runtime:", torch.version.cuda)

    # 2. Load models

    print("\n===== MODEL LOADING =====")

    memory_before = get_gpu_memory(DEVICE)

    start = time.perf_counter()

    sd = SpeculativeGenerator.from_pretrained(
        device=DEVICE,
        attn_implementation=ATTENTION_IMPLEMENTATION,
        gamma=GAMMA,
    )

    torch.cuda.synchronize()

    loading_seconds = time.perf_counter() - start

    ar = AutoregressiveGenerator(
        model=sd.model,
        tokenizer=sd.tokenizer,
        device=DEVICE,
    )

    assert ar.model is sd.model

    target_parameters = sum(
        p.numel()
        for p in ar.model.parameters()
    )

    draft_parameters = sum(
        p.numel()
        for p in sd.draft_model.parameters()
    )

    assert target_parameters == 8030261248
    assert draft_parameters == 1235814400

    assert next(
        ar.model.parameters()
    ).dtype == torch.bfloat16

    assert next(
        sd.draft_model.parameters()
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

    generators = {
        "autoregressive": ar,
        "speculative": sd,
    }

    # 3. Configure stochastic generation

    configure_sampling(ar, sd)

    print("\n===== SAMPLING CONFIGURATION =====")

    print(json.dumps(
        make_config(SEEDS[0]).to_dict(),
        indent=2,
    ))

    print(
        "Target top_k:",
        ar.model.generation_config.top_k,
    )

    print(
        "Draft top_k:",
        sd.draft_model.generation_config.top_k,
    )

    print("Gamma:", sd.gamma)

    # Preserve model-level generation settings.
    target_generation_config = (
        ar.model.generation_config.to_dict()
    )

    draft_generation_config = (
        sd.draft_model.generation_config.to_dict()
    )

    # 4. Warm-up

    print("\n===== STOCHASTIC WARM-UP =====")

    warmup_config = make_config(
        seed=SEEDS[0],
        max_new_tokens=WARMUP_NEW_TOKENS,
    )

    for method, generator in generators.items():

        generator.warmup(
            prompt=PROMPT,
            config=warmup_config,
            iterations=WARMUP_ITERATIONS,
        )

        print(f"{method}: PASS")

    # 5. Execute paired stochastic trials

    print("\n===== STOCHASTIC MEASUREMENTS =====")

    trials = []

    for i, seed in enumerate(SEEDS):

        config = make_config(seed)

        if i % 2 == 0:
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

        print(f"\nSeed: {seed}")

        print(
            "Order:",
            " -> ".join(order),
        )

        for method in order:

            result = generators[method].generate(
                prompt=PROMPT,
                prompt_id=PROMPT_ID,
                config=config,
            )

            measured[method] = result

            print(
                f"{method}: "
                f"tokens={result.generated_tokens}, "
                f"wall={result.wall_time_seconds:.4f}s, "
                f"cuda={result.cuda_event_seconds:.4f}s, "
                f"latency={result.latency_ms_per_token:.4f}ms/token, "
                f"throughput={result.throughput_tokens_per_second:.4f}tok/s, "
                f"peak={result.peak_allocated_gib:.4f}GiB"
            )

            print(
                "Generated text:",
                result.generated_text,
            )

        comparison = compare_generation_results(
            measured["autoregressive"],
            measured["speculative"],
        )

        print(
            f"Speedup: {comparison['speedup']:.4f}x"
        )

        print(
            "Same sampled tokens:",
            comparison["same_generated_tokens"],
            "(not required)",
        )

        trials.append({
            "seed": seed,

            "execution_order": order,

            "generation_config": config.to_dict(),

            "autoregressive": (
                measured["autoregressive"].to_dict()
            ),

            "speculative": (
                measured["speculative"].to_dict()
            ),

            "comparison": comparison,
        })

    # 6. Repeat the first seed

    print("\n===== SAME-SEED REPRODUCIBILITY =====")

    reproducibility = {}
    repeat_results = {}

    for method, generator in generators.items():

        repeated = generator.generate(
            prompt=PROMPT,
            prompt_id=PROMPT_ID,
            config=make_config(SEEDS[0]),
        )

        original_ids = trials[0][method][
            "generated_token_ids"
        ]

        reproducibility[method] = (
            repeated.generated_token_ids
            == original_ids
        )

        repeat_results[method] = (
            repeated.to_dict()
        )

        print(
            f"{method}:",
            reproducibility[method],
        )

    # 7. Calculate performance statistics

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

    speedups = [
        trial["comparison"]["speedup"]
        for trial in trials
    ]

    summary = {
        "repetitions": len(SEEDS),

        "autoregressive": ar_summary,

        "speculative": sd_summary,

        "speedup_ratio_of_means": (
            ar_mean / sd_mean
        ),

        "mean_paired_speedup": (
            statistics.mean(speedups)
        ),

        "std_paired_speedup": (
            statistics.stdev(speedups)
        ),

        "latency_reduction_percent": (
            100 * (1 - sd_mean / ar_mean)
        ),

        "same_seed_reproducibility": (
            reproducibility
        ),

        "distributional_equivalence_tested": False,
    }

    print("\n===== STOCHASTIC PERFORMANCE SUMMARY =====")

    print(json.dumps(
        summary,
        indent=2,
    ))

    # 8. Record provenance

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
        "experiment_id": "E20a_STOCHASTIC_VALIDATION",

        "experiment_type": (
            "preliminary_stochastic_execution_validation"
        ),

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "experiment_runner": RUNNER_PATH,

        "git_commit": git_commit,

        "git_status": git_status,

        "git_working_tree_clean": not bool(git_status),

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

        "prompt": PROMPT,

        "prompt_id": PROMPT_ID,

        "gamma": GAMMA,

        "seeds": SEEDS,

        "batch_size": 1,

        "attention_implementation": (
            ATTENTION_IMPLEMENTATION
        ),

        "both_models_resident_during_ar": True,

        "sampling": {
            "do_sample": True,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
        },

        "target_model_generation_config": (
            target_generation_config
        ),

        "draft_model_generation_config": (
            draft_generation_config
        ),

        "warmup": {
            "iterations_per_method": (
                WARMUP_ITERATIONS
            ),

            "generation_config": (
                warmup_config.to_dict()
            ),
        },

        "model_loading_seconds": loading_seconds,

        "memory_before_loading": (
            memory_before.to_dict()
        ),

        "memory_after_loading": (
            memory_loaded.to_dict()
        ),

        "trials": trials,

        "reproducibility_repeat_results": (
            repeat_results
        ),

        "summary": summary,

        "limitations": [
            "Single prompt",
            "Three sampling seeds",
            "Different sampled trajectories may affect latency",
            "No acceptance instrumentation",
            "No rejection-resampling latency breakdown",
            "Effective internal sampling distributions not audited",
            "Distributional equivalence not established",
            "Not a dataset-level benchmark",
        ],
    }

    # 9. Save experimental evidence

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        OUTPUT_DIR
        / f"stochastic_validation_{timestamp}.json"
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

    # 10. Validate execution

    for trial in trials:

        for method in generators:

            record = trial[method]

            assert record["method"] == method

            assert (
                1
                <= record["generated_tokens"]
                <= MAX_NEW_TOKENS
            )

            assert record["generated_tokens"] == len(
                record["generated_token_ids"]
            )

            assert record["wall_time_seconds"] > 0

            assert record["cuda_event_seconds"] > 0

            assert record["peak_allocated_gib"] > 0

            if method == "speculative":

                assert record["gamma"] == GAMMA

            else:

                assert record["gamma"] is None

    print("\n===== FINAL RESULT =====")

    print("Stochastic AR execution: PASS")
    print("Stochastic SD execution: PASS")
    print("Timing and memory validation: PASS")

    if all(reproducibility.values()):

        print("Same-method reproducibility: PASS")

    else:

        print("Same-method reproducibility: REVIEW")

    print("Distributional equivalence: NOT TESTED")

    print("Stochastic GPU execution validation: PASS")


if __name__ == "__main__":
    main()
