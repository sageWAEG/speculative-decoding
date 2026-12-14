"""Controlled greedy speculation-length sweep.

Evidence:
    E06  - Clean latency across gamma values.
    E11b - Acceptance behavior across gamma values.

Clean timing runs and instrumented diagnostic runs
are intentionally separated.
"""

import hashlib
import json
import os
import socket
import statistics
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from src.config import load_model_config
from src.generation import GenerationConfig
from src.autoregressive import AutoregressiveGenerator
from src.speculative import SpeculativeGenerator
from src.instrumentation import instrument_acceptance

from src.metrics import (
    compare_generation_results,
    get_gpu_memory,
)


PROMPT = "The future of artificial intelligence is"

PROMPT_ID = "gamma_sweep_0001"

DEVICE = "cuda:0"

GAMMAS = [1, 2, 4, 6, 8]

REPETITIONS = 5

SEED = 42

MAX_NEW_TOKENS = 64

WARMUP_TOKENS = 8

WARMUP_ITERATIONS = 2

OUTPUT_DIR = Path("results/profiling")

RUNNER_PATH = "experiments/profiling/sweep_gamma.py"

REFERENCE_PATH = Path(
    "results/baseline/"
    "ar_validation_20261214_010727_006015.json"
)


# ==================================================
# Experiment configuration
# ==================================================

def make_config(max_new_tokens=MAX_NEW_TOKENS):

    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        seed=SEED,
    )


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def build_schedule():

    """Cyclic counterbalancing of gamma execution order."""

    schedule = []

    for repetition in range(REPETITIONS):

        offset = repetition % len(GAMMAS)

        order = GAMMAS[offset:] + GAMMAS[:offset]

        for position, gamma in enumerate(order):

            gamma_index = GAMMAS.index(gamma)

            if (repetition + gamma_index) % 2 == 0:

                methods = [
                    "autoregressive",
                    "speculative",
                ]

            else:

                methods = [
                    "speculative",
                    "autoregressive",
                ]

            schedule.append({
                "repetition": repetition + 1,
                "position": position + 1,
                "gamma": gamma,
                "execution_order": methods,
            })

    return schedule


def load_reference():

    artifact = json.loads(
        REFERENCE_PATH.read_text()
    )

    records = artifact["results"]

    reference = records[0]

    assert reference["prompt"] == PROMPT

    assert artifact["generation_config"] == (
        make_config().to_dict()
    )

    reference_ids = reference["generated_token_ids"]

    assert len(reference_ids) == MAX_NEW_TOKENS

    for record in records:

        assert record["generated_token_ids"] == (
            reference_ids
        )

    return reference


# ==================================================
# Correctness validation
# ==================================================

def validate_result(result, reference):

    return {
        "token_count_match": (
            result.generated_tokens
            == reference["generated_tokens"]
        ),

        "token_match": (
            result.generated_token_ids
            == reference["generated_token_ids"]
        ),

        "text_match": (
            result.generated_text
            == reference["generated_text"]
        ),
    }


# ==================================================
# Clean performance measurements
# ==================================================

def run_pair(
    ar,
    sd,
    entry,
    reference,
):

    gamma = entry["gamma"]

    sd.set_gamma(gamma)

    config = make_config()

    generators = {
        "autoregressive": ar,
        "speculative": sd,
    }

    results = {}

    correctness = {}

    print(
        f"\nRepetition {entry['repetition']} "
        f"| Gamma {gamma} "
        f"| Position {entry['position']}"
    )

    print(
        "Order:",
        " -> ".join(entry["execution_order"]),
    )

    for method in entry["execution_order"]:

        generator = generators[method]

        result = generator.generate(
            prompt=PROMPT,
            prompt_id=PROMPT_ID,
            config=config,
        )

        results[method] = result

        correctness[method] = validate_result(
            result,
            reference,
        )

        print(
            f"{method}: "
            f"tokens={result.generated_tokens}, "
            f"latency="
            f"{result.latency_ms_per_token:.4f} ms/token, "
            f"throughput="
            f"{result.throughput_tokens_per_second:.4f} tok/s"
        )

        print(
            "Target reference match:",
            correctness[method]["token_match"],
        )

    ar_result = results["autoregressive"]

    sd_result = results["speculative"]

    comparison = compare_generation_results(
        ar_result,
        sd_result,
    )

    speedup = (
        ar_result.latency_ms_per_token
        / sd_result.latency_ms_per_token
    )

    print(f"Speedup: {speedup:.4f}x")

    return {
        **entry,

        "generation_config": config.to_dict(),

        "autoregressive": ar_result.to_dict(),

        "speculative": sd_result.to_dict(),

        "comparison": comparison,

        "reference_correctness": correctness,

        "paired_speedup": speedup,
    }


# ==================================================
# Acceptance diagnostics
# ==================================================

def run_diagnostic(sd, gamma, reference):

    sd.set_gamma(gamma)

    config = make_config()

    original_factory = (
        sd.model._get_candidate_generator
    )

    with instrument_acceptance(
        target_model=sd.model,
        gamma=gamma,
        do_sample=False,
    ) as recorder:

        result = sd.generate(
            prompt=PROMPT,
            prompt_id=PROMPT_ID,
            config=config,
        )

    hooks_restored = (
        sd.model._get_candidate_generator
        == original_factory
    )

    recorder.validate_generation_length(
        result.generated_tokens
    )

    acceptance = recorder.to_dict()

    summary = acceptance["summary"]

    correctness = validate_result(
        result,
        reference,
    )

    assert summary["acceptance_count_exact"]

    assert summary["total_proposed_tokens"] == (
        summary["total_accepted_tokens"]
        + summary["total_unaccepted_tokens"]
    )

    assert summary["total_emitted_tokens"] == (
        summary["total_accepted_tokens"]
        + summary["total_target_supplied_tokens"]
    )

    print(f"\n===== GAMMA {gamma} DIAGNOSTIC =====")

    for key in [
        "verification_iterations",
        "total_proposed_tokens",
        "total_accepted_tokens",
        "total_unaccepted_tokens",
        "total_emitted_tokens",
        "total_target_supplied_tokens",
        "acceptance_rate",
        "mean_candidate_length",
        "mean_accepted_length",
        "effective_tokens_per_iteration",
        "full_acceptance_rate",
        "zero_candidate_iterations",
        "confirmed_boundary_adjustments",
    ]:

        print(f"{key}: {summary[key]}")

    print(
        "Candidate lengths:",
        summary["candidate_lengths"],
    )

    print(
        "Accepted lengths:",
        summary["accepted_lengths"],
    )

    print(
        "Target reference match:",
        correctness["token_match"],
    )

    print("Hook restoration:", hooks_restored)

    return {
        "gamma": gamma,

        "generation_config": config.to_dict(),

        "generation": result.to_dict(),

        "reference_correctness": correctness,

        "hooks_restored": hooks_restored,

        "acceptance_statistics": acceptance,

        "instrumented_timing_is_primary": False,
    }


# ==================================================
# Statistical summaries
# ==================================================

def summarize_method(records):

    latency = [
        row["latency_ms_per_token"]
        for row in records
    ]

    throughput = [
        row["throughput_tokens_per_second"]
        for row in records
    ]

    mean_latency = statistics.mean(latency)

    latency_std = (
        statistics.stdev(latency)
        if len(latency) > 1
        else 0.0
    )

    return {
        "repetitions": len(records),

        "mean_latency_ms_per_token": mean_latency,

        "median_latency_ms_per_token": (
            statistics.median(latency)
        ),

        "std_latency_ms_per_token": latency_std,

        "latency_cv_percent": (
            100 * latency_std / mean_latency
        ),

        "min_latency_ms_per_token": min(latency),

        "max_latency_ms_per_token": max(latency),

        "mean_throughput_tokens_per_second": (
            statistics.mean(throughput)
        ),

        "max_peak_allocated_gib": max(
            row["peak_allocated_gib"]
            for row in records
        ),

        "max_peak_reserved_gib": max(
            row["peak_reserved_gib"]
            for row in records
        ),

        "latency_samples_ms_per_token": latency,
    }


def summarize_gamma(gamma, pairs, diagnostic):

    selected = [
        pair
        for pair in pairs
        if pair["gamma"] == gamma
    ]

    assert len(selected) == REPETITIONS

    ar = summarize_method([
        pair["autoregressive"]
        for pair in selected
    ])

    sd = summarize_method([
        pair["speculative"]
        for pair in selected
    ])

    paired_speedups = [
        pair["paired_speedup"]
        for pair in selected
    ]

    ar_latency = ar["mean_latency_ms_per_token"]

    sd_latency = sd["mean_latency_ms_per_token"]

    acceptance = diagnostic[
        "acceptance_statistics"
    ]["summary"]

    iterations = acceptance[
        "verification_iterations"
    ]

    emitted = acceptance["total_emitted_tokens"]

    accepted = acceptance["total_accepted_tokens"]

    proposed = acceptance["total_proposed_tokens"]

    all_correct = all(
        all(
            checks["token_match"]
            and checks["token_count_match"]
            and checks["text_match"]
            for checks
            in pair["reference_correctness"].values()
        )
        for pair in selected
    )

    return {
        "gamma": gamma,

        "autoregressive": ar,

        "speculative": sd,

        "speedup_ratio_of_means": (
            ar_latency / sd_latency
        ),

        "mean_paired_speedup": (
            statistics.mean(paired_speedups)
        ),

        "std_paired_speedup": (
            statistics.stdev(paired_speedups)
            if len(paired_speedups) > 1
            else 0.0
        ),

        "paired_speedup_samples": paired_speedups,

        "latency_reduction_percent": (
            100 * (1 - sd_latency / ar_latency)
        ),

        "acceptance": acceptance,

        "unused_candidate_fraction": (
            (proposed - accepted) / proposed
            if proposed
            else None
        ),

        "accepted_output_fraction": (
            accepted / emitted
        ),

        "target_iteration_reduction_percent": (
            100 * (1 - iterations / emitted)
        ),

        # Descriptive combination of clean timing
        # and separate diagnostic iteration counts.
        # Not directly measured iteration latency.

        "derived_average_sd_iteration_ms": (
            sd_latency * emitted / iterations
        ),

        "clean_target_equivalence": all_correct,

        "diagnostic_target_equivalence": (
            diagnostic["reference_correctness"][
                "token_match"
            ]
        ),
    }


# ==================================================
# Main experiment
# ==================================================

def main():

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()

    assert transformers.__version__ == "4.51.3"

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip()

    assert not git_status, (
        "Commit changes before experiment execution"
    )

    source_paths = [
        RUNNER_PATH,
        "src/instrumentation.py",
        "src/autoregressive.py",
        "src/speculative.py",
        "src/generation.py",
        "src/metrics.py",
        "src/model_loader.py",
        "src/config.py",
        "configs/models.yaml",
    ]

    source_hashes = {
        name: sha256(name)
        for name in source_paths
    }

    reference = load_reference()

    schedule = build_schedule()

    print("===== EXPERIMENT ENVIRONMENT =====")

    print("Git commit:", git_commit)
    print("Hostname:", socket.gethostname())
    print("Slurm job:", os.environ.get("SLURM_JOB_ID"))
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)

    print("\n===== MODEL LOADING =====")

    memory_before = get_gpu_memory(DEVICE)

    start = time.perf_counter()

    sd = SpeculativeGenerator.from_pretrained(
        device=DEVICE,
        attn_implementation="sdpa",
        gamma=4,
    )

    torch.cuda.synchronize()

    loading_seconds = time.perf_counter() - start

    ar = AutoregressiveGenerator(
        model=sd.model,
        tokenizer=sd.tokenizer,
        device=DEVICE,
    )

    memory_loaded = get_gpu_memory(DEVICE)

    assert ar.model is sd.model

    assert next(
        sd.model.parameters()
    ).dtype == torch.bfloat16

    assert next(
        sd.draft_model.parameters()
    ).dtype == torch.bfloat16

    print(
        f"Model loading time: {loading_seconds:.3f}s"
    )

    # ==================================================
    # Warm-up
    # ==================================================

    print("\n===== WARM-UP =====")

    warmup_config = make_config(WARMUP_TOKENS)

    ar.warmup(
        prompt=PROMPT,
        config=warmup_config,
        iterations=WARMUP_ITERATIONS,
    )

    print("AR warm-up: PASS")

    for gamma in GAMMAS:

        sd.set_gamma(gamma)

        sd.warmup(
            prompt=PROMPT,
            config=warmup_config,
            iterations=WARMUP_ITERATIONS,
        )

        print(f"SD gamma={gamma} warm-up: PASS")

    # ==================================================
    # Clean measurements
    # ==================================================

    print("\n===== CLEAN PERFORMANCE MEASUREMENTS =====")

    pairs = []

    for entry in schedule:

        pair = run_pair(
            ar=ar,
            sd=sd,
            entry=entry,
            reference=reference,
        )

        pairs.append(pair)

    # ==================================================
    # Diagnostic measurements
    # ==================================================

    print("\n===== ACCEPTANCE DIAGNOSTICS =====")

    diagnostics = {}

    for gamma in GAMMAS:

        diagnostics[gamma] = run_diagnostic(
            sd=sd,
            gamma=gamma,
            reference=reference,
        )

    # ==================================================
    # Summary
    # ==================================================

    summaries = [
        summarize_gamma(
            gamma,
            pairs,
            diagnostics[gamma],
        )
        for gamma in GAMMAS
    ]

    best_latency = min(
        summaries,
        key=lambda row: row["speculative"][
            "mean_latency_ms_per_token"
        ],
    )

    best_speedup = max(
        summaries,
        key=lambda row: row["speedup_ratio_of_means"],
    )

    print("\n===== GAMMA SWEEP SUMMARY =====")

    print(
        "Gamma | AR ms/tok | SD ms/tok | Speedup | "
        "Accept % | Iterations | Tokens/iteration"
    )

    for row in summaries:

        gamma = row["gamma"]

        ar_latency = row["autoregressive"][
            "mean_latency_ms_per_token"
        ]

        sd_latency = row["speculative"][
            "mean_latency_ms_per_token"
        ]

        speedup = row["speedup_ratio_of_means"]

        a = row["acceptance"]

        acceptance_rate = a["acceptance_rate"]

        rate_text = (
            f"{100 * acceptance_rate:8.4f}"
            if acceptance_rate is not None
            else "     N/A"
        )

        print(
            f"{gamma:5d} | "
            f"{ar_latency:9.4f} | "
            f"{sd_latency:9.4f} | "
            f"{speedup:7.4f} | "
            f"{rate_text} | "
            f"{a['verification_iterations']:10d} | "
            f"{a['effective_tokens_per_iteration']:16.4f}"
        )

    print(
        "Best measured SD latency gamma:",
        best_latency["gamma"],
    )

    print(
        "Best matched speedup gamma:",
        best_speedup["gamma"],
    )

    # ==================================================
    # Preserve raw results
    # ==================================================

    artifact = {
        "experiment_id": "E06_E11b_GAMMA_SWEEP",

        "experiment_type": (
            "preliminary_controlled_gamma_sweep"
        ),

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "experiment_runner": RUNNER_PATH,

        "git_commit": git_commit,

        "git_status": git_status,

        "git_working_tree_clean": True,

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

        "prompt": PROMPT,

        "prompt_id": PROMPT_ID,

        "batch_size": 1,

        "precision": "bfloat16",

        "attention_implementation": "sdpa",

        "both_models_resident_during_ar": True,

        "generation_config": make_config().to_dict(),

        "gammas": GAMMAS,

        "repetitions_per_gamma": REPETITIONS,

        "warmup_config": {
            "generation_config": warmup_config.to_dict(),

            "iterations": WARMUP_ITERATIONS,
        },

        "schedule": schedule,

        "reference_artifact": {
            "path": str(REFERENCE_PATH),
            "sha256": sha256(REFERENCE_PATH),
        },

        "target_reference": {
            "generated_token_ids": reference[
                "generated_token_ids"
            ],

            "generated_text": reference[
                "generated_text"
            ],
        },

        "model_loading_seconds": loading_seconds,

        "memory_before_loading": (
            memory_before.to_dict()
        ),

        "memory_after_loading": (
            memory_loaded.to_dict()
        ),

        "paired_trials": pairs,

        "acceptance_diagnostics": diagnostics,

        "summary_by_gamma": summaries,

        "best_measured_latency_gamma": (
            best_latency["gamma"]
        ),

        "best_measured_speedup_gamma": (
            best_speedup["gamma"]
        ),

        "limitations": [
            "Single evaluation prompt",
            "Greedy decoding only",
            "Five paired timing repetitions per gamma",
            "One acceptance diagnostic per gamma",
            "No component-level latency decomposition",
            "Instrumented latency excluded from primary measurements",
            "Best measured gamma is workload-specific",
            "Not a dataset-level benchmark",
        ],
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = OUTPUT_DIR / (
        f"gamma_sweep_{stamp}.json"
    )

    with output.open("x", encoding="utf-8") as f:

        json.dump(
            artifact,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n===== ARTIFACT =====")

    print("Saved:", output)

    # ==================================================
    # Final validation
    # ==================================================

    assert len(pairs) == (
        len(GAMMAS) * REPETITIONS
    )

    assert len(diagnostics) == len(GAMMAS)

    assert all(
        row["clean_target_equivalence"]
        for row in summaries
    )

    assert all(
        row["diagnostic_target_equivalence"]
        for row in summaries
    )

    assert all(
        record["hooks_restored"]
        for record in diagnostics.values()
    )

    print("\n===== FINAL RESULT =====")

    print("Clean paired trials:", len(pairs))

    print(
        "Acceptance diagnostics:",
        len(diagnostics),
    )

    print("Target output equivalence: PASS")
    print("Acceptance accounting: PASS")
    print("Hook restoration: PASS")
    print("Controlled gamma sweep: PASS")


if __name__ == "__main__":
    main()
