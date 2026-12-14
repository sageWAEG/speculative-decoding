"""Target-only autoregressive GPU baseline validation.

Evidence ID: E04a

Originally executed interactively in the terminal.
Recovered retrospectively as a standalone experiment runner.

Original artifact:
results/baseline/ar_validation_20261214_010727_006015.json

Reproduction:
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        python -u -m experiments.baseline.validate_ar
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
from src.metrics import get_gpu_memory


PROMPT = "The future of artificial intelligence is"
PROMPT_ID = "ar_validation_0001"

REPETITIONS = 5
DEVICE = "cuda:0"

REFERENCE_PATH = Path(
    "results/setup/initial_smoke_test.json"
)

OUTPUT_DIR = Path("results/baseline")


def main():

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()

    # 1. Record hardware and software information

    print("===== EXPERIMENT ENVIRONMENT =====")

    print("Hostname:", socket.gethostname())
    print("Slurm Job ID:", os.environ.get("SLURM_JOB_ID"))
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("CUDA runtime:", torch.version.cuda)

    # 2. Measure memory before loading

    print("\n===== MEMORY BEFORE LOADING =====")

    memory_before = get_gpu_memory(DEVICE)

    print(json.dumps(
        memory_before.to_dict(),
        indent=2,
    ))

    # 3. Load only the target model

    print("\n===== TARGET MODEL LOADING =====")

    load_start = time.perf_counter()

    generator = AutoregressiveGenerator.from_pretrained(
        device=DEVICE,
        attn_implementation="sdpa",
    )

    torch.cuda.synchronize()

    load_seconds = time.perf_counter() - load_start

    print(f"Loading time: {load_seconds:.3f} seconds")

    parameters = sum(
        p.numel()
        for p in generator.model.parameters()
    )

    print("Parameters:", parameters)
    print("Training mode:", generator.model.training)
    print(
        "Dtype:",
        next(generator.model.parameters()).dtype,
    )

    assert parameters == 8030261248
    assert generator.model.training is False

    assert next(
        generator.model.parameters()
    ).dtype == torch.bfloat16

    # 4. Measure target-only memory

    print("\n===== TARGET-ONLY MEMORY =====")

    memory_loaded = get_gpu_memory(DEVICE)

    print(json.dumps(
        memory_loaded.to_dict(),
        indent=2,
    ))

    # 5. Warm-up

    print("\n===== WARM-UP =====")

    generator.warmup(
        prompt=PROMPT,
        config=GenerationConfig(
            max_new_tokens=8,
            seed=42,
        ),
        iterations=2,
    )

    print("Warm-up: PASS")

    # 6. Execute repeated measurements

    print("\n===== MEASURED GENERATION =====")

    config = GenerationConfig(
        max_new_tokens=64,
        do_sample=False,
        seed=42,
    )

    results = []

    for repetition in range(REPETITIONS):

        result = generator.generate(
            prompt=PROMPT,
            prompt_id=PROMPT_ID,
            config=config,
        )

        record = result.to_dict()

        record["repetition"] = repetition + 1

        results.append(record)

        print(
            f"Run {repetition + 1}: "
            f"tokens={result.generated_tokens}, "
            f"wall={result.wall_time_seconds:.4f}s, "
            f"cuda={result.cuda_event_seconds:.4f}s, "
            f"latency={result.latency_ms_per_token:.4f}ms/token, "
            f"throughput={result.throughput_tokens_per_second:.4f}tok/s, "
            f"peak={result.peak_allocated_gib:.4f}GiB"
        )

    # 7. Compare against original smoke test

    print("\n===== CORRECTNESS VALIDATION =====")

    with REFERENCE_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        reference = json.load(f)

    reference_ids = reference[
        "autoregressive"
    ]["generated_token_ids"]

    repeat_equivalence = all(
        r["generated_token_ids"]
        == results[0]["generated_token_ids"]
        for r in results
    )

    reference_equivalence = all(
        r["generated_token_ids"] == reference_ids
        for r in results
    )

    print(
        "Repeated token equivalence:",
        repeat_equivalence,
    )

    print(
        "Original smoke-test equivalence:",
        reference_equivalence,
    )

    print("\nGenerated text:")
    print(results[0]["generated_text"])

    # 8. Calculate descriptive statistics

    latencies = [
        r["latency_ms_per_token"]
        for r in results
    ]

    throughputs = [
        r["throughput_tokens_per_second"]
        for r in results
    ]

    peak_memory = [
        r["peak_allocated_gib"]
        for r in results
    ]

    summary = {
        "repetitions": REPETITIONS,

        "mean_latency_ms_per_token": (
            statistics.mean(latencies)
        ),

        "median_latency_ms_per_token": (
            statistics.median(latencies)
        ),

        "std_latency_ms_per_token": (
            statistics.stdev(latencies)
        ),

        "min_latency_ms_per_token": min(latencies),

        "max_latency_ms_per_token": max(latencies),

        "latency_cv_percent": (
            statistics.stdev(latencies)
            / statistics.mean(latencies)
            * 100
        ),

        "mean_throughput_tokens_per_second": (
            statistics.mean(throughputs)
        ),

        "max_peak_allocated_gib": max(peak_memory),

        "repeat_token_equivalence": repeat_equivalence,

        "reference_token_equivalence": reference_equivalence,
    }

    print("\n===== PERFORMANCE SUMMARY =====")

    print(json.dumps(summary, indent=2))

    # 9. Preserve experimental provenance

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip()

    source_paths = [
        "experiments/baseline/validate_ar.py",
        "src/autoregressive.py",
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
        "experiment_id": "E04_AR_VALIDATION",

        "experiment_type": (
            "single_prompt_baseline_validation"
        ),

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "experiment_runner": (
            "experiments/baseline/validate_ar.py"
        ),

        "git_commit": git_commit,

        "git_working_tree_clean": not bool(git_status),

        "git_status": git_status,

        "source_sha256": source_hashes,

        "hardware": {
            "hostname": socket.gethostname(),

            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),

            "gpu": torch.cuda.get_device_name(0),

            "gpu_count": torch.cuda.device_count(),

            "cuda_runtime": torch.version.cuda,
        },

        "software": {
            "torch": torch.__version__,

            "transformers": transformers.__version__,
        },

        "target_model": load_model_config()["target"],

        "draft_loaded": False,

        "batch_size": 1,

        "attention_implementation": "sdpa",

        "generation_config": config.to_dict(),

        "warmup_config": {
            "iterations": 2,
            "max_new_tokens": 8,
        },

        "model_loading_seconds": load_seconds,

        "memory_before_loading": (
            memory_before.to_dict()
        ),

        "memory_after_loading": (
            memory_loaded.to_dict()
        ),

        "results": results,

        "summary": summary,

        "reference_artifact": str(REFERENCE_PATH),

        "limitations": [
            "Single prompt",
            "Five measured repetitions",
            "Greedy decoding only",
            "Not a formal dataset-level benchmark",
        ],
    }

    # 10. Save results before correctness assertions

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        OUTPUT_DIR
        / f"ar_validation_{timestamp}.json"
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

    assert repeat_equivalence
    assert reference_equivalence

    assert all(
        r["cuda_event_seconds"] is not None
        and r["cuda_event_seconds"] > 0
        for r in results
    )

    assert all(
        r["peak_allocated_gib"] is not None
        and r["peak_allocated_gib"] > 0
        for r in results
    )

    print("\n===== FINAL RESULT =====")

    print("Target-only GPU baseline validation: PASS")


if __name__ == "__main__":
    main()
