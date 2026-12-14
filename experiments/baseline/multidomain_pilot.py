"""E24: Multi-domain GPU feasibility pilot.

Nine deterministic diagnostic prompts from E23.

Measure clean AR and speculative generation using
the existing baseline generation and timing utilities.

Preserve failed trials and correctness mismatches.
"""

import hashlib
import json
import os
import socket
import subprocess
import time
import traceback

from datetime import datetime, timezone
from pathlib import Path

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

from src.evaluation_data import sha256_file

from src.evaluation_loader import (
    DATASET_NAMES,
    load_frozen_evaluation_dataset,
)


ROOT = Path(__file__).resolve().parents[2]

RUNNER_PATH = (
    "experiments/baseline/multidomain_pilot.py"
)

DEVICE = "cuda:0"

GAMMA = 4
SEED = 42
MAX_NEW_TOKENS = 64

WARMUP_PROMPT = (
    "The future of artificial intelligence is"
)

WARMUP_TOKENS = 8
WARMUP_ITERATIONS = 2

MANIFEST_PATH = (
    ROOT / "docs/evaluation_dataset_manifest.json"
)

VALIDATION_PATH = ROOT / (
    "results/evaluation/"
    "frozen_benchmark_validation.json"
)

EXPECTED_MANIFEST_SHA256 = (
    "edbfbe53847840d672824fbea211c56c"
    "0881461a5a5dad505c516ed87cd5ce9d"
)

EXPECTED_VALIDATION_SHA256 = (
    "aef67689c94b6fad9c634525f6ad18a10"
    "f91c96e8a34dec94f58ea78eeb0149d"
)

EXPECTED_CASES = {
    "humaneval": [
        (23, 39),
        (146, 115),
        (129, 392),
    ],
    "gsm8k": [
        (758, 30),
        (451, 61),
        (1209, 167),
    ],
    "cnn_dailymail": [
        (3753, 185),
        (7574, 868),
        (9196, 2180),
    ],
}


# ==================================================
# Experiment configuration
# ==================================================

def make_config(max_new_tokens=MAX_NEW_TOKENS):

    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        seed=SEED,
        use_cache=True,
    )


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def describe_file(path):

    path = Path(path)

    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


# ==================================================
# Pilot workload
# ==================================================

def load_pilot_workload():

    assert sha256_file(MANIFEST_PATH) == (
        EXPECTED_MANIFEST_SHA256
    )

    assert sha256_file(VALIDATION_PATH) == (
        EXPECTED_VALIDATION_SHA256
    )

    manifest = json.loads(
        MANIFEST_PATH.read_text()
    )

    validation = json.loads(
        VALIDATION_PATH.read_text()
    )

    assert validation["benchmark_manifest_sha256"] == (
        EXPECTED_MANIFEST_SHA256
    )

    assert validation["verified_records"] == 300

    verified = {
        row["prompt_id"]: row
        for row in validation["results"]
    }

    assert len(verified) == 300

    assert manifest["generation_configuration"][
        "max_new_tokens"
    ] == MAX_NEW_TOKENS

    assert manifest["generation_configuration"][
        "do_sample"
    ] is False

    assert manifest["speculative_configuration"][
        "primary_gamma"
    ] == GAMMA

    workload = []

    for name in DATASET_NAMES:

        records = load_frozen_evaluation_dataset(name)

        ordered = sorted(
            records,
            key=lambda record: (
                record.input_tokens,
                record.source_index,
            ),
        )

        cases = [
            ("shortest", 0),
            ("lower_middle", 49),
            ("longest", 99),
        ]

        for index, (label, rank) in enumerate(cases):

            record = ordered[rank]

            expected = EXPECTED_CASES[name][index]

            assert (
                record.source_index,
                record.input_tokens,
            ) == expected

            reference = verified[record.prompt_id]

            assert reference["prompt_sha256"] == (
                record.prompt_sha256
            )

            assert reference["verified_input_tokens"] == (
                record.input_tokens
            )

            workload.append({
                "dataset": name,
                "case": label,
                "rank": rank,
                "record": record,
                "input_token_ids_sha256":
                    reference["input_token_ids_sha256"],
            })

    assert len(workload) == 9

    assert sum(
        item["record"].input_tokens
        for item in workload
    ) == 4037

    return workload


def describe_case(item):

    record = item["record"]

    return {
        "dataset": item["dataset"],
        "case": item["case"],
        "rank": item["rank"],
        "prompt_id": record.prompt_id,
        "source_index": record.source_index,
        "input_tokens": record.input_tokens,
        "prompt_sha256": record.prompt_sha256,
        "input_token_ids_sha256":
            item["input_token_ids_sha256"],
    }


# ==================================================
# Input verification
# ==================================================

def verify_inputs(generator, item):

    record = item["record"]

    inputs = generator.prepare_inputs(record.prompt)

    ids = inputs["input_ids"]

    mask = inputs["attention_mask"]

    assert ids.shape == mask.shape

    assert ids.shape[0] == 1

    assert ids.shape[1] == record.input_tokens

    assert int(mask.sum().item()) == record.input_tokens

    token_ids = ids[0].detach().cpu().tolist()

    digest = hashlib.sha256(
        json.dumps(
            token_ids,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    assert digest == item["input_token_ids_sha256"], (
        f"Input-token hash mismatch: {record.prompt_id}"
    )

    generator.validate_context_length(
        record.input_tokens,
        MAX_NEW_TOKENS,
    )

    return {
        "input_tokens": len(token_ids),
        "input_token_ids_sha256": digest,
        "input_token_hash_match": True,
        "context_valid": True,
    }


# ==================================================
# Generation result validation
# ==================================================

def validate_generation(result, record, eos_token_id):

    assert result.prompt_id == record.prompt_id

    assert result.prompt == record.prompt

    assert result.input_tokens == record.input_tokens

    assert result.generated_tokens == len(
        result.generated_token_ids
    )

    assert 1 <= result.generated_tokens <= MAX_NEW_TOKENS

    assert result.wall_time_seconds > 0

    assert result.cuda_event_seconds is not None

    assert result.peak_allocated_gib is not None

    assert result.peak_reserved_gib is not None

    ended_with_eos = (
        result.generated_token_ids[-1] == eos_token_id
    )

    reached_token_cap = (
        result.generated_tokens == MAX_NEW_TOKENS
    )

    if not reached_token_cap:
        assert ended_with_eos, (
            "Generation ended before cap without EOS"
        )

    return {
        "input_count_match": True,
        "output_count_match": True,
        "ended_with_eos": ended_with_eos,
        "reached_token_cap": reached_token_cap,
        "early_eos": (
            ended_with_eos and not reached_token_cap
        ),
    }


# ==================================================
# Persistent artifact
# ==================================================

def save_artifact(path, artifact):

    # Atomic replacement protects completed evidence
    # against an interrupted JSON write.

    temporary = path.with_suffix(".json.tmp")

    with temporary.open("w", encoding="utf-8") as file:

        json.dump(
            artifact,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")
        file.flush()

        os.fsync(file.fileno())

    temporary.replace(path)


# ==================================================
# Main
# ==================================================

def main():

    assert torch.cuda.is_available()

    assert torch.cuda.device_count() == 1

    assert torch.cuda.is_bf16_supported()

    assert "A100" in torch.cuda.get_device_name(0)

    assert transformers.__version__ == "4.51.3"

    git_commit = git_output("rev-parse", "HEAD")

    git_status = git_output("status", "--porcelain")

    assert not git_status, (
        "Commit implementation before GPU execution"
    )

    workload = load_pilot_workload()

    source_paths = [
        RUNNER_PATH,
        "src/autoregressive.py",
        "src/speculative.py",
        "src/generation.py",
        "src/metrics.py",
        "src/model_loader.py",
        "src/config.py",
        "src/evaluation_loader.py",
        "src/evaluation_data.py",
        "configs/models.yaml",
        "configs/evaluation.yaml",
    ]

    artifact = {
        "experiment_id": "E24",

        "experiment_type":
            "multidomain_gpu_feasibility_pilot",

        "experiment_runner": RUNNER_PATH,

        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "git_commit": git_commit,
        "git_status": git_status,
        "git_working_tree_clean": True,

        "source_sha256": {
            name: sha256_file(ROOT / name)
            for name in source_paths
        },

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

        "benchmark_manifest":
            describe_file(MANIFEST_PATH),

        "benchmark_validation":
            describe_file(VALIDATION_PATH),

        "batch_size": 1,
        "precision": "bfloat16",
        "attention_implementation": "sdpa",
        "gamma": GAMMA,
        "both_models_resident_during_ar": True,

        "generation_config": make_config().to_dict(),

        "warmup_config": {
            "prompt": WARMUP_PROMPT,
            "generation_config":
                make_config(WARMUP_TOKENS).to_dict(),
            "iterations_per_method": WARMUP_ITERATIONS,
        },

        "pilot_workload": [
            describe_case(item)
            for item in workload
        ],

        "paired_trials": [],

        "status": "started",

        "limitations": [
            "Nine diagnostic prompts, not a random sample.",
            "One timed pair per prompt.",
            "Greedy decoding only.",
            "No acceptance instrumentation.",
            "No component-level latency decomposition.",
            "Common short-prompt warm-up.",
            "Allocator reservation may depend on previous trials.",
            "Optional 3099-token stress case not included.",
        ],
    }

    directory = ROOT / "results/baseline"

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = directory / (
        f"multidomain_pilot_{stamp}.json"
    )

    assert not output.exists()

    save_artifact(output, artifact)

    print("===== EXPERIMENT ENVIRONMENT =====")

    print("Git commit:", git_commit)

    print("Hostname:", socket.gethostname())

    print("Slurm job:", os.environ.get("SLURM_JOB_ID"))

    print("GPU:", torch.cuda.get_device_name(0))

    print("PyTorch:", torch.__version__)

    print("Transformers:", transformers.__version__)

    print("Artifact:", output.relative_to(ROOT))

    try:

        # ==========================================
        # Load both models once
        # ==========================================

        print("\n===== MODEL LOADING =====")

        artifact["memory_before_loading"] = (
            get_gpu_memory(DEVICE).to_dict()
        )

        start = time.perf_counter()

        sd = SpeculativeGenerator.from_pretrained(
            device=DEVICE,
            attn_implementation="sdpa",
            gamma=GAMMA,
        )

        torch.cuda.synchronize()

        artifact["model_loading_seconds"] = (
            time.perf_counter() - start
        )

        ar = AutoregressiveGenerator(
            model=sd.model,
            tokenizer=sd.tokenizer,
            device=DEVICE,
        )

        assert ar.model is sd.model

        assert ar.tokenizer is sd.tokenizer

        assert next(
            sd.model.parameters()
        ).dtype == torch.bfloat16

        assert next(
            sd.draft_model.parameters()
        ).dtype == torch.bfloat16

        artifact["memory_after_loading"] = (
            get_gpu_memory(DEVICE).to_dict()
        )

        print(
            "Model loading seconds:",
            artifact["model_loading_seconds"],
        )

        print(
            "Memory after loading:",
            artifact["memory_after_loading"],
        )

        save_artifact(output, artifact)

        # ==========================================
        # Untimed warm-up
        # ==========================================

        print("\n===== WARM-UP =====")

        warmup_config = make_config(WARMUP_TOKENS)

        for generator in [ar, sd]:

            generator.warmup(
                prompt=WARMUP_PROMPT,
                config=warmup_config,
                iterations=WARMUP_ITERATIONS,
            )

            print(generator.method, "warm-up: PASS")

        artifact["warmup_completed"] = True

        save_artifact(output, artifact)

        generators = {
            "autoregressive": ar,
            "speculative": sd,
        }

        config = make_config()

        # ==========================================
        # Nine paired measurements
        # ==========================================

        print("\n===== MULTI-DOMAIN PAIRED PILOT =====")

        for index, item in enumerate(workload):

            record = item["record"]

            order = [
                "autoregressive",
                "speculative",
            ]

            if index % 2 == 1:
                order.reverse()

            pair = {
                **describe_case(item),

                "pair_number": index + 1,

                "execution_order": order,

                "input_validation": {},

                "generation_validation": {},

                "status": "started",
            }

            artifact["paired_trials"].append(pair)

            save_artifact(output, artifact)

            print(
                f"\n===== PAIR {index + 1}/9 "
                f"| {item['dataset']} "
                f"| {item['case']} ====="
            )

            print("Prompt ID:", record.prompt_id)

            print("Input tokens:", record.input_tokens)

            print("Order:", " -> ".join(order))

            results = {}

            for method in order:

                generator = generators[method]

                pair["active_method"] = method

                pair["input_validation"][method] = (
                    verify_inputs(generator, item)
                )

                save_artifact(output, artifact)

                result = generator.generate(
                    prompt=record.prompt,
                    prompt_id=record.prompt_id,
                    config=config,
                )

                results[method] = result

                pair[method] = result.to_dict()

                # Preserve generation before validation.

                save_artifact(output, artifact)

                pair["generation_validation"][method] = (
                    validate_generation(
                        result,
                        record,
                        sd.tokenizer.eos_token_id,
                    )
                )

                print(
                    f"{method}: "
                    f"output={result.generated_tokens}, "
                    f"wall={result.wall_time_seconds:.6f}s, "
                    f"latency="
                    f"{result.latency_ms_per_token:.6f}ms/token, "
                    f"CUDA={result.cuda_event_seconds:.6f}s, "
                    f"peak_allocated="
                    f"{result.peak_allocated_gib:.6f}GiB, "
                    f"peak_reserved="
                    f"{result.peak_reserved_gib:.6f}GiB"
                )

                save_artifact(output, artifact)

            ar_result = results["autoregressive"]

            sd_result = results["speculative"]

            comparison = compare_generation_results(
                ar_result,
                sd_result,
            )

            comparison["wall_time_speedup"] = (
                ar_result.wall_time_seconds
                / sd_result.wall_time_seconds
            )

            exact_match = (
                comparison["same_generated_tokens"]
                and comparison["same_output_length"]
                and comparison["same_generated_text"]
            )

            pair["comparison"] = comparison

            pair["correctness_preserving_speedup"] = (
                exact_match
            )

            pair["status"] = (
                "passed"
                if exact_match
                else "correctness_mismatch"
            )

            pair.pop("active_method", None)

            save_artifact(output, artifact)

            print(
                "Generated token equivalence:",
                comparison["same_generated_tokens"],
            )

            print(
                "Generated text equivalence:",
                comparison["same_generated_text"],
            )

            print(
                "First mismatch:",
                comparison["first_mismatch"],
            )

            print(
                "Latency speedup:",
                comparison["speedup"],
            )

            print("Pair status:", pair["status"])

        # ==========================================
        # Pilot summary
        # ==========================================

        pairs = artifact["paired_trials"]

        passed = [
            pair
            for pair in pairs
            if pair["status"] == "passed"
        ]

        mismatches = [
            pair
            for pair in pairs
            if pair["status"] == "correctness_mismatch"
        ]

        artifact["summary"] = {
            "completed_pairs": len(pairs),
            "completed_generations": 2 * len(pairs),
            "exact_equivalence_pairs": len(passed),
            "correctness_mismatch_pairs": len(mismatches),
            "maximum_input_tokens": max(
                pair["input_tokens"]
                for pair in pairs
            ),
            "maximum_peak_allocated_gib": max(
                pair[method]["peak_allocated_gib"]
                for pair in pairs
                for method in generators
            ),
            "maximum_peak_reserved_gib": max(
                pair[method]["peak_reserved_gib"]
                for pair in pairs
                for method in generators
            ),
            "early_eos_generations": sum(
                pair["generation_validation"][method][
                    "early_eos"
                ]
                for pair in pairs
                for method in generators
            ),
            "out_of_memory_errors": 0,
        }

        artifact["status"] = (
            "passed"
            if len(passed) == 9
            else "completed_with_correctness_mismatches"
        )

        save_artifact(output, artifact)

        print("\n===== PILOT SUMMARY =====")

        print(
            "Dataset | Input | AR output | SD output | "
            "AR ms/token | SD ms/token | Speedup | Match"
        )

        for pair in pairs:

            a = pair["autoregressive"]
            s = pair["speculative"]
            c = pair["comparison"]

            print(
                f"{pair['dataset']} | "
                f"{pair['input_tokens']} | "
                f"{a['generated_tokens']} | "
                f"{s['generated_tokens']} | "
                f"{a['latency_ms_per_token']:.6f} | "
                f"{s['latency_ms_per_token']:.6f} | "
                f"{c['speedup']:.6f} | "
                f"{c['same_generated_tokens']}"
            )

        print("\n===== FINAL RESULT =====")

        for key, value in artifact["summary"].items():

            print(f"{key}: {value}")

        print("Artifact:", output.relative_to(ROOT))

        print("Artifact SHA256:", sha256_file(output))

        print("Pilot status:", artifact["status"])

        if mismatches:
            raise SystemExit(2)

    except Exception as error:

        artifact["status"] = "failed"

        artifact["failure"] = {
            "exception_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
            "is_cuda_out_of_memory": isinstance(
                error,
                torch.cuda.OutOfMemoryError,
            ),
        }

        save_artifact(output, artifact)

        print("\n===== PILOT FAILURE =====")

        print("Exception:", repr(error))

        print("Partial evidence saved:", output)

        print("Artifact SHA256:", sha256_file(output))

        raise


if __name__ == "__main__":
    main()
