"""E25: Validate the primary FP16 inference implementation.

Reproduce historical E24e outputs using the reusable
target-only and paired primary inference factories.

This is an implementation-equivalence diagnostic,
not a primary performance benchmark.
"""

import argparse
import gc
import hashlib
import json
import os
import socket
import subprocess
import time
import traceback

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from src.config import load_model_config

from src.inference_protocol import (
    load_inference_protocol,
)

from src.primary_inference import (
    load_primary_ar_generator,
    load_primary_paired_generators,
    require_primary_cuda,
)

from src.metrics import get_gpu_memory

from experiments.baseline.multidomain_pilot import (
    load_pilot_workload,
    describe_case,
    verify_inputs,
    validate_generation,
    save_artifact,
    WARMUP_PROMPT,
    WARMUP_TOKENS,
    WARMUP_ITERATIONS,
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "results/diagnostics"

RUNNER = (
    "experiments/baseline/"
    "validate_primary_inference.py"
)

REFERENCES = {
    "original": {
        "path": (
            "results/diagnostics/"
            "configuration_fp16_sdpa_gamma4_"
            "20261214_231402_400683.json"
        ),
        "sha256": (
            "75cd4f4fe00f82d082d58f0cc56ed120e"
            "3e36b16474395c63ba0aeea529e9d1a"
        ),
    },

    "repeat": {
        "path": (
            "results/diagnostics/"
            "configuration_fp16_sdpa_gamma4_"
            "20261214_232824_303276.json"
        ),
        "sha256": (
            "7f82a03c750e7def15f7d9d61ae8d7c1"
            "74dbff8a9f9b61822deab3b411369b88"
        ),
    },
}

SOURCE_FILES = [
    RUNNER,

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

    "experiments/baseline/multidomain_pilot.py",

    "configs/models.yaml",
    "configs/evaluation.yaml",
    "configs/inference_protocol.yaml",
]


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def memory_snapshot():

    memory = get_gpu_memory("cuda:0")

    return {
        "total_gib": memory.total_gib,
        "free_gib": memory.free_gib,
        "allocated_gib": memory.allocated_gib,
        "reserved_gib": memory.reserved_gib,
        "peak_allocated_gib":
            memory.peak_allocated_gib,
        "peak_reserved_gib":
            memory.peak_reserved_gib,
    }


def release_unused_memory():

    gc.collect()

    torch.cuda.synchronize()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


def first_mismatch(a, b):

    for position, (x, y) in enumerate(zip(a, b)):

        if x != y:
            return position

    if len(a) != len(b):
        return min(len(a), len(b))

    return None


def load_historical_references():

    loaded = {}

    for label, entry in REFERENCES.items():

        path = ROOT / entry["path"]

        assert sha256(path) == entry["sha256"]

        artifact = json.loads(path.read_text())

        assert artifact["status"] == "completed"

        assert artifact["precision"] == "float16"

        assert artifact["gamma"] == 4

        assert artifact["attention_implementation"] == "sdpa"

        assert artifact["summary"][
            "exact_equivalence_pairs"
        ] == 9

        pairs = {
            row["prompt_id"]: row
            for row in artifact["paired_trials"]
        }

        assert len(pairs) == 9

        loaded[label] = pairs

        print(
            f"Historical {label} artifact: PASS",
            flush=True,
        )

    first = loaded["original"]

    second = loaded["repeat"]

    assert set(first) == set(second)

    for prompt_id in first:

        a = first[prompt_id]
        b = second[prompt_id]

        assert a["prompt_sha256"] == b["prompt_sha256"]

        assert a["input_tokens"] == b["input_tokens"]

        ar_a = a["autoregressive"]["generated_token_ids"]

        sd_a = a["speculative"]["generated_token_ids"]

        ar_b = b["autoregressive"]["generated_token_ids"]

        sd_b = b["speculative"]["generated_token_ids"]

        assert ar_a == sd_a == ar_b == sd_b

        assert (
            a["autoregressive"]["generated_text"]
            == a["speculative"]["generated_text"]
            == b["autoregressive"]["generated_text"]
            == b["speculative"]["generated_text"]
        )

    return first


def verify_workload(workload, references):

    assert len(workload) == len(references) == 9

    identities = set()

    for item in workload:

        record = item["record"]

        prompt_id = record.prompt_id

        assert prompt_id not in identities

        identities.add(prompt_id)

        reference = references[prompt_id]

        assert record.prompt_sha256 == (
            reference["prompt_sha256"]
        )

        assert record.input_tokens == (
            reference["input_tokens"]
        )

        assert item["input_token_ids_sha256"] == (
            reference["input_token_ids_sha256"]
        )

    assert identities == set(references)

    print("Frozen diagnostic workload: PASS", flush=True)


def compare_with_reference(result, reference):

    expected_ids = reference[
        "generated_token_ids"
    ]

    actual_ids = result.generated_token_ids

    return {
        "exact_token_match":
            actual_ids == expected_ids,

        "exact_text_match":
            result.generated_text
            == reference["generated_text"],

        "same_output_length":
            len(actual_ids) == len(expected_ids),

        "first_mismatch":
            first_mismatch(expected_ids, actual_ids),
    }


def run_generation(
    generator,
    item,
    generation_config,
    reference,
):

    record = item["record"]

    input_validation = verify_inputs(
        generator,
        item,
    )

    result = generator.generate(
        prompt=record.prompt,
        prompt_id=record.prompt_id,
        config=generation_config,
    )

    generation_validation = validate_generation(
        result,
        record,
        generator.tokenizer.eos_token_id,
    )

    comparison = compare_with_reference(
        result,
        reference,
    )

    return {
        "result": result.to_dict(),
        "input_validation": input_validation,
        "generation_validation": generation_validation,
        "historical_comparison": comparison,
    }


def summarize(artifact):

    rows = artifact["trials"]

    methods = [
        "target_only_ar",
        "paired_ar",
        "paired_sd",
    ]

    completed = {
        method: 0
        for method in methods
    }

    historical_matches = {
        method: 0
        for method in methods
    }

    text_matches = {
        method: 0
        for method in methods
    }

    peak_memory = {
        method: None
        for method in methods
    }

    target_only_paired_ar_matches = 0

    paired_ar_sd_matches = 0

    all_three_matches = 0

    complete_prompts = 0

    for row in rows:

        for method in methods:

            if method not in row:
                continue

            completed[method] += 1

            comparison = row[method][
                "historical_comparison"
            ]

            historical_matches[method] += (
                comparison["exact_token_match"]
            )

            text_matches[method] += (
                comparison["exact_text_match"]
            )

            peak = row[method]["result"][
                "peak_allocated_gib"
            ]

            if peak_memory[method] is None:

                peak_memory[method] = peak

            else:

                peak_memory[method] = max(
                    peak_memory[method],
                    peak,
                )

        if not all(
            method in row
            for method in methods
        ):
            continue

        complete_prompts += 1

        target_only = row[
            "target_only_ar"
        ]["result"]["generated_token_ids"]

        paired_ar = row[
            "paired_ar"
        ]["result"]["generated_token_ids"]

        paired_sd = row[
            "paired_sd"
        ]["result"]["generated_token_ids"]

        target_only_paired_ar_matches += (
            target_only == paired_ar
        )

        paired_ar_sd_matches += (
            paired_ar == paired_sd
        )

        all_three_matches += (
            target_only == paired_ar == paired_sd
        )

    passed = (
        complete_prompts == 9

        and all(
            completed[method] == 9
            for method in methods
        )

        and all(
            historical_matches[method] == 9
            for method in methods
        )

        and all(
            text_matches[method] == 9
            for method in methods
        )

        and target_only_paired_ar_matches == 9

        and paired_ar_sd_matches == 9

        and all_three_matches == 9
    )

    return {
        "completed_prompts": complete_prompts,

        "completed_generations":
            sum(completed.values()),

        "completed_by_method": completed,

        "historical_token_matches":
            historical_matches,

        "historical_text_matches":
            text_matches,

        "target_only_paired_ar_matches":
            target_only_paired_ar_matches,

        "paired_ar_sd_matches":
            paired_ar_sd_matches,

        "all_three_methods_match":
            all_three_matches,

        "maximum_peak_allocated_gib":
            peak_memory,

        "validation_passed": passed,
    }


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate configuration and historical evidence without loading models.",
    )

    args = parser.parse_args()

    protocol = load_inference_protocol()

    references = load_historical_references()

    workload = load_pilot_workload()

    verify_workload(
        workload,
        references,
    )

    assert protocol.primary_gamma == 4

    assert protocol.generation.do_sample is False

    assert protocol.diagnostic_prompts == len(workload)

    print("Primary protocol: PASS", flush=True)

    if args.preflight_only:

        print("Historical references: 9/9")

        print("Frozen workload: 9/9")

        print("Model weights loaded: NO")

        print("GPU execution: NOT PERFORMED")

        print("E25 CPU preflight: PASS")

        return 0

    require_primary_cuda(protocol)

    git_status = git_output("status", "--porcelain")

    if git_status:

        raise RuntimeError(
            "E25 requires a clean committed working tree."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc)

    filename = (
        "primary_inference_validation_"
        + timestamp.strftime("%Y%m%d_%H%M%S_%f")
        + ".json"
    )

    path = OUTPUT_DIR / filename

    assert not path.exists()

    warmup_config = replace(
        protocol.generation,
        max_new_tokens=WARMUP_TOKENS,
    )

    artifact = {
        "experiment_id": "E25",

        "experiment_type":
            "primary_inference_implementation_validation",

        "timestamp_utc":
            timestamp.isoformat(),

        "git_commit":
            git_output("rev-parse", "HEAD"),

        "git_status":
            git_status,

        "source_sha256": {
            name: sha256(ROOT / name)
            for name in SOURCE_FILES
        },

        "protocol":
            protocol.to_dict(),

        "models":
            load_model_config(),

        "hardware": {
            "hostname": socket.gethostname(),

            "slurm_job_id":
                os.environ.get("SLURM_JOB_ID"),

            "gpu":
                torch.cuda.get_device_name(0),

            "gpu_count":
                torch.cuda.device_count(),

            "cuda_runtime":
                torch.version.cuda,
        },

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                transformers.__version__,
        },

        "historical_references":
            REFERENCES,

        "primary_performance_measurement":
            False,

        "generation_config":
            protocol.generation.to_dict(),

        "warmup_config": {
            "prompt": WARMUP_PROMPT,
            "iterations": WARMUP_ITERATIONS,
            "generation_config":
                warmup_config.to_dict(),
        },

        "pilot_workload": [
            describe_case(item)
            for item in workload
        ],

        "status": "running",

        "active_stage": "initialization",

        "trials": [
            describe_case(item)
            for item in workload
        ],
    }

    print("===== E25 PRIMARY INFERENCE VALIDATION =====")

    print("Git commit:", artifact["git_commit"])

    print("GPU:", artifact["hardware"]["gpu"])

    print("Artifact:", path.relative_to(ROOT))

    save_artifact(path, artifact)

    ar = None
    sd = None

    try:

        # ==========================================
        # Stage 1: target-only generation
        # ==========================================

        artifact["active_stage"] = "target_only_loading"

        artifact["memory_before_target_only_loading"] = (
            memory_snapshot()
        )

        save_artifact(path, artifact)

        print(
            "\n===== TARGET-ONLY FP16 =====",
            flush=True,
        )

        start = time.perf_counter()

        ar, loaded_protocol = (
            load_primary_ar_generator()
        )

        torch.cuda.synchronize()

        artifact["target_only_loading_seconds"] = (
            time.perf_counter() - start
        )

        assert loaded_protocol == protocol

        artifact["target_only_actual_dtype"] = str(
            next(ar.model.parameters()).dtype
        )

        artifact["target_only_actual_attention"] = (
            ar.model.config._attn_implementation
        )

        artifact["memory_after_target_only_loading"] = (
            memory_snapshot()
        )

        ar.warmup(
            WARMUP_PROMPT,
            config=warmup_config,
            iterations=WARMUP_ITERATIONS,
        )

        artifact["target_only_warmup_passed"] = True

        artifact["active_stage"] = "target_only_generation"

        save_artifact(path, artifact)

        for i, (item, row) in enumerate(
            zip(workload, artifact["trials"]),
            start=1,
        ):

            prompt_id = row["prompt_id"]

            print(
                f"\nTarget-only {i}/9 | {prompt_id}",
                flush=True,
            )

            result = run_generation(
                ar,
                item,
                protocol.generation,
                references[prompt_id]["autoregressive"],
            )

            row["target_only_ar"] = result

            comparison = result["historical_comparison"]

            print(
                "Historical token match:",
                comparison["exact_token_match"],
                "| first mismatch:",
                comparison["first_mismatch"],
                flush=True,
            )

            save_artifact(path, artifact)

        # ==========================================
        # Stage 2: release target-only model
        # ==========================================

        artifact["active_stage"] = "target_only_release"

        del ar

        ar = None

        release_unused_memory()

        artifact["memory_after_target_only_release"] = (
            memory_snapshot()
        )

        print(
            "\nMemory after target-only release:",
            artifact["memory_after_target_only_release"],
            flush=True,
        )

        save_artifact(path, artifact)

        # ==========================================
        # Stage 3: paired AR and SD
        # ==========================================

        artifact["active_stage"] = "paired_loading"

        print(
            "\n===== PAIRED FP16 =====",
            flush=True,
        )

        start = time.perf_counter()

        ar, sd, loaded_protocol = (
            load_primary_paired_generators()
        )

        torch.cuda.synchronize()

        artifact["paired_loading_seconds"] = (
            time.perf_counter() - start
        )

        assert loaded_protocol == protocol

        assert ar.model is sd.model

        assert ar.tokenizer is sd.tokenizer

        assert sd.gamma == protocol.primary_gamma

        artifact["paired_shared_target"] = True

        artifact["paired_shared_tokenizer"] = True

        artifact["paired_actual_dtypes"] = {
            "target": str(
                next(ar.model.parameters()).dtype
            ),

            "draft": str(
                next(sd.draft_model.parameters()).dtype
            ),
        }

        artifact["paired_actual_attention"] = {
            "target":
                ar.model.config._attn_implementation,

            "draft":
                sd.draft_model.config._attn_implementation,
        }

        artifact["memory_after_paired_loading"] = (
            memory_snapshot()
        )

        ar.warmup(
            WARMUP_PROMPT,
            config=warmup_config,
            iterations=WARMUP_ITERATIONS,
        )

        sd.warmup(
            WARMUP_PROMPT,
            config=warmup_config,
            iterations=WARMUP_ITERATIONS,
        )

        artifact["paired_warmup_passed"] = True

        artifact["active_stage"] = "paired_generation"

        save_artifact(path, artifact)

        for i, (item, row) in enumerate(
            zip(workload, artifact["trials"]),
            start=1,
        ):

            prompt_id = row["prompt_id"]

            print(
                f"\nPaired {i}/9 | {prompt_id}",
                flush=True,
            )

            methods = [
                (
                    "paired_ar",
                    ar,
                    "autoregressive",
                ),
                (
                    "paired_sd",
                    sd,
                    "speculative",
                ),
            ]

            if i % 2 == 0:
                methods.reverse()

            row["paired_execution_order"] = [
                label
                for label, _, _ in methods
            ]

            for label, generator, reference_method in methods:

                result = run_generation(
                    generator,
                    item,
                    protocol.generation,
                    references[prompt_id][reference_method],
                )

                row[label] = result

                comparison = result[
                    "historical_comparison"
                ]

                print(
                    label,
                    "| historical token match:",
                    comparison["exact_token_match"],
                    "| first mismatch:",
                    comparison["first_mismatch"],
                    flush=True,
                )

                save_artifact(path, artifact)

            target_only_ids = row[
                "target_only_ar"
            ]["result"]["generated_token_ids"]

            paired_ar_ids = row[
                "paired_ar"
            ]["result"]["generated_token_ids"]

            paired_sd_ids = row[
                "paired_sd"
            ]["result"]["generated_token_ids"]

            row["cross_method_comparison"] = {
                "target_only_matches_paired_ar":
                    target_only_ids == paired_ar_ids,

                "paired_ar_matches_paired_sd":
                    paired_ar_ids == paired_sd_ids,

                "all_three_match":
                    target_only_ids
                    == paired_ar_ids
                    == paired_sd_ids,
            }

            print(
                "All three outputs match:",
                row["cross_method_comparison"][
                    "all_three_match"
                ],
                flush=True,
            )

            save_artifact(path, artifact)

        # ==========================================
        # Final validation
        # ==========================================

        artifact["summary"] = summarize(
            artifact
        )

        passed = artifact["summary"][
            "validation_passed"
        ]

        artifact["status"] = (
            "completed"
            if passed
            else "completed_with_correctness_mismatches"
        )

        artifact["active_stage"] = None

        save_artifact(path, artifact)

        print("\n===== FINAL SUMMARY =====")

        print(
            json.dumps(
                artifact["summary"],
                indent=2,
            )
        )

        print("Artifact:", path.relative_to(ROOT))

        print("Artifact SHA256:", sha256(path))

        print("Primary performance measurement: NO")

        print(
            "E25 implementation validation:",
            "PASS" if passed else "FAIL",
        )

        return 0 if passed else 2

    except BaseException as error:

        artifact["status"] = "failed"

        artifact["failure"] = {
            "type": type(error).__name__,

            "message": str(error),

            "traceback":
                traceback.format_exc(),
        }

        artifact["summary"] = summarize(
            artifact
        )

        save_artifact(path, artifact)

        print(
            "E25 failure artifact:",
            path.relative_to(ROOT),
            flush=True,
        )

        raise

    finally:

        ar = None
        sd = None

        gc.collect()

        torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
