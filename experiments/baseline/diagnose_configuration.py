"""E24d: controlled configuration sensitivity diagnostics.

Compare:
    BF16 / SDPA / gamma=1
    BF16 / eager / gamma=4

These are diagnostic experiments, not final performance
benchmarks or benchmark-selection experiments.
"""

import argparse
import json
import os
import socket
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from transformers import AutoModelForCausalLM

from src.model_loader import (
    get_model_kwargs,
    load_tokenizer,
)

from src.autoregressive import AutoregressiveGenerator
from src.speculative import SpeculativeGenerator
from src.generation import GenerationConfig
from src.metrics import (
    compare_generation_results,
    get_gpu_memory,
)

from src.config import load_model_config
from src.evaluation_data import sha256_file

from experiments.baseline.multidomain_pilot import (
    load_pilot_workload,
    describe_case,
    verify_inputs,
    validate_generation,
    save_artifact,
)


DEVICE = "cuda:0"

ORIGINAL = Path(
    "results/baseline/"
    "multidomain_pilot_20261214_195744_185862.json"
)

REPEAT = Path(
    "results/baseline/"
    "multidomain_pilot_20261214_215402_752768.json"
)

CONFIGURATIONS = {
    "fp16_sdpa_gamma4": {
        "attention": "sdpa",
        "gamma": 4,
        "precision": "float16",
    },
    "sdpa_gamma1": {
        "attention": "sdpa",
        "gamma": 1,
    },
    "eager_gamma4": {
        "attention": "eager",
        "gamma": 4,
    },
}

GENERATION_CONFIG = GenerationConfig(
    max_new_tokens=64,
    do_sample=False,
    seed=42,
)


def load_references():

    assert sha256_file(ORIGINAL) == (
        "7e2ab95e8abf42163633934e4dec1b81d"
        "481003063e5b1fd3a8a5d1c72a2978d"
    )

    assert sha256_file(REPEAT) == (
        "5ace55a9ae1e38196ca088ee702dff99c"
        "b46906aeaf25009a7da1dad55e4cbac"
    )

    first = json.loads(ORIGINAL.read_text())
    second = json.loads(REPEAT.read_text())

    assert first["pilot_workload"] == second["pilot_workload"]

    references = {
        row["prompt_id"]: row
        for row in first["paired_trials"]
    }

    assert len(references) == 9

    for row in second["paired_trials"]:

        reference = references[row["prompt_id"]]

        for method in [
            "autoregressive",
            "speculative",
        ]:

            assert row[method]["generated_token_ids"] == (
                reference[method]["generated_token_ids"]
            )

    return references


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--configuration",
        required=True,
        choices=list(CONFIGURATIONS),
    )

    args = parser.parse_args()

    settings = CONFIGURATIONS[args.configuration]

    attention = settings["attention"]
    gamma = settings["gamma"]

    precision = settings.get(
        "precision",
        "bfloat16",
    )

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[precision]

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()
    assert transformers.__version__ == "4.51.3"
    assert "A100" in torch.cuda.get_device_name(0)

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True,
    ).strip()

    assert not status, (
        "Commit implementation before execution"
    )

    references = load_references()

    workload = load_pilot_workload()

    source_paths = [
        "experiments/baseline/diagnose_configuration.py",
        "experiments/baseline/multidomain_pilot.py",
        "src/autoregressive.py",
        "src/speculative.py",
        "src/model_loader.py",
        "src/generation.py",
        "src/metrics.py",
        "src/evaluation_loader.py",
        "src/evaluation_data.py",
        "src/config.py",
        "configs/models.yaml",
        "configs/evaluation.yaml",
    ]

    artifact = {
        "experiment_id": (
            "E24e"
            if precision == "float16"
            else "E24d"
        ),

        "experiment_type":
            "controlled_configuration_diagnostic",

        "configuration": args.configuration,

        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "git_commit": commit,

        "git_working_tree_clean": True,

        "source_sha256": {
            name: sha256_file(Path(name))
            for name in source_paths
        },

        "hardware": {
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda,
        },

        "software": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },

        "models": load_model_config(),

        "precision": precision,

        "effective_model_dtypes": {
            "target": precision,
            "draft": precision,
        },

        "precision_override": (
            precision != "bfloat16"
        ),
        "attention_implementation": attention,
        "gamma": gamma,

        "generation_config":
            GENERATION_CONFIG.to_dict(),

        "original_artifact_sha256":
            sha256_file(ORIGINAL),

        "repeat_artifact_sha256":
            sha256_file(REPEAT),

        "pilot_workload": [
            describe_case(item)
            for item in workload
        ],

        "paired_trials": [],

        "status": "started",

        "primary_performance_measurement": False,
    }

    directory = Path("results/diagnostics")

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = directory / (
        f"configuration_{args.configuration}_{stamp}.json"
    )

    assert not output.exists()

    save_artifact(output, artifact)

    print("===== CONTROLLED CONFIGURATION =====")

    print("Configuration:", args.configuration)
    print("Attention:", attention)
    print("Gamma:", gamma)
    print("Precision:", precision)
    print("Git commit:", commit)
    print("Artifact:", output)

    try:

        start = time.perf_counter()

        if precision == "bfloat16":

            sd = SpeculativeGenerator.from_pretrained(
                device=DEVICE,
                attn_implementation=attention,
                gamma=gamma,
            )

        else:

            tokenizer = load_tokenizer()

            model_config = load_model_config()

            models = {}

            for role in ["target", "draft"]:

                kwargs = get_model_kwargs(
                    role=role,
                    device=DEVICE,
                    attn_implementation=attention,
                )

                kwargs["torch_dtype"] = dtype

                assert kwargs["local_files_only"]

                print(
                    "Loading:", role,
                    "dtype:", kwargs["torch_dtype"],
                    "revision:", kwargs["revision"],
                )

                models[role] = (
                    AutoModelForCausalLM.from_pretrained(
                        model_config[role]["model_id"],
                        **kwargs,
                    )
                )

                models[role].eval()

            sd = SpeculativeGenerator(
                target_model=models["target"],
                draft_model=models["draft"],
                tokenizer=tokenizer,
                device=DEVICE,
                gamma=gamma,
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

        for model in [sd.model, sd.draft_model]:

            assert all(
                parameter.dtype == dtype
                for parameter in model.parameters()
            )

            assert model.config._attn_implementation == (
                attention
            )

        artifact["actual_parameter_dtypes"] = {
            "target": str(
                next(sd.model.parameters()).dtype
            ),
            "draft": str(
                next(sd.draft_model.parameters()).dtype
            ),
        }

        print(
            "Actual parameter dtypes:",
            artifact["actual_parameter_dtypes"],
        )

        artifact["actual_attention_implementation"] = {
            "target":
                sd.model.config._attn_implementation,
            "draft":
                sd.draft_model.config._attn_implementation,
        }

        artifact["memory_after_loading"] = (
            get_gpu_memory(DEVICE).to_dict()
        )

        print(
            "Model loading seconds:",
            artifact["model_loading_seconds"],
        )

        print(
            "Actual attention implementations:",
            artifact["actual_attention_implementation"],
        )

        save_artifact(output, artifact)

        warmup_config = GenerationConfig(
            max_new_tokens=8,
            do_sample=False,
            seed=42,
        )

        for generator in [ar, sd]:

            generator.warmup(
                prompt=(
                    "The future of artificial intelligence is"
                ),
                config=warmup_config,
                iterations=2,
            )

            print(generator.method, "warm-up: PASS")

        artifact["warmup_completed"] = True

        save_artifact(output, artifact)

        generators = {
            "autoregressive": ar,
            "speculative": sd,
        }

        for index, item in enumerate(workload):

            record = item["record"]

            historical = references[record.prompt_id]

            order = [
                "autoregressive",
                "speculative",
            ]

            if index % 2:
                order.reverse()

            assert order == historical["execution_order"]

            row = {
                **describe_case(item),
                "pair_number": index + 1,
                "execution_order": order,
                "status": "started",
                "input_validation": {},
                "generation_validation": {},
            }

            artifact["paired_trials"].append(row)

            save_artifact(output, artifact)

            results = {}

            print(
                f"\n===== PAIR {index + 1}/9 "
                f"| {record.prompt_id} ====="
            )

            print("Input tokens:", record.input_tokens)

            for method in order:

                generator = generators[method]

                row["input_validation"][method] = (
                    verify_inputs(generator, item)
                )

                result = generator.generate(
                    prompt=record.prompt,
                    prompt_id=record.prompt_id,
                    config=GENERATION_CONFIG,
                )

                results[method] = result

                row[method] = result.to_dict()

                save_artifact(output, artifact)

                row["generation_validation"][method] = (
                    validate_generation(
                        result,
                        record,
                        sd.tokenizer.eos_token_id,
                    )
                )

                print(
                    method,
                    "output=", result.generated_tokens,
                    "ms/token=", result.latency_ms_per_token,
                    "peak GiB=", result.peak_allocated_gib,
                )

            comparison = compare_generation_results(
                results["autoregressive"],
                results["speculative"],
            )

            row["comparison"] = comparison

            historical_match = historical[
                "comparison"
            ]["same_generated_tokens"]

            current_match = comparison[
                "same_generated_tokens"
            ]

            row["historical_ar_sd_match"] = historical_match
            row["current_ar_sd_match"] = current_match

            row["ar_matches_original_ar"] = (
                results["autoregressive"].generated_token_ids
                == historical["autoregressive"][
                    "generated_token_ids"
                ]
            )

            row["sd_matches_original_sd"] = (
                results["speculative"].generated_token_ids
                == historical["speculative"][
                    "generated_token_ids"
                ]
            )

            row["sd_matches_original_ar"] = (
                results["speculative"].generated_token_ids
                == historical["autoregressive"][
                    "generated_token_ids"
                ]
            )

            row["previous_mismatch_resolved"] = (
                not historical_match and current_match
            )

            row["new_mismatch_introduced"] = (
                historical_match and not current_match
            )

            row["status"] = "completed"

            save_artifact(output, artifact)

            print("Historical AR/SD match:", historical_match)
            print("Current AR/SD match:", current_match)

            print(
                "AR matches original AR:",
                row["ar_matches_original_ar"],
            )

            print(
                "SD matches original AR:",
                row["sd_matches_original_ar"],
            )

            print(
                "First mismatch:",
                comparison["first_mismatch"],
            )

        pairs = artifact["paired_trials"]

        assert len(pairs) == 9

        summary = {
            "completed_pairs": len(pairs),

            "exact_equivalence_pairs": sum(
                row["current_ar_sd_match"]
                for row in pairs
            ),

            "ar_matches_original_ar": sum(
                row["ar_matches_original_ar"]
                for row in pairs
            ),

            "sd_matches_original_sd": sum(
                row["sd_matches_original_sd"]
                for row in pairs
            ),

            "sd_matches_original_ar": sum(
                row["sd_matches_original_ar"]
                for row in pairs
            ),

            "previous_mismatches_resolved": sum(
                row["previous_mismatch_resolved"]
                for row in pairs
            ),

            "new_mismatches_introduced": sum(
                row["new_mismatch_introduced"]
                for row in pairs
            ),

            "maximum_peak_allocated_gib": max(
                row[method]["peak_allocated_gib"]
                for row in pairs
                for method in generators
            ),
        }

        artifact["summary"] = summary

        artifact["status"] = "completed"

        save_artifact(output, artifact)

        print("\n===== FINAL SUMMARY =====")

        print("Configuration:", args.configuration)

        for key, value in summary.items():

            print(f"{key}: {value}")

        print("Artifact:", output)

        print("Artifact SHA256:", sha256_file(output))

        print("Primary performance measurement: NO")

        print("Configuration diagnostic: COMPLETED")

    except Exception as error:

        artifact["status"] = "failed"

        artifact["failure"] = {
            "exception_type": type(error).__name__,
            "message": str(error),
        }

        save_artifact(output, artifact)

        print("Partial diagnostic artifact:", output)

        raise


if __name__ == "__main__":
    main()
