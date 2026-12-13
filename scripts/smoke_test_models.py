"""Reproducible GPU smoke tests for speculative decoding."""

import argparse
import json
import os
import time

from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from src.config import load_model_config
from src.model_loader import load_model_pair


GIB = 1024 ** 3

DEFAULT_PROMPT = "The future of artificial intelligence is"


def report_gpu_memory(label: str) -> dict:
    """Measure current and peak GPU memory."""

    torch.cuda.synchronize()

    free, total = torch.cuda.mem_get_info(0)

    memory = {
        "total_gib": total / GIB,
        "free_gib": free / GIB,
        "allocated_gib": (
            torch.cuda.memory_allocated(0) / GIB
        ),
        "reserved_gib": (
            torch.cuda.memory_reserved(0) / GIB
        ),
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated(0) / GIB
        ),
    }

    print(f"\n===== {label} =====")

    for key, value in memory.items():
        print(f"{key}: {value:.3f} GiB")

    return memory


def validate_model(model, role: str) -> dict:
    """Validate model precision and device placement."""

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    dtypes = {str(p.dtype) for p in model.parameters()}
    devices = {str(p.device) for p in model.parameters()}

    assert dtypes == {"torch.bfloat16"}
    assert devices == {"cuda:0"}
    assert model.training is False

    assert model.config.vocab_size == 128256
    assert model.config._attn_implementation == "sdpa"

    result = {
        "parameters": parameters,
        "parameter_memory_gib": parameter_bytes / GIB,
        "dtypes": sorted(dtypes),
        "devices": sorted(devices),
        "vocab_size": model.config.vocab_size,
        "attention_implementation": (
            model.config._attn_implementation
        ),
    }

    print(f"\n===== {role.upper()} MODEL =====")

    for key, value in result.items():
        print(f"{key}: {value}")

    print(f"{role} validation: PASS")

    return result


def configure_generation(target, draft, gamma: int):
    """Configure greedy decoding and constant speculation."""

    if gamma < 1:
        raise ValueError("Gamma must be positive")

    for model in (target, draft):
        model.generation_config.do_sample = False
        model.generation_config.temperature = 1.0
        model.generation_config.top_p = 1.0

    draft.generation_config.num_assistant_tokens = gamma

    draft.generation_config.num_assistant_tokens_schedule = (
        "constant"
    )

    draft.generation_config.assistant_confidence_threshold = 0.0


def run_generation(
    target,
    tokenizer,
    inputs,
    max_new_tokens: int,
    assistant=None,
) -> dict:
    """Warm up and measure one generation method."""

    kwargs = {
        "do_sample": False,
        "temperature": 1.0,
        "top_p": 1.0,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    if assistant is not None:
        kwargs["assistant_model"] = assistant

    input_length = inputs["input_ids"].shape[1]

    # Warm-up: excluded from measurements.
    with torch.inference_mode():
        warmup = target.generate(
            **inputs,
            max_new_tokens=min(8, max_new_tokens),
            **kwargs,
        )

    torch.cuda.synchronize()
    del warmup

    torch.cuda.reset_peak_memory_stats(0)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()

    start_wall = time.perf_counter()
    start_event.record()

    with torch.inference_mode():
        output = target.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            **kwargs,
        )

    end_event.record()
    torch.cuda.synchronize()

    wall_time = time.perf_counter() - start_wall

    cuda_time = (
        start_event.elapsed_time(end_event) / 1000
    )

    generated = output[0, input_length:]
    num_tokens = generated.numel()

    assert num_tokens > 0

    memory = report_gpu_memory("AFTER GENERATION")

    return {
        "generated_tokens": num_tokens,
        "wall_time_seconds": wall_time,
        "cuda_event_seconds": cuda_time,
        "latency_ms_per_token": (
            wall_time / num_tokens * 1000
        ),
        "throughput_tokens_per_second": (
            num_tokens / wall_time
        ),
        "generated_token_ids": generated.tolist(),
        "generated_text": tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ),
        "gpu_memory": memory,
    }


def compare_results(ar: dict, sd: dict) -> dict:
    """Compare greedy outputs and preliminary performance."""

    ar_latency = ar["latency_ms_per_token"]
    sd_latency = sd["latency_ms_per_token"]

    same_tokens = (
        ar["generated_token_ids"]
        == sd["generated_token_ids"]
    )

    comparison = {
        "same_generated_tokens": same_tokens,
        "same_generated_text": (
            ar["generated_text"] == sd["generated_text"]
        ),
        "speedup": ar_latency / sd_latency,
        "latency_reduction_percent": (
            1 - sd_latency / ar_latency
        ) * 100,
    }

    if not same_tokens:
        ar_ids = ar["generated_token_ids"]
        sd_ids = sd["generated_token_ids"]

        comparison["first_mismatch"] = next(
            (
                i for i, (a, b) in enumerate(
                    zip(ar_ids, sd_ids)
                )
                if a != b
            ),
            min(len(ar_ids), len(sd_ids)),
        )

    return comparison


def parse_args():
    """Parse smoke-test arguments."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
    )

    parser.add_argument(
        "--gamma",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/setup"),
    )

    args = parser.parse_args()

    if args.gamma < 1:
        parser.error("--gamma must be positive")

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    return args


def main():

    args = parse_args()

    assert torch.cuda.is_available(), "CUDA unavailable"

    torch.cuda.set_device(0)

    assert torch.cuda.is_bf16_supported()

    print("===== SOFTWARE ENVIRONMENT =====")
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("CUDA runtime:", torch.version.cuda)

    print("\n===== GPU =====")
    print("GPU:", torch.cuda.get_device_name(0))

    config = load_model_config()

    torch.cuda.reset_peak_memory_stats(0)

    memory_before = report_gpu_memory("BEFORE LOADING")

    start = time.perf_counter()

    target, draft, tokenizer = load_model_pair(
        device="cuda:0",
        attn_implementation="sdpa",
    )

    torch.cuda.synchronize()

    loading_time = time.perf_counter() - start

    models = {}

    for role, model in [
        ("target", target),
        ("draft", draft),
    ]:
        models[role] = {
            "model_id": config[role]["model_id"],
            "revision": config[role]["revision"],
            **validate_model(model, role),
        }

    assert len(tokenizer) == target.config.vocab_size
    assert len(tokenizer) == draft.config.vocab_size

    memory_loaded = report_gpu_memory("MODELS LOADED")

    configure_generation(
        target,
        draft,
        args.gamma,
    )

    inputs = tokenizer(
        args.prompt,
        return_tensors="pt",
    ).to("cuda:0")

    print("\n===== AUTOREGRESSIVE GENERATION =====")

    ar = run_generation(
        target,
        tokenizer,
        inputs,
        args.max_new_tokens,
    )

    print(ar["generated_text"])

    print("\n===== SPECULATIVE DECODING =====")

    sd = run_generation(
        target,
        tokenizer,
        inputs,
        args.max_new_tokens,
        assistant=draft,
    )

    print(sd["generated_text"])

    comparison = compare_results(ar, sd)

    timestamp = datetime.now(timezone.utc)

    results = {
        "experiment": "model_pair_smoke_test",
        "experiment_type": "setup_diagnostic",
        "timestamp_utc": timestamp.isoformat(),

        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "compute_capability": list(
                torch.cuda.get_device_capability(0)
            ),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "hostname": os.uname().nodename,
        },

        "software": {
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
        },

        "models": models,

        "model_loading_seconds": loading_time,

        "memory_before_loading": memory_before,
        "memory_after_loading": memory_loaded,

        "generation_config": {
            "prompt": args.prompt,
            "input_tokens": inputs["input_ids"].shape[1],
            "batch_size": 1,
            "max_new_tokens": args.max_new_tokens,
            "gamma": args.gamma,
            "do_sample": False,
            "use_cache": True,
            "assistant_schedule": "constant",
            "assistant_confidence_threshold": 0.0,
        },

        "autoregressive": ar,
        "speculative_decoding": sd,
        "comparison": comparison,

        "limitations": [
            "Single prompt and single timed run per method",
            "AR measured before SD",
            "Both models resident during AR",
            "Acceptance rates not instrumented",
            "Component-level latency not instrumented",
            "Model initialization excluded from inference",
        ],
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = timestamp.strftime(
        "smoke_test_%Y%m%d_%H%M%S_%f.json"
    )

    output_path = args.output_dir / filename

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n===== PERFORMANCE SUMMARY =====")

    print(
        f"AR latency: "
        f"{ar['latency_ms_per_token']:.4f} ms/token"
    )

    print(
        f"SD latency: "
        f"{sd['latency_ms_per_token']:.4f} ms/token"
    )

    print(f"Speedup: {comparison['speedup']:.4f}x")

    print(
        "Latency reduction: "
        f"{comparison['latency_reduction_percent']:.2f}%"
    )

    print(
        "Exact token equivalence:",
        comparison["same_generated_tokens"],
    )

    print("Results saved:", output_path.resolve())

    if not comparison["same_generated_tokens"]:
        raise AssertionError(
            "Greedy output mismatch; inspect saved results"
        )

    print("\nEnd-to-end smoke test: PASS")


if __name__ == "__main__":
    main()
