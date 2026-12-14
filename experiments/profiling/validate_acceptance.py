"""Pretrained-model acceptance instrumentation validation.

Evidence ID: E11a

Diagnostic experiment only. Instrumented generation latency
must not be used as a clean performance benchmark.
"""

import hashlib
import json
import os
import socket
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
from src.metrics import get_gpu_memory

from experiments.baseline.validate_stochastic import (
    configure_sampling,
    make_config,
)


PROMPT = "The future of artificial intelligence is"

PROMPT_ID = "acceptance_validation_0001"

DEVICE = "cuda:0"

GAMMA = 4

SEEDS = [42, 123, 2026]

MAX_NEW_TOKENS = 64

OUTPUT_DIR = Path("results/profiling")

RUNNER_PATH = (
    "experiments/profiling/validate_acceptance.py"
)

GREEDY_REFERENCE = Path(
    "results/baseline/"
    "ar_validation_20261214_010727_006015.json"
)

STOCHASTIC_REFERENCE = Path(
    "results/baseline/"
    "stochastic_validation_20261214_052948_729344.json"
)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def make_greedy_config(max_new_tokens=64):

    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        seed=42,
    )


def run_case(
    sd,
    config,
    label,
    historical_ids,
):

    print(f"\n===== {label} =====")

    # Clean SD generation.
    clean = sd.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=config,
    )

    original_factory = (
        sd.model._get_candidate_generator
    )

    # Instrumented SD generation.
    with instrument_acceptance(
        target_model=sd.model,
        gamma=GAMMA,
        do_sample=config.do_sample,
    ) as recorder:

        instrumented = sd.generate(
            prompt=PROMPT,
            prompt_id=PROMPT_ID,
            config=config,
        )

    hooks_restored = (
        sd.model._get_candidate_generator
        == original_factory
    )

    assert hooks_restored

    recorder.validate_generation_length(
        instrumented.generated_tokens
    )

    statistics = recorder.to_dict()

    summary = statistics["summary"]

    clean_equivalence = (
        clean.generated_token_ids
        == instrumented.generated_token_ids
    )

    historical_equivalence = (
        instrumented.generated_token_ids
        == historical_ids
    )

    assert summary["total_emitted_tokens"] == (
        instrumented.generated_tokens
    )

    assert (
        0
        <= summary["accepted_tokens_lower_bound"]
        <= summary["accepted_tokens_upper_bound"]
        <= summary["total_proposed_tokens"]
    )

    if not config.do_sample:

        assert summary["acceptance_count_exact"]

    print(
        "Clean/instrumented token equivalence:",
        clean_equivalence,
    )

    print(
        "Historical token equivalence:",
        historical_equivalence,
    )

    print("Hook restoration: PASS")

    print(
        "Verification iterations:",
        summary["verification_iterations"],
    )

    print(
        "Total proposed tokens:",
        summary["total_proposed_tokens"],
    )

    print(
        "Total accepted tokens:",
        summary["total_accepted_tokens"],
    )

    print(
        "Accepted-token bounds:",
        summary["accepted_tokens_lower_bound"],
        summary["accepted_tokens_upper_bound"],
    )

    print(
        "Total unaccepted tokens:",
        summary["total_unaccepted_tokens"],
    )

    print(
        "Total emitted tokens:",
        summary["total_emitted_tokens"],
    )

    print(
        "Target-supplied tokens:",
        summary["total_target_supplied_tokens"],
    )

    print(
        "Acceptance rate:",
        summary["acceptance_rate"],
    )

    print(
        "Acceptance-rate bounds:",
        summary["acceptance_rate_lower_bound"],
        summary["acceptance_rate_upper_bound"],
    )

    print(
        "Effective tokens per iteration:",
        summary["effective_tokens_per_iteration"],
    )

    print(
        "Full acceptance rate:",
        summary["full_acceptance_rate"],
    )

    print(
        "Candidate lengths:",
        summary["candidate_lengths"],
    )

    print(
        "Accepted lengths:",
        summary["accepted_lengths"],
    )

    print(
        "Emitted lengths:",
        summary["emitted_lengths"],
    )

    print(
        "Confirmed boundary adjustments:",
        summary["confirmed_boundary_adjustments"],
    )

    print(
        "Ambiguous boundary iterations:",
        summary["ambiguous_boundary_iterations"],
    )

    return {
        "label": label,

        "generation_config": config.to_dict(),

        "clean_generation": clean.to_dict(),

        "instrumented_generation": (
            instrumented.to_dict()
        ),

        "clean_instrumented_token_equivalence": (
            clean_equivalence
        ),

        "historical_token_equivalence": (
            historical_equivalence
        ),

        "hooks_restored": hooks_restored,

        "acceptance_statistics": statistics,
    }


def main():

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()

    assert transformers.__version__ == "4.51.3"

    # Record execution provenance before running.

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
        "experiments/baseline/validate_stochastic.py",
    ]

    source_hashes = {
        name: sha256(name)
        for name in source_paths
    }

    print("===== EXPERIMENT ENVIRONMENT =====")

    print("Git commit:", git_commit)
    print("Hostname:", socket.gethostname())
    print("Slurm job:", os.environ.get("SLURM_JOB_ID"))
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)

    # Load historical reference outputs.

    greedy_reference = json.loads(
        GREEDY_REFERENCE.read_text()
    )

    greedy_ids = greedy_reference["results"][0][
        "generated_token_ids"
    ]

    stochastic_reference = json.loads(
        STOCHASTIC_REFERENCE.read_text()
    )

    stochastic_ids = {
        trial["seed"]: trial["speculative"][
            "generated_token_ids"
        ]
        for trial in stochastic_reference["trials"]
    }

    # Load the pinned pretrained models.

    print("\n===== MODEL LOADING =====")

    memory_before = get_gpu_memory(DEVICE)

    start = time.perf_counter()

    sd = SpeculativeGenerator.from_pretrained(
        device=DEVICE,
        attn_implementation="sdpa",
        gamma=GAMMA,
    )

    torch.cuda.synchronize()

    loading_seconds = time.perf_counter() - start

    ar = AutoregressiveGenerator(
        model=sd.model,
        tokenizer=sd.tokenizer,
        device=DEVICE,
    )

    memory_loaded = get_gpu_memory(DEVICE)

    print(
        f"Model loading time: {loading_seconds:.3f}s"
    )

    assert next(
        sd.model.parameters()
    ).dtype == torch.bfloat16

    assert next(
        sd.draft_model.parameters()
    ).dtype == torch.bfloat16

    # Greedy warm-up and diagnostic run.

    print("\n===== GREEDY WARM-UP =====")

    sd.warmup(
        prompt=PROMPT,
        config=make_greedy_config(8),
        iterations=2,
    )

    cases = []

    cases.append(
        run_case(
            sd=sd,
            config=make_greedy_config(),
            label="greedy_seed_42",
            historical_ids=greedy_ids,
        )
    )

    # Stochastic warm-up and diagnostic runs.

    configure_sampling(ar, sd)

    print("\n===== STOCHASTIC WARM-UP =====")

    sd.warmup(
        prompt=PROMPT,
        config=make_config(42, max_new_tokens=8),
        iterations=2,
    )

    for seed in SEEDS:

        cases.append(
            run_case(
                sd=sd,
                config=make_config(seed),
                label=f"stochastic_seed_{seed}",
                historical_ids=stochastic_ids[seed],
            )
        )

    # Preserve results before final correctness assertions.

    artifact = {
        "experiment_id": "E11a_ACCEPTANCE_VALIDATION",

        "experiment_type": (
            "pretrained_acceptance_diagnostic"
        ),

        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "experiment_runner": RUNNER_PATH,

        "git_commit": git_commit,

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

        "batch_size": 1,

        "attention_implementation": "sdpa",

        "prompt": PROMPT,

        "prompt_id": PROMPT_ID,

        "gamma": GAMMA,

        "seeds": SEEDS,

        "max_new_tokens": MAX_NEW_TOKENS,

        "model_loading_seconds": loading_seconds,

        "memory_before_loading": (
            memory_before.to_dict()
        ),

        "memory_after_loading": (
            memory_loaded.to_dict()
        ),

        "reference_artifacts": {
            str(GREEDY_REFERENCE): (
                sha256(GREEDY_REFERENCE)
            ),

            str(STOCHASTIC_REFERENCE): (
                sha256(STOCHASTIC_REFERENCE)
            ),
        },

        "cases": cases,

        "limitations": [
            "Single prompt",
            "Single configured gamma",
            "One diagnostic generation per case",
            "Instrumentation introduces synchronization overhead",
            "Instrumented latency is not a clean benchmark",
            "Stochastic terminal ambiguity reported using bounds",
            "Distributional equivalence not tested",
            "Component-level latency not measured",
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
        f"acceptance_validation_{stamp}.json"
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

    # Final validation.

    assert all(
        case["clean_instrumented_token_equivalence"]
        for case in cases
    ), "Instrumentation changed generated tokens"

    assert cases[0]["historical_token_equivalence"], (
        "Greedy output differs from target AR reference"
    )

    assert all(
        case["hooks_restored"]
        for case in cases
    )

    print("\n===== FINAL RESULT =====")

    print("Greedy target equivalence: PASS")

    print("Clean/instrumented equivalence: PASS")

    print("Acceptance accounting: PASS")

    print("Hook restoration: PASS")

    print(
        "Historical stochastic trajectory matches:",
        sum(
            c["historical_token_equivalence"]
            for c in cases[1:]
        ),
        "/ 3",
    )

    print("GPU acceptance validation: PASS")


if __name__ == "__main__":
    main()
