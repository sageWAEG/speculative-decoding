"""E16b: Persistent graph decoder rollback and reuse."""

import gc
import json
import os
import socket
import subprocess

from pathlib import Path

import torch

from src.config import PROJECT_ROOT

from src.inference_protocol import (
    load_inference_protocol,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
)

from src.cuda_graph_decoder import (
    ReusableStaticGraphDecoder,
)

from experiments.distillation.evaluate_kd_variants import (
    load_variant,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/optimization/e16b"

CAPACITY = 512

PREFIX_LENGTH = 128

SEED = 42

CONDITIONS = ["A", "B1"]

DEVICE = torch.device("cuda:0")


def compare(reference, actual):

    reference = reference.detach().float()
    actual = actual.detach().float()

    assert reference.shape == actual.shape

    assert torch.isfinite(reference).all()
    assert torch.isfinite(actual).all()

    difference = (
        reference - actual
    ).abs()

    return {
        "argmax_match": bool(torch.equal(
            reference.argmax(dim=-1),
            actual.argmax(dim=-1),
        )),

        "logits_exact_match": bool(
            torch.equal(reference, actual)
        ),

        "maximum_absolute_logit_difference":
            float(difference.max().item()),

        "mean_absolute_logit_difference":
            float(difference.mean().item()),
    }


def make_tokens(model):

    rng = torch.Generator(device="cpu")
    rng.manual_seed(SEED)

    tokens = torch.randint(
        0,
        model.config.vocab_size - 256,
        (1, PREFIX_LENGTH + 32),
        generator=rng,
        dtype=torch.long,
    ).to(DEVICE)

    return {
        "prefix":
            tokens[:, :PREFIX_LENGTH].contiguous(),

        "proposals":
            tokens[
                :, PREFIX_LENGTH:PREFIX_LENGTH + 4
            ].contiguous(),

        "replacement":
            tokens[
                :, PREFIX_LENGTH + 4:PREFIX_LENGTH + 8
            ].contiguous(),

        "second_prefix":
            tokens[:, 16:112].contiguous(),

        "second_continuation":
            tokens[
                :, PREFIX_LENGTH + 8:PREFIX_LENGTH + 12
            ].contiguous(),
    }


def process_single_tokens(
    decoder,
    tokens,
    use_graph,
):

    outputs = []

    for i in range(tokens.shape[1]):

        token = tokens[:, i:i + 1]

        if use_graph:

            logits = decoder.decode(token)

        else:

            logits = decoder.append_eager(token)

        # Graph outputs are overwritten on replay.
        outputs.append(logits.detach().clone())

    return torch.cat(outputs, dim=1)


def run_condition(condition, protocol):

    model = load_variant(
        condition,
        protocol,
    )

    tokens = make_tokens(model)

    optimized = ReusableStaticGraphDecoder(
        model=model,
        capacity=CAPACITY,
    )

    reference = ReusableStaticGraphDecoder(
        model=model,
        capacity=CAPACITY,
    )

    optimized.capture()

    initial_addresses = optimized.cache_addresses()

    initial_graph_id = id(optimized.engine.graph)

    trials = []

    # Cases R0-R4: every possible retained length
    # from a four-token speculative input block.

    for retained in range(5):

        optimized.reset()
        reference.reset()

        optimized.prefill(tokens["prefix"])
        reference.prefill(tokens["prefix"])

        process_single_tokens(
            optimized,
            tokens["proposals"],
            use_graph=True,
        )

        optimized.rollback(
            PREFIX_LENGTH + retained
        )

        # The reference never processes rejected
        # entries, so its unused slots remain empty.

        if retained:

            process_single_tokens(
                reference,

                tokens["proposals"][:, :retained],

                use_graph=False,
            )

        expected = process_single_tokens(
            reference,
            tokens["replacement"],
            use_graph=False,
        )

        actual = process_single_tokens(
            optimized,
            tokens["replacement"],
            use_graph=True,
        )

        comparison = compare(
            expected,
            actual,
        )

        row = {
            "condition": condition,

            "case": f"R{retained}",

            "retained": retained,

            "discarded": 4 - retained,

            "logical_length":
                optimized.valid_length,

            "reference_length":
                reference.valid_length,

            "cache_addresses_preserved": (
                optimized.cache_addresses()
                == initial_addresses
            ),

            "graph_identity_preserved": (
                id(optimized.engine.graph)
                == initial_graph_id
            ),

            **comparison,
        }

        trials.append(row)

        print(json.dumps(row), flush=True)

    # R5: rollback followed by multi-token eager
    # catch-up and then graph replay.

    optimized.reset()
    reference.reset()

    optimized.prefill(tokens["prefix"])
    reference.prefill(tokens["prefix"])

    process_single_tokens(
        optimized,
        tokens["proposals"],
        use_graph=True,
    )

    optimized.rollback(PREFIX_LENGTH + 1)

    reference.append_eager(
        tokens["proposals"][:, :1]
    )

    expected_catchup = reference.append_eager(
        tokens["replacement"][:, :2],
        logits_to_keep=0,
    )

    actual_catchup = optimized.append_eager(
        tokens["replacement"][:, :2],
        logits_to_keep=0,
    )

    catchup_comparison = compare(
        expected_catchup,
        actual_catchup,
    )

    expected = process_single_tokens(
        reference,
        tokens["replacement"][:, 2:],
        use_graph=False,
    )

    actual = process_single_tokens(
        optimized,
        tokens["replacement"][:, 2:],
        use_graph=True,
    )

    row = {
        "condition": condition,

        "case": "R5",

        "description":
            "rollback_eager_catchup_graph_decode",

        "logical_length":
            optimized.valid_length,

        "reference_length":
            reference.valid_length,

        "cache_addresses_preserved": (
            optimized.cache_addresses()
            == initial_addresses
        ),

        "graph_identity_preserved": (
            id(optimized.engine.graph)
            == initial_graph_id
        ),

        "catchup_comparison":
            catchup_comparison,

        **compare(expected, actual),
    }

    trials.append(row)

    print(json.dumps(row), flush=True)

    # R6: reuse the same graph with a different
    # prompt and initial logical cache position.

    optimized.reset()
    reference.reset()

    optimized.prefill(
        tokens["second_prefix"]
    )

    reference.prefill(
        tokens["second_prefix"]
    )

    expected = process_single_tokens(
        reference,
        tokens["second_continuation"],
        use_graph=False,
    )

    actual = process_single_tokens(
        optimized,
        tokens["second_continuation"],
        use_graph=True,
    )

    row = {
        "condition": condition,

        "case": "R6",

        "description":
            "graph_reuse_different_request",

        "logical_length":
            optimized.valid_length,

        "reference_length":
            reference.valid_length,

        "cache_addresses_preserved": (
            optimized.cache_addresses()
            == initial_addresses
        ),

        "graph_identity_preserved": (
            id(optimized.engine.graph)
            == initial_graph_id
        ),

        **compare(expected, actual),
    }

    trials.append(row)

    print(json.dumps(row), flush=True)

    passed = all(
        row["argmax_match"]

        and row["cache_addresses_preserved"]

        and row["graph_identity_preserved"]

        and (
            row["logical_length"]
            == row["reference_length"]
        )

        and row.get(
            "catchup_comparison",
            {"argmax_match": True},
        )["argmax_match"]

        for row in trials
    )

    summary = {
        "condition": condition,

        "cases": len(trials),

        "passed": passed,

        "capture_count":
            optimized.capture_count,

        "capture_seconds":
            optimized.engine.capture_seconds,

        "warmup_seconds":
            optimized.engine.warmup_seconds,

        "cache_memory_bytes":
            optimized.cache_memory_bytes(),

        "statistics":
            optimized.statistics,

        "trials": trials,
    }

    assert optimized.capture_count == 1

    del optimized
    del reference
    del model

    gc.collect()
    torch.cuda.empty_cache()

    return summary


@torch.inference_mode()
def main():

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    assert "A100" in torch.cuda.get_device_name(0)

    assert not subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        text=True,
    ).strip()

    selection_path = (
        ROOT / "docs/final_draft_selection.json"
    )

    selection = json.loads(
        selection_path.read_text()
    )

    assert selection["selected_model"] == "B1"

    weights = (
        ROOT / selection["model_path"]
        / "model.safetensors"
    )

    assert (
        file_sha256(weights)
        == selection["model_weights_sha256"]
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT / "graph_decoder_correctness.json"
    )

    assert not output_path.exists()

    protocol = load_inference_protocol()

    results = []

    print("===== E16b GRAPH DECODER =====")

    for condition in CONDITIONS:

        print(
            "\n===== CONDITION",
            condition,
            "=====",
        )

        results.append(
            run_condition(
                condition,
                protocol,
            )
        )

    passed = all(
        row["passed"] for row in results
    )

    artifact = {
        "experiment_id": "E16b",

        "status": (
            "completed"
            if passed
            else "correctness_failed"
        ),

        "execution": {
            "git_commit":
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=ROOT,
                    text=True,
                ).strip(),

            "hostname": socket.gethostname(),

            "slurm_job_id":
                os.environ.get("SLURM_JOB_ID"),

            "gpu": torch.cuda.get_device_name(0),

            "torch": str(torch.__version__),
        },

        "configuration": {
            "capacity": CAPACITY,

            "prefix_length": PREFIX_LENGTH,

            "seed": SEED,

            "conditions": CONDITIONS,

            "reference": "static_eager",

            "target_model_loaded": False,
        },

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in [
                "src/cuda_graph_decoder.py",
                "experiments/optimization/test_graph_decoder.py",
                "experiments/optimization/cuda_graph_feasibility.py",
            ]
        },

        "selected_draft_manifest_sha256":
            file_sha256(selection_path),

        "total_cases": sum(
            row["cases"]
            for row in results
        ),

        "all_cases_passed": passed,

        "results": results,
    }

    atomic_write_json(
        output_path,
        artifact,
    )

    print("\n===== E16b SUMMARY =====")

    for result in results:

        print(json.dumps({
            key: value

            for key, value in result.items()

            if key != "trials"
        }, indent=2))

    print("All cases passed:", passed)

    print("Artifact:", output_path)

    print(
        "Artifact SHA256:",
        file_sha256(output_path),
    )

    if not passed:

        raise RuntimeError(
            "Graph decoder correctness cases failed"
        )

    print("E16b graph decoder: COMPLETE")


if __name__ == "__main__":
    main()
