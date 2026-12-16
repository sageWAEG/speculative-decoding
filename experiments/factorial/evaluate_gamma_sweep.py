"""E21: Matched factorial speculation-length sensitivity."""

import gc
import json
import os
import random
import socket
import subprocess

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

from src.config import PROJECT_ROOT

from src.primary_inference import (
    load_primary_ar_generator,
)

from src.reference_workload import (
    load_reference_workload,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    verify_record_checksum,
)

from src.speculative import SpeculativeGenerator

from src.graph_candidate_generator import (
    GraphDecoderPool,
    CACHE_BUCKETS,
)

from experiments.baseline.benchmark_primary import (
    load_references,
)

from experiments.distillation.evaluate_kd_variants import (
    load_variant,
)

from experiments.profiling.profile_components import (
    select_workload,
)

from experiments.distillation import (
    evaluate_distillation as e15,
)

from experiments.optimization import (
    evaluate_matched_optimization as e18,
)

from experiments.factorial.evaluate_full_factorial import (
    verify_frozen_implementation,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/factorial/e21"

BLOCKS = OUTPUT / "blocks"

GAMMAS = [1, 2, 4, 6, 8]

CONDITIONS = {
    "A": ("A", False),
    "B": ("B1", False),
    "C": ("A", True),
    "D": ("B1", True),
}

ORDERS = [
    ["A", "C", "D", "B"],
    ["B", "D", "C", "A"],
    ["C", "A", "B", "D"],
]

DATASETS = [
    "cnn_dailymail",
    "gsm8k",
    "humaneval",
]

SEED = 42

REPETITIONS = 3

EXPECTED_TRIALS = 5400

E20_PATH = (
    ROOT / "results/factorial/e20"
    / "full_factorial.json"
)

E20_SHA = (
    "9f9ba9b902495436d2525a518dd78bd7"
    "f32aaa03aa12d44995c680dddd822619"
)


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def release_memory():

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


def select_gamma_workload(workload, references):

    focused = select_workload(
        workload,
        references,
    )

    focused_ids = {
        item["identity"]["prompt_id"]
        for item in focused
    }

    rng = random.Random(SEED)

    selected = []

    for dataset in DATASETS:

        rows = [
            item for item in workload

            if item["identity"]["dataset"]
            == dataset
        ]

        rows.sort(
            key=lambda item: (
                item["identity"]["input_tokens"],
                item["identity"]["source_index"],
            )
        )

        assert len(rows) == 100

        for stratum in range(5):

            group = rows[
                stratum * 20:
                (stratum + 1) * 20
            ]

            retained = [
                item for item in group

                if item["identity"]["prompt_id"]
                in focused_ids
            ]

            remaining = [
                item for item in group

                if item["identity"]["prompt_id"]
                not in focused_ids
            ]

            assert len(retained) == 2

            chosen = retained + rng.sample(
                remaining, 4
            )

            for item in chosen:

                selected.append({
                    **item,

                    "input_length_stratum":
                        stratum + 1,

                    "previously_focused": (
                        item["identity"]["prompt_id"]
                        in focused_ids
                    ),
                })

    assert len(selected) == 90

    assert len({
        item["identity"]["prompt_id"]
        for item in selected
    }) == 90

    assert sum(
        item["previously_focused"]
        for item in selected
    ) == 30

    rng.shuffle(selected)

    return selected


def gamma_order(repetition):

    # Identical gamma order for every condition
    # within each repetition.

    values = list(GAMMAS)

    random.Random(
        SEED + repetition
    ).shuffle(values)

    return values


def block_path(condition, gamma, repetition):

    return BLOCKS / (
        f"{condition}_g{gamma}_r{repetition}.json"
    )


def load_completed_block(
    path,
    signature_hash,
    condition,
    gamma,
    repetition,
    expected_ids,
):

    data = json.loads(path.read_text())

    assert data["signature_sha256"] == signature_hash

    assert data["condition"] == condition

    assert data["gamma"] == gamma

    assert data["repetition"] == repetition

    rows = data["trials"]

    assert len(rows) == 90

    actual_ids = set()

    for row in rows:

        verify_record_checksum(row)

        assert row["condition"] == condition

        assert row["gamma"] == gamma

        assert row["repetition"] == repetition

        assert (
            row["experiment_signature_sha256"]
            == signature_hash
        )

        assert row["clean"]["gamma"] == gamma

        assert (
            row["profiled_generation"]["gamma"]
            == gamma
        )

        assert row["profile"]["gamma"] == gamma

        actual_ids.add(
            row["identity"]["prompt_id"]
        )

    assert actual_ids == expected_ids

    return data


def summarize_sweep(rows):

    summaries = {}

    for gamma in GAMMAS:

        gamma_rows = [
            row for row in rows
            if row["gamma"] == gamma
        ]

        summaries[str(gamma)] = {
            "factorial_effects":
                e18.calculate_factorial(gamma_rows),

            "conditions": {},
        }

        for condition in CONDITIONS:

            group = [
                row for row in gamma_rows

                if row["condition"] == condition
            ]

            assert len(group) == 270

            summaries[str(gamma)]["conditions"][
                condition
            ] = e15.summarize_condition(group)

    return summaries


def overall_entry(summaries, gamma, condition):

    return next(
        row for row in summaries[str(gamma)][
            "conditions"
        ][condition]

        if row["dataset"] == "overall"
    )


def optimal_gamma_summary(summaries):

    output = {}

    for condition in CONDITIONS:

        curve = []

        for gamma in GAMMAS:

            row = overall_entry(
                summaries,
                gamma,
                condition,
            )

            curve.append({
                "gamma": gamma,

                "pooled_ms_per_token":
                    row["pooled_clean_wall_ms_per_token"],

                "mean_ms_per_token":
                    row["clean_mean_ms_per_token"],

                "acceptance_rate":
                    row["acceptance_rate"],

                "effective_progress":
                    row["effective_tokens_per_iteration"],

                "reference_matches":
                    row["clean_reference_matches"],

                "component_cuda_ms_per_token":
                    row["component_cuda_ms_per_token"],

                "stage_cuda_fraction":
                    row["stage_cuda_fraction"],
            })

        best_pooled = min(
            curve,

            key=lambda row:
                row["pooled_ms_per_token"],
        )

        best_mean = min(
            curve,

            key=lambda row:
                row["mean_ms_per_token"],
        )

        output[condition] = {
            "curve": curve,

            "best_pooled_gamma":
                best_pooled["gamma"],

            "best_pooled_ms_per_token":
                best_pooled["pooled_ms_per_token"],

            "best_mean_gamma":
                best_mean["gamma"],

            "best_mean_ms_per_token":
                best_mean["mean_ms_per_token"],
        }

    return output


@torch.inference_mode()
def main():

    assert not git("status", "--porcelain")

    assert file_sha256(E20_PATH) == E20_SHA

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    BLOCKS.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_path = OUTPUT / "gamma_sweep.json"

    assert not artifact_path.exists()

    manifest, selection = (
        verify_frozen_implementation()
    )

    ar, protocol = load_primary_ar_generator()

    assert not protocol.generation.do_sample

    workload = load_reference_workload(protocol)

    references = load_references(
        workload,
        protocol,
    )

    selected = select_gamma_workload(
        workload,
        references,
    )

    expected_ids = {
        item["identity"]["prompt_id"]
        for item in selected
    }

    required = [
        item["identity"]["input_tokens"]
        + protocol.generation.max_new_tokens

        for item in workload
    ]

    signature = {
        "experiment_id": "E21",

        "protocol": protocol.to_dict(),

        "conditions": CONDITIONS,

        "condition_orders": ORDERS,

        "gammas": GAMMAS,

        "gamma_orders": [
            gamma_order(r)
            for r in range(1, 4)
        ],

        "repetitions": REPETITIONS,

        "seed": SEED,

        "cache_buckets": CACHE_BUCKETS,

        "workload": [
            {
                **item["identity"],

                "input_length_stratum":
                    item["input_length_stratum"],

                "previously_focused":
                    item["previously_focused"],
            }

            for item in selected
        ],

        "E20_sha256": E20_SHA,

        "optimization_manifest_sha256":
            file_sha256(
                ROOT / "docs/optimization_manifest.json"
            ),

        "draft_selection_sha256":
            file_sha256(
                ROOT / "docs/final_draft_selection.json"
            ),

        "draft_weights_sha256":
            selection["model_weights_sha256"],

        "source_sha256": {
            **manifest["implementation_sha256"],

            **{
                name: file_sha256(ROOT / name)

                for name in [
                    "experiments/factorial/evaluate_gamma_sweep.py",
                    "experiments/factorial/evaluate_full_factorial.py",
                    "experiments/optimization/evaluate_matched_optimization.py",
                    "experiments/distillation/evaluate_distillation.py",
                    "experiments/distillation/evaluate_kd_variants.py",
                    "experiments/profiling/profile_components.py",
                ]
            },
        },

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                __import__("transformers").__version__,

            "cuda": torch.version.cuda,
        },
    }

    signature_hash = json_sha256(signature)

    signature_path = OUTPUT / "signature.json"

    if signature_path.exists():

        existing = json.loads(
            signature_path.read_text()
        )

        assert (
            json_sha256(existing)
            == signature_hash
        )

    else:

        atomic_write_json(
            signature_path,
            signature,
        )

    execution = {
        "git_commit":
            git("rev-parse", "HEAD"),

        "hostname":
            socket.gethostname(),

        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),

        "gpu":
            torch.cuda.get_device_name(0),
    }

    results = []

    initialization = []

    executions = {}

    draft = None

    sd = None

    resident = None

    print("===== E21 GAMMA SWEEP =====")

    print("Signature:", signature_hash)

    print("Prompts:", len(selected))

    print("Expected trials:", EXPECTED_TRIALS)

    print("Expected generations:", 2 * EXPECTED_TRIALS)

    for repetition, order in enumerate(ORDERS, 1):

        for condition in order:

            draft_name, optimized = CONDITIONS[
                condition
            ]

            pool = None

            missing_gammas = [
                gamma

                for gamma in gamma_order(repetition)

                if not block_path(
                    condition,
                    gamma,
                    repetition,
                ).exists()
            ]

            if missing_gammas:

                if resident != draft_name:

                    del sd
                    del draft

                    release_memory()

                    draft = load_variant(
                        draft_name,
                        protocol,
                    )

                    sd = SpeculativeGenerator(
                        target_model=ar.model,

                        draft_model=draft,

                        tokenizer=ar.tokenizer,

                        device=protocol.device,

                        gamma=4,
                    )

                    resident = draft_name

                if optimized:

                    pool = GraphDecoderPool(draft)

                    pool.initialize(required)

                    initialization.append({
                        "condition": condition,

                        "repetition": repetition,

                        "execution": execution,

                        "buckets": pool.snapshot(),
                    })

            for gamma in gamma_order(repetition):

                path = block_path(
                    condition,
                    gamma,
                    repetition,
                )

                print(
                    f"\n===== {condition} "
                    f"GAMMA {gamma} "
                    f"REP {repetition} =====",
                    flush=True,
                )

                if path.exists():

                    block = load_completed_block(
                        path,
                        signature_hash,
                        condition,
                        gamma,
                        repetition,
                        expected_ids,
                    )

                    rows = block["trials"]

                    print(
                        "Reusing completed block:",
                        path.name,
                        flush=True,
                    )

                else:

                    sd.set_gamma(gamma)

                    assert sd.gamma == gamma

                    assert (
                        sd.draft_model.generation_config
                        .num_assistant_tokens == gamma
                    )

                    # E15 and E18 originally use gamma 4.
                    # Temporarily synchronize the actual
                    # generation and profiling metadata.

                    with patch.object(e15, "GAMMA", gamma):

                        with patch.object(
                            e18, "GAMMA", gamma
                        ):

                            rows = e18.run_block(
                                sd=sd,

                                pool=pool,

                                condition=condition,

                                repetition=repetition,

                                protocol=protocol,

                                selected=selected,

                                references=references,

                                signature_hash=signature_hash,

                                execution=execution,
                            )

                    assert len(rows) == 90

                    for row in rows:

                        assert row["gamma"] == gamma

                        assert row["clean"]["gamma"] == gamma

                        assert (
                            row["profiled_generation"]["gamma"]
                            == gamma
                        )

                        assert row["profile"]["gamma"] == gamma

                    block = {
                        "signature_sha256": signature_hash,

                        "condition": condition,

                        "gamma": gamma,

                        "repetition": repetition,

                        "execution": execution,

                        "graph_pool": (
                            pool.snapshot()
                            if pool is not None
                            else None
                        ),

                        "trials": rows,
                    }

                    atomic_write_json(
                        path,
                        block,
                    )

                key = (
                    block["execution"]["hostname"],
                    block["execution"]["slurm_job_id"],
                )

                executions[str(key)] = block["execution"]

                results.extend(rows)

                print(
                    "Completed trials:",
                    len(results),
                    "/",
                    EXPECTED_TRIALS,
                    flush=True,
                )

            del pool

            release_memory()

    assert len(results) == EXPECTED_TRIALS

    assert len({
        (
            row["identity"]["prompt_id"],
            row["condition"],
            row["gamma"],
            row["repetition"],
        )

        for row in results
    }) == EXPECTED_TRIALS

    summaries = summarize_sweep(results)

    optimal = optimal_gamma_summary(summaries)

    agreement = {}

    for condition in CONDITIONS:

        agreement[condition] = {}

        for gamma in GAMMAS:

            group = [
                row for row in results

                if row["condition"] == condition

                and row["gamma"] == gamma
            ]

            agreement[condition][str(gamma)] = {
                "trials": len(group),

                "clean_reference_matches": sum(
                    row["clean_reference_match"]
                    for row in group
                ),

                "profile_reference_matches": sum(
                    row["profile_reference_match"]
                    for row in group
                ),

                "clean_profile_matches": sum(
                    row["profile_clean_match"]
                    for row in group
                ),

                "graph_decode_calls": sum(
                    row["graph_decode_calls"]
                    for row in group
                ),
            }

    # Gamma 1 can legitimately use zero graph replays:
    # the sole proposed token may come from eager
    # prefill or eager multi-token catch-up.

    graph_active = all(
        agreement[c][str(gamma)]["graph_decode_calls"] > 0

        for c in ["C", "D"]

        for gamma in [2, 4, 6, 8]
    )

    baseline_graph_free = all(
        agreement[c][str(gamma)]["graph_decode_calls"] == 0

        for c in ["A", "B"]

        for gamma in GAMMAS
    )

    consistent = all(
        row["profile_clean_match"]
        for row in results
    )

    passed = (
        graph_active

        and baseline_graph_free

        and consistent
    )

    artifact = {
        "experiment_id": "E21",

        "status": (
            "completed"
            if passed
            else "diagnostic_failure"
        ),

        "signature": signature,

        "signature_sha256": signature_hash,

        "executions": list(executions.values()),

        "single_allocation": len(executions) == 1,

        "completed_trials": len(results),

        "completed_generations": 2 * len(results),

        "summary": summaries,

        "optimal_gamma": optimal,

        "agreement": agreement,

        "graph_initialization": initialization,

        "trials": results,
    }

    atomic_write_json(
        artifact_path,
        artifact,
    )

    print("\n===== E21 LATENCY CURVES =====")

    for condition in CONDITIONS:

        print(f"\nCondition {condition}")

        for row in optimal[condition]["curve"]:

            print(json.dumps(row))

    print("\n===== E21 OPTIMAL GAMMA =====")

    print(json.dumps({
        condition: {
            key: value

            for key, value in entry.items()

            if key != "curve"
        }

        for condition, entry in optimal.items()

    }, indent=2))

    print("\n===== E21 FACTORIAL EFFECTS =====")

    print(json.dumps({
        gamma: entry["factorial_effects"]

        for gamma, entry in summaries.items()

    }, indent=2))

    print("\n===== E21 AGREEMENT =====")

    print(json.dumps(
        agreement,
        indent=2,
    ))

    print(
        "\nSingle GPU allocation:",
        len(executions) == 1,
    )

    print("Artifact:", artifact_path)

    print(
        "Artifact SHA256:",
        file_sha256(artifact_path),
    )

    print("E21 status:", artifact["status"])

    if not passed:

        raise RuntimeError(
            "E21 diagnostic failure; evidence preserved"
        )


if __name__ == "__main__":
    main()
