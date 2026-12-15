"""E18: Fresh matched A/B/C/D optimization evaluation."""

import gc
import json
import os
import socket
import subprocess

from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import torch

from src.config import PROJECT_ROOT
from src.primary_inference import load_primary_ar_generator
from src.reference_workload import load_reference_workload
from src.speculative import SpeculativeGenerator

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    seal_record,
)

from src.graph_candidate_generator import (
    CACHE_BUCKETS,
    GraphDecoderPool,
    use_graph_candidates,
    profile_graph_components,
)

from experiments.distillation import evaluate_distillation as e15

from experiments.distillation.evaluate_kd_variants import (
    load_variant,
)

from experiments.baseline.benchmark_primary import (
    load_references,
)

from experiments.profiling.profile_components import (
    select_workload,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/optimization/e18"

GAMMA = 4

CONDITIONS = {
    "A": ("A", False),
    "B": ("B1", False),
    "C": ("A", True),
    "D": ("B1", True),
}

# Keep corresponding weights resident while switching
# execution modes. Alternate both draft and mode order.

ORDERS = [
    ["A", "C", "D", "B"],
    ["B", "D", "C", "A"],
    ["C", "A", "B", "D"],
]

EXPECTED_E17_SHA = (
    "686551ef8fcf23514f5f4f74e28ab1724"
    "28265653c25f314253be4640a740394"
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


def run_block(
    sd,
    pool,
    condition,
    repetition,
    protocol,
    selected,
    references,
    signature_hash,
    execution,
):

    rows = []

    def graph_profiler(
        target_model,
        draft_model,
        gamma,
        do_sample=False,
        profile_attention=False,
    ):

        assert not do_sample
        assert not profile_attention

        return profile_graph_components(
            target_model,
            draft_model,
            pool,
            gamma,
        )

    with ExitStack() as stack:

        if pool is not None:

            stack.enter_context(
                use_graph_candidates(
                    sd.model,
                    sd.draft_model,
                    pool,
                )
            )

            stack.enter_context(
                patch.object(
                    e15,
                    "profile_components",
                    new=graph_profiler,
                )
            )

        sd.warmup(
            "The future of artificial intelligence is",
            config=replace(
                protocol.generation,
                max_new_tokens=8,
            ),
            iterations=2,
        )

        # Reverse prompt order in the second repetition.

        items = (
            list(reversed(selected))
            if repetition == 2
            else selected
        )

        for i, item in enumerate(items, 1):

            pid = item["identity"]["prompt_id"]

            row = e15.collect_trial(
                sd=sd,
                item=item,
                reference=references[pid],
                protocol=protocol,
                condition=condition,
                repetition=repetition,
                signature_hash=signature_hash,
                execution=execution,
            )

            row["optimized_execution"] = pool is not None

            row["graph_decode_calls"] = (
                row["profile"]["components"]
                .get("draft_graph_replay", {})
                .get("calls", 0)
            )

            row = seal_record(row)

            rows.append(row)

            print(json.dumps({
                "condition": condition,
                "repetition": repetition,
                "progress": f"{i}/{len(items)}",
                "prompt_id": pid,
                "latency_ms": row["clean"][
                    "latency_ms_per_token"
                ],
                "reference_match":
                    row["clean_reference_match"],
                "clean_profile_match":
                    row["profile_clean_match"],
                "graph_calls":
                    row["graph_decode_calls"],
            }), flush=True)

    return rows


def calculate_factorial(rows):

    latency = {}

    for condition in CONDITIONS:

        group = [
            row["clean"] for row in rows
            if row["condition"] == condition
        ]

        pooled = (
            1000
            * sum(x["wall_time_seconds"] for x in group)
            / sum(x["generated_tokens"] for x in group)
        )

        mean = (
            sum(x["latency_ms_per_token"] for x in group)
            / len(group)
        )

        latency[condition] = {
            "pooled": pooled,
            "mean": mean,
        }

    effects = {}

    for metric in ["pooled", "mean"]:

        a, b, c, d = (
            latency[x][metric]
            for x in ["A", "B", "C", "D"]
        )

        effects[metric] = {
            "A_ms_per_token": a,
            "B_ms_per_token": b,
            "C_ms_per_token": c,
            "D_ms_per_token": d,

            "distillation_speedup": a / b,

            "optimization_speedup": a / c,

            "optimization_after_KD_speedup": b / d,

            "KD_after_optimization_speedup": c / d,

            "combined_speedup": a / d,

            "combined_latency_reduction_percent":
                100 * (1 - d / a),

            "optimization_saving_original": a - c,

            "optimization_saving_distilled": b - d,

            "additive_interaction_ms_per_token":
                (b - d) - (a - c),

            "multiplicative_interaction_ratio":
                (b * c) / (a * d),
        }

    return effects


@torch.inference_mode()
def main():

    assert not git("status", "--porcelain")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    artifact_path = OUTPUT / "matched_optimization.json"

    assert not artifact_path.exists()

    historical = (
        ROOT / "results/optimization/e17"
        / "graph_integration.json"
    )

    assert file_sha256(historical) == EXPECTED_E17_SHA

    selection_path = ROOT / "docs/final_draft_selection.json"

    selection = json.loads(selection_path.read_text())

    assert selection["selected_model"] == "B1"

    assert file_sha256(
        ROOT / selection["model_path"]
        / "model.safetensors"
    ) == selection["model_weights_sha256"]

    ar, protocol = load_primary_ar_generator()

    workload = load_reference_workload(protocol)

    references = load_references(workload, protocol)

    selected = select_workload(workload, references)

    assert len(selected) == 30

    required = [
        item["identity"]["input_tokens"]
        + protocol.generation.max_new_tokens
        for item in workload
    ]

    signature = {
        "experiment_id": "E18",
        "protocol": protocol.to_dict(),
        "conditions": CONDITIONS,
        "orders": ORDERS,
        "gamma": GAMMA,
        "cache_buckets": CACHE_BUCKETS,
        "prompt_ids": [
            x["identity"]["prompt_id"]
            for x in selected
        ],
        "selected_draft_manifest_sha256":
            file_sha256(selection_path),
        "E17_sha256": EXPECTED_E17_SHA,
        "source_sha256": {
            name: file_sha256(ROOT / name)
            for name in [
                "experiments/optimization/evaluate_matched_optimization.py",
                "src/graph_candidate_generator.py",
                "src/cuda_graph_decoder.py",
                "src/component_profiler.py",
                "experiments/distillation/evaluate_distillation.py",
                "experiments/optimization/cuda_graph_feasibility.py",
            ]
        },
        "software": {
            "torch": str(torch.__version__),
            "transformers":
                __import__("transformers").__version__,
            "cuda": torch.version.cuda,
        },
    }

    signature_hash = json_sha256(signature)

    execution = {
        "git_commit": git("rev-parse", "HEAD"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(0),
    }

    results = []
    initialization = []

    draft = None
    sd = None
    resident = None

    print("===== E18 MATCHED OPTIMIZATION =====")
    print("Signature:", signature_hash)
    print("Expected generations: 720")

    for repetition, order in enumerate(ORDERS, 1):

        for condition in order:

            draft_name, optimized = CONDITIONS[condition]

            print(
                f"\n===== {condition} REP {repetition} =====",
                flush=True,
            )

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
                    gamma=GAMMA,
                )

                resident = draft_name

            pool = None

            if optimized:

                pool = GraphDecoderPool(draft)

                pool.initialize(required)

            rows = run_block(
                sd,
                pool,
                condition,
                repetition,
                protocol,
                selected,
                references,
                signature_hash,
                execution,
            )

            if pool is not None:

                initialization.append({
                    "condition": condition,
                    "repetition": repetition,
                    "buckets": pool.snapshot(),
                })

            # Preserve each completed block separately.

            block_path = OUTPUT / (
                f"{condition}_rep{repetition}.json"
            )

            atomic_write_json(
                block_path,
                {
                    "signature_sha256": signature_hash,
                    "condition": condition,
                    "repetition": repetition,
                    "trials": rows,
                    "graph_initialization": (
                        initialization[-1]
                        if optimized else None
                    ),
                },
            )

            results.extend(rows)

            # Do not retain graph-private memory
            # during baseline measurements.

            del pool
            release_memory()

    assert len(results) == 360

    summaries = {}

    for condition in CONDITIONS:

        group = [
            row for row in results
            if row["condition"] == condition
        ]

        assert len(group) == 90

        summaries[condition] = (
            e15.summarize_condition(group)
        )

    # A common-correct prompt must match the target
    # under every condition and every repetition.

    common_correct_ids = []

    for item in selected:

        pid = item["identity"]["prompt_id"]

        group = [
            row for row in results
            if row["identity"]["prompt_id"] == pid
        ]

        assert len(group) == 12

        if all(
            row["clean_reference_match"]
            and row["profile_reference_match"]
            for row in group
        ):

            common_correct_ids.append(pid)

    common_correct_rows = [
        row for row in results
        if row["identity"]["prompt_id"]
        in common_correct_ids
    ]

    agreement = {
        condition: {
            "reference_matches": sum(
                row["clean_reference_match"]
                for row in results
                if row["condition"] == condition
            ),

            "clean_profile_matches": sum(
                row["profile_clean_match"]
                for row in results
                if row["condition"] == condition
            ),

            "graph_decode_calls": sum(
                row["graph_decode_calls"]
                for row in results
                if row["condition"] == condition
            ),
        }
        for condition in CONDITIONS
    }

    effects = calculate_factorial(results)

    common_effects = (
        calculate_factorial(common_correct_rows)
        if common_correct_rows else None
    )

    consistent = all(
        row["profile_clean_match"]
        for row in results
    )

    graph_active = all(
        agreement[c]["graph_decode_calls"] > 0
        for c in ["C", "D"]
    )

    artifact = {
        "experiment_id": "E18",

        "status": (
            "completed"
            if consistent and graph_active
            else "diagnostic_failure"
        ),

        "signature": signature,

        "signature_sha256": signature_hash,

        "execution": execution,

        "completed_trials": len(results),

        "completed_generations": 2 * len(results),

        "summary": summaries,

        "agreement": agreement,

        "factorial_effects": effects,

        "common_correct_prompt_ids":
            common_correct_ids,

        "common_correct_factorial_effects":
            common_effects,

        "graph_initialization": initialization,

        "trials": results,
    }

    atomic_write_json(artifact_path, artifact)

    print("\n===== E18 OVERALL RESULTS =====")

    for condition, entries in summaries.items():

        print(condition)

        print(json.dumps(
            next(
                row for row in entries
                if row["dataset"] == "overall"
            ),
            indent=2,
        ))

    print("\n===== FACTORIAL EFFECTS =====")
    print(json.dumps(effects, indent=2))

    print("\n===== AGREEMENT =====")
    print(json.dumps(agreement, indent=2))

    print(
        "Common-correct prompts:",
        len(common_correct_ids),
        "/ 30",
    )

    print("\n===== COMMON-CORRECT EFFECTS =====")
    print(json.dumps(common_effects, indent=2))

    print("Artifact:", artifact_path)

    print(
        "Artifact SHA256:",
        file_sha256(artifact_path),
    )

    print("E18 status:", artifact["status"])

    if not consistent or not graph_active:

        raise RuntimeError(
            "E18 diagnostic failure; evidence preserved"
        )


if __name__ == "__main__":
    main()
