"""E24: Empirical speculative decoding cost-and-progress dataset."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.reference_store import file_sha256

from analysis.analyze_workload import (
    load_artifact,
    CONDITIONS,
    GAMMAS,
    capacity_bucket,
    input_group,
    output_group,
)

ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/factorial/analysis"

STAGES = [
    "candidate",
    "target_preparation",
    "target_forward",
    "post_forward",
]

NESTED = [
    "draft_forward",
    "draft_graph_replay",
]

E22_SHA = (
    "4133b2c5913a46c6a76a1072444a2acbf"
    "8700529d2d0d493c60c4b1bf8da554c"
)

E23_SHA = (
    "2c7384f86026be32b9c0d613824e63cb0"
    "ae49bf2e4ba687c4523a0582890fe3f"
)


def load_inputs():

    e21 = load_artifact("E21")

    workload_path = OUTPUT / "workload_analysis.json"

    correctness_path = OUTPUT / "correctness_analysis.json"

    assert file_sha256(workload_path) == E22_SHA
    assert file_sha256(correctness_path) == E23_SHA

    correctness = json.loads(
        correctness_path.read_text()
    )

    common_ids = set(
        correctness["E21"]["correctness_sets"]
        ["common_correct_prompt_ids"]
    )

    assert len(common_ids) == 87

    trials = pd.read_csv(
        OUTPUT / "factorial_trials.csv"
    )

    e20 = trials[
        trials["experiment"] == "E20"
    ]

    reference_lengths = (
        e20.groupby("prompt_id")
        ["reference_output_tokens"]
        .first()
        .to_dict()
    )

    assert len(reference_lengths) == 300

    return e21, common_ids, reference_lengths


def component_cost(components, names):

    return sum(
        components.get(name, {}).get(
            "cuda_stream_ms", 0.0
        )

        for name in names
    )


def extract_iteration_rows(row, metadata):

    profile = row["profile"]

    acceptance = profile["acceptance"]["iterations"]

    regions = defaultdict(
        lambda: defaultdict(
            lambda: {
                "calls": 0,
                "cuda_ms": 0.0,
                "wall_ms": 0.0,
            }
        )
    )

    for region in profile["regions"]:

        iteration = region["iteration"]

        name = region["name"]

        entry = regions[iteration][name]

        entry["calls"] += 1

        entry["cuda_ms"] += (
            region["cuda_stream_ms"]
        )

        entry["wall_ms"] += region["wall_ms"]

    shapes = {
        entry["iteration"]: entry

        for entry in profile["target_forward_shapes"]
    }

    count = profile["iterations"]

    assert len(acceptance) == count

    assert len(shapes) == count

    rows = []

    for iteration in acceptance:

        k = iteration["iteration"]

        assert iteration["gamma"] == metadata["gamma"]

        measured = regions[k]

        shape = shapes[k]["input_ids_shape"]

        query_tokens = (
            shape[-1]
            if shape is not None
            else None
        )

        proposed = iteration["proposed_tokens"]

        accepted = iteration["accepted_tokens"]

        emitted = iteration["emitted_tokens"]

        supplied = iteration["target_supplied_tokens"]

        assert accepted is not None
        assert supplied is not None

        assert 0 <= accepted <= proposed

        assert emitted == accepted + supplied

        assert supplied in (0, 1)

        assert (
            iteration["output_length"]
            - iteration["input_length"]
        ) == emitted

        entry = {
            **metadata,

            "iteration": k,

            "first_iteration": k == 1,

            "final_iteration": k == count,

            "context_tokens":
                iteration["input_length"],

            "context_after_iteration":
                iteration["output_length"],

            "generated_before_iteration": (
                iteration["input_length"]
                - metadata["input_tokens"]
            ),

            "remaining_output_budget": (
                64
                - (
                    iteration["input_length"]
                    - metadata["input_tokens"]
                )
            ),

            "target_query_tokens": query_tokens,

            "target_logits_to_keep":
                shapes[k]["logits_to_keep"],

            "proposed_tokens": proposed,

            "accepted_tokens": accepted,

            "emitted_tokens": emitted,

            "target_supplied_tokens": supplied,

            "rejected_tokens":
                proposed - accepted,

            "reported_matches":
                iteration["reported_matches"],

            "boundary_adjustment":
                iteration["boundary_adjustment"],

            "full_acceptance": (
                proposed > 0
                and proposed == accepted
            ),

            "short_candidate":
                proposed < metadata["gamma"],

            "zero_candidate":
                proposed == 0,
        }

        for name in STAGES + NESTED:

            stage = measured.get(name, {})

            entry[f"{name}_cuda_ms"] = (
                stage.get("cuda_ms", 0.0)
            )

            entry[f"{name}_wall_ms"] = (
                stage.get("wall_ms", 0.0)
            )

            entry[f"{name}_calls"] = (
                stage.get("calls", 0)
            )

        # Only nonoverlapping stages are added.
        # Draft-forward and replay are nested regions.

        entry["stage_cuda_ms"] = sum(
            entry[f"{name}_cuda_ms"]
            for name in STAGES
        )

        entry["stage_wall_ms"] = sum(
            entry[f"{name}_wall_ms"]
            for name in STAGES
        )

        entry["other_cuda_ms"] = (
            entry["target_preparation_cuda_ms"]
            + entry["post_forward_cuda_ms"]
        )

        rows.append(entry)

    assert sum(
        r["emitted_tokens"] for r in rows
    ) == profile["generated_tokens"]

    assert sum(
        r["proposed_tokens"] for r in rows
    ) == profile["acceptance"]["summary"][
        "total_proposed_tokens"
    ]

    assert sum(
        r["accepted_tokens"] for r in rows
    ) == profile["acceptance"]["summary"][
        "total_accepted_tokens"
    ]

    return rows


def extract_request_rows(
    e21,
    common_ids,
    reference_lengths,
):

    requests = []

    iterations = []

    for row in e21["trials"]:

        identity = row["identity"]

        pid = identity["prompt_id"]

        clean = row["clean"]

        profile = row["profile"]

        acceptance = profile["acceptance"]["summary"]

        reference_tokens = reference_lengths[pid]

        metadata = {
            "prompt_id": pid,

            "dataset": identity["dataset"],

            "condition": row["condition"],

            "gamma": row["gamma"],

            "repetition": row["repetition"],

            "input_tokens": identity["input_tokens"],

            "reference_output_tokens":
                reference_tokens,

            "input_group":
                input_group(identity["input_tokens"]),

            "output_group":
                output_group(reference_tokens),

            "cache_bucket":
                capacity_bucket(identity["input_tokens"]),

            "distilled":
                row["condition"] in ["B", "D"],

            "optimized":
                row["condition"] in ["C", "D"],

            "reference_match":
                row["clean_reference_match"],

            "common_correct":
                pid in common_ids,
        }

        local = extract_iteration_rows(
            row,
            metadata,
        )

        iterations.extend(local)

        n = clean["generated_tokens"]

        k = profile["iterations"]

        assert n == profile["generated_tokens"]

        assert k == len(local)

        total_cuda = component_cost(
            profile["components"],
            STAGES,
        )

        first_cuda = component_cost(
            profile["first_iteration_components"],
            STAGES,
        )

        cached_cuda = component_cost(
            profile["cached_iteration_components"],
            STAGES,
        )

        clean_ms = (
            clean["wall_time_seconds"] * 1000
        )

        progress = n / k

        entry = {
            **metadata,

            "generated_tokens": n,

            "iterations": k,

            "cached_iterations": k - 1,

            "single_iteration": k == 1,

            "clean_wall_ms": clean_ms,

            "clean_ms_per_token":
                clean_ms / n,

            "instrumented_wall_ms":
                profile["instrumented_wall_ms"],

            "instrumented_cuda_stream_ms":
                profile["instrumented_cuda_stream_ms"],

            "measured_stage_cuda_ms":
                total_cuda,

            "first_iteration_cuda_ms":
                first_cuda,

            "cached_total_cuda_ms":
                cached_cuda,

            "measured_stage_ms_per_token":
                total_cuda / n,

            "clean_minus_stage_ms_per_token": (
                clean_ms - total_cuda
            ) / n,

            "unattributed_instrumented_wall_ms":
                profile["unattributed_wall_ms"],

            "unattributed_instrumented_cuda_ms":
                profile["unattributed_cuda_stream_ms"],

            "effective_progress":
                progress,

            "total_proposed_tokens":
                acceptance["total_proposed_tokens"],

            "total_accepted_tokens":
                acceptance["total_accepted_tokens"],

            "total_target_supplied_tokens":
                acceptance["total_target_supplied_tokens"],

            "acceptance_rate":
                acceptance["acceptance_rate"],

            "boundary_adjustments":
                acceptance["confirmed_boundary_adjustments"],

            "zero_candidate_iterations":
                acceptance["zero_candidate_iterations"],

            "short_candidate_iterations":
                sum(r["short_candidate"] for r in local),

            "full_acceptance_iterations":
                sum(r["full_acceptance"] for r in local),

            "graph_decode_calls":
                row["graph_decode_calls"],
        }

        if k > 1:

            cached_average = cached_cuda / (k - 1)

            excess_first = first_cuda - cached_average

            entry["cached_mean_cuda_ms"] = cached_average

            entry["excess_first_cuda_ms"] = excess_first

            entry["initial_cost_ms_per_token"] = (
                excess_first / n
            )

            entry["cached_progress_cost_ms_per_token"] = (
                cached_average / progress
            )

            entry["decomposition_error_ms_per_token"] = (
                entry["initial_cost_ms_per_token"]
                + entry["cached_progress_cost_ms_per_token"]
                - total_cuda / n
            )

        else:

            entry["cached_mean_cuda_ms"] = np.nan

            entry["excess_first_cuda_ms"] = np.nan

            entry["initial_cost_ms_per_token"] = np.nan

            entry["cached_progress_cost_ms_per_token"] = np.nan

            entry["decomposition_error_ms_per_token"] = np.nan

        for name in STAGES + NESTED:

            entry[f"{name}_total_cuda_ms"] = (
                component_cost(
                    profile["components"],
                    [name],
                )
            )

            entry[f"{name}_first_cuda_ms"] = (
                component_cost(
                    profile["first_iteration_components"],
                    [name],
                )
            )

            entry[f"{name}_cached_mean_cuda_ms"] = (
                component_cost(
                    profile["cached_iteration_components"],
                    [name],
                ) / (k - 1)

                if k > 1

                else np.nan
            )

        requests.append(entry)

    request_df = pd.DataFrame(requests)

    iteration_df = pd.DataFrame(iterations)

    assert len(request_df) == 5400

    assert len(iteration_df) == (
        request_df["iterations"].sum()
    )

    return request_df, iteration_df


def build_prefix_survival(iterations):

    rows = []

    populations = {
        "all_iterations": iterations,

        "cached_iterations":
            iterations[~iterations["first_iteration"]],

        "nonfinal_cached_iterations":
            iterations[
                ~iterations["first_iteration"]
                & ~iterations["final_iteration"]
            ],
    }

    for population, source in populations.items():

        for (condition, gamma), group in source.groupby([
            "condition",
            "gamma",
        ]):

            count = len(group)

            for j in range(1, int(gamma) + 1):

                proposed = int(
                    (group["proposed_tokens"] >= j).sum()
                )

                accepted = int(
                    (group["accepted_tokens"] >= j).sum()
                )

                previous_accepted = int(
                    (group["accepted_tokens"] >= j - 1).sum()
                )

                eligible = int((
                    (group["proposed_tokens"] >= j)
                    & (group["accepted_tokens"] >= j - 1)
                ).sum())

                rows.append({
                    "population": population,

                    "condition": condition,

                    "gamma": int(gamma),

                    "prefix_position": j,

                    "iterations": count,

                    "prompts":
                        int(group["prompt_id"].nunique()),

                    "proposed_at_least_j": proposed,

                    "accepted_at_least_j": accepted,

                    "accepted_at_least_j_minus_1":
                        previous_accepted,

                    "eligible_for_jth_acceptance":
                        eligible,

                    "proposal_survival":
                        proposed / count,

                    "accepted_prefix_survival":
                        accepted / count,

                    "conditional_prefix_survival": (
                        accepted / previous_accepted

                        if previous_accepted

                        else np.nan
                    ),

                    "conditional_acceptance_if_proposed": (
                        accepted / eligible

                        if eligible

                        else np.nan
                    ),

                    "mean_target_supplied_tokens":
                        group["target_supplied_tokens"].mean(),

                    "mean_emitted_tokens":
                        group["emitted_tokens"].mean(),
                })

    return pd.DataFrame(rows)


def summarize_costs(requests, iterations):

    output = {}

    for (condition, gamma), group in requests.groupby([
        "condition",
        "gamma",
    ]):

        local = iterations[
            (iterations["condition"] == condition)
            & (iterations["gamma"] == gamma)
        ]

        cached = local[
            ~local["first_iteration"]
        ]

        total_tokens = group["generated_tokens"].sum()

        total_iterations = group["iterations"].sum()

        n_proposed = group["total_proposed_tokens"].sum()

        n_accepted = group["total_accepted_tokens"].sum()

        alpha = n_accepted / n_proposed

        effective = total_tokens / total_iterations

        geometric = sum(
            alpha ** j
            for j in range(int(gamma) + 1)
        )

        survival = sum(
            (local["accepted_tokens"] >= j).mean()

            for j in range(1, int(gamma) + 1)
        )

        target_supplied = (
            local["target_supplied_tokens"].mean()
        )

        prefix_progress = survival + target_supplied

        multi = group[
            ~group["single_iteration"]
        ]

        error = multi[
            "decomposition_error_ms_per_token"
        ].abs()

        entry = {
            "condition": condition,

            "gamma": int(gamma),

            "requests": int(len(group)),

            "prompts": int(group["prompt_id"].nunique()),

            "iterations": int(total_iterations),

            "emitted_tokens": int(total_tokens),

            "single_iteration_requests":
                int(group["single_iteration"].sum()),

            "clean_pooled_ms_per_token":
                group["clean_wall_ms"].sum() / total_tokens,

            "stage_pooled_ms_per_token":
                group["measured_stage_cuda_ms"].sum()
                / total_tokens,

            "first_iteration_mean_cuda_ms":
                group["first_iteration_cuda_ms"].mean(),

            "cached_iteration_mean_cuda_ms":
                cached["stage_cuda_ms"].mean(),

            "candidate_cached_mean_cuda_ms":
                cached["candidate_cuda_ms"].mean(),

            "target_cached_mean_cuda_ms":
                cached["target_forward_cuda_ms"].mean(),

            "other_cached_mean_cuda_ms":
                cached["other_cuda_ms"].mean(),

            "acceptance_rate": alpha,

            "effective_progress": effective,

            "constant_alpha_geometric_progress":
                geometric,

            "constant_alpha_relative_error_percent": (
                100 * (geometric / effective - 1)
            ),

            "empirical_prefix_progress":
                prefix_progress,

            "prefix_identity_error":
                prefix_progress - effective,

            "mean_target_supplied_tokens":
                target_supplied,

            "boundary_adjustment_rate":
                local["boundary_adjustment"].mean(),

            "short_candidate_rate":
                local["short_candidate"].mean(),

            "zero_candidate_rate":
                local["zero_candidate"].mean(),

            "maximum_decomposition_error": (
                float(error.max())

                if len(error)

                else None
            ),
        }

        output[f"{condition}_g{gamma}"] = entry

    return output


def main():

    e21, common_ids, reference_lengths = load_inputs()

    requests, iterations = extract_request_rows(
        e21,
        common_ids,
        reference_lengths,
    )

    survival = build_prefix_survival(iterations)

    summary = summarize_costs(requests, iterations)

    files = {
        "e21_request_costs.csv": requests,

        "e21_iteration_costs.csv": iterations,

        "e21_prefix_survival.csv": survival,
    }

    artifacts = {}

    for filename, df in files.items():

        path = OUTPUT / filename

        df.to_csv(path, index=False)

        artifacts[filename] = {
            "rows": len(df),

            "columns": len(df.columns),

            "bytes": path.stat().st_size,

            "sha256": file_sha256(path),
        }

    multi = requests[
        ~requests["single_iteration"]
    ]

    maximum_error = float(
        multi["decomposition_error_ms_per_token"]
        .abs().max()
    )

    maximum_prefix_error = max(
        abs(row["prefix_identity_error"])
        for row in summary.values()
    )

    report = {
        "analysis_id": "E24",

        "request_records": len(requests),

        "iteration_records": len(iterations),

        "prefix_survival_records": len(survival),

        "common_correct_prompts": len(common_ids),

        "single_iteration_requests":
            int(requests["single_iteration"].sum()),

        "maximum_decomposition_error":
            maximum_error,

        "maximum_prefix_identity_error":
            maximum_prefix_error,

        "cost_and_progress_summary": summary,

        "artifacts": artifacts,

        "limitations": [
            "Component costs are instrumented CUDA-stream intervals.",
            "Nested draft-forward and replay regions are not added twice.",
            "Initial excess cost is not isolated prefill latency.",
            "Clean-minus-stage residual is not a physical overhead measurement.",
            "Single-iteration requests lack cached-iteration averages.",
            "Reference output length is unavailable before generation.",
            "Observed acceptance and iteration counts are retrospective.",
            "The empirical prefix identity is descriptive, not predictive.",
            "Nonfinal-iteration subsets are conditioned on observed outcomes.",
            "No model fitting or held-out evaluation is performed in E24.",
        ],
    }

    # Algebraic accounting checks, not new GPU tests.

    assert maximum_error < 1e-8

    assert maximum_prefix_error < 1e-8

    path = OUTPUT / "cost_model_dataset.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("===== E24 DATASET COUNTS =====")

    print(json.dumps({
        "requests": len(requests),

        "iterations": len(iterations),

        "prefix_survival_records": len(survival),

        "common_correct_prompts": len(common_ids),

        "single_iteration_requests":
            report["single_iteration_requests"],

        "maximum_decomposition_error":
            maximum_error,

        "maximum_prefix_identity_error":
            maximum_prefix_error,

    }, indent=2))

    print("\n===== E24 COST AND PROGRESS =====")

    for name, row in summary.items():

        print(json.dumps(row))

    print("\n===== E24 ARTIFACTS =====")

    print(json.dumps(artifacts, indent=2))

    print("Artifact:", path)

    print("Artifact SHA256:", file_sha256(path))

    print("E24 cost-model dataset: COMPLETE")


if __name__ == "__main__":
    main()
