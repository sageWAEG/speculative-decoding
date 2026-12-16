"""E23: Token-level correctness and robustness analysis."""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT

from src.reference_store import file_sha256

from src.inference_protocol import (
    load_inference_protocol,
)

from src.reference_workload import (
    load_reference_workload,
)

from experiments.baseline.benchmark_primary import (
    load_references,
    first_mismatch,
)

from analysis.analyze_workload import (
    load_artifact,
    CONDITIONS,
    GAMMAS,
    SOURCES,
)

ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/factorial/analysis"

FIGURES = ROOT / "figures/factorial"

COMPARISONS = [
    ("A", "B"),
    ("A", "C"),
    ("A", "D"),
    ("B", "C"),
    ("B", "D"),
    ("C", "D"),
]


def token_ids(row):

    return tuple(
        row["clean"]["generated_token_ids"]
    )


def mismatch_details(actual, expected):

    position = first_mismatch(
        expected,
        actual,
    )

    return {
        "first_mismatch_zero_based": position,

        "first_mismatch_one_based": (
            position + 1
            if position is not None
            else None
        ),

        "reference_token_at_mismatch": (
            expected[position]
            if position is not None
            and position < len(expected)
            else None
        ),

        "actual_token_at_mismatch": (
            actual[position]
            if position is not None
            and position < len(actual)
            else None
        ),

        "reference_output_tokens": len(expected),

        "actual_output_tokens": len(actual),

        "length_difference":
            len(actual) - len(expected),

        "same_length":
            len(actual) == len(expected),

        "exact_match":
            actual == expected,
    }


def collect_records(experiment, data, references):

    indexed = {}

    details = []

    for row in data["trials"]:

        pid = row["identity"]["prompt_id"]

        condition = row["condition"]

        gamma = row["gamma"]

        repetition = row["repetition"]

        key = (
            pid,
            condition,
            gamma,
            repetition,
        )

        assert key not in indexed

        indexed[key] = row

        expected = tuple(
            references[pid]["generated_token_ids"]
        )

        actual = token_ids(row)

        match = actual == expected

        assert match == row["clean_reference_match"]

        if not match:

            details.append({
                "experiment": experiment,
                "prompt_id": pid,
                "dataset": row["identity"]["dataset"],
                "condition": condition,
                "gamma": gamma,
                "repetition": repetition,

                "input_tokens":
                    row["identity"]["input_tokens"],

                **mismatch_details(actual, expected),
            })

        if experiment == "E21":

            profiled = tuple(
                row["profiled_generation"]
                ["generated_token_ids"]
            )

            assert (
                profiled == actual
            ) == row["profile_clean_match"]

            assert (
                profiled == expected
            ) == row["profile_reference_match"]

    return indexed, details


def condition_summary(indexed, gamma):

    output = {}

    for condition in CONDITIONS:

        rows = [
            row

            for key, row in indexed.items()

            if key[1] == condition
            and key[2] == gamma
        ]

        groups = defaultdict(list)

        for row in rows:

            groups[
                row["identity"]["prompt_id"]
            ].append(row)

        unstable = []

        mismatch_ids = []

        mixed_match_ids = []

        for pid, prompt_rows in groups.items():

            assert len(prompt_rows) == 3

            sequences = {
                token_ids(row)
                for row in prompt_rows
            }

            flags = {
                row["clean_reference_match"]
                for row in prompt_rows
            }

            if len(sequences) > 1:
                unstable.append(pid)

            if not all(
                row["clean_reference_match"]
                for row in prompt_rows
            ):
                mismatch_ids.append(pid)

            if len(flags) > 1:
                mixed_match_ids.append(pid)

        output[condition] = {
            "trials": len(rows),

            "reference_matches": sum(
                row["clean_reference_match"]
                for row in rows
            ),

            "reference_agreement": (
                sum(
                    row["clean_reference_match"]
                    for row in rows
                ) / len(rows)
            ),

            "prompts": len(groups),

            "fully_matching_prompts":
                len(groups) - len(mismatch_ids),

            "mismatch_prompt_ids":
                sorted(mismatch_ids),

            "unstable_output_prompt_ids":
                sorted(unstable),

            "mixed_reference_match_prompt_ids":
                sorted(mixed_match_ids),
        }

    return output


def compare_conditions(indexed, gamma, left, right):

    keys = sorted(
        (pid, repetition)

        for pid, condition, g, repetition in indexed

        if condition == left
        and g == gamma
    )

    counts = {
        "paired_trials": len(keys),

        "direct_token_matches": 0,

        "both_reference_correct": 0,

        "left_only_reference_correct": 0,

        "right_only_reference_correct": 0,

        "both_reference_incorrect": 0,

        "both_incorrect_same_output": 0,

        "both_incorrect_different_output": 0,
    }

    mismatched_pairs = []

    for pid, repetition in keys:

        a = indexed[
            (pid, left, gamma, repetition)
        ]

        b = indexed[
            (pid, right, gamma, repetition)
        ]

        seq_a = token_ids(a)

        seq_b = token_ids(b)

        same = seq_a == seq_b

        correct_a = a["clean_reference_match"]

        correct_b = b["clean_reference_match"]

        counts["direct_token_matches"] += int(same)

        if correct_a and correct_b:

            counts["both_reference_correct"] += 1

        elif correct_a:

            counts["left_only_reference_correct"] += 1

        elif correct_b:

            counts["right_only_reference_correct"] += 1

        else:

            counts["both_reference_incorrect"] += 1

            if same:

                counts["both_incorrect_same_output"] += 1

            else:

                counts[
                    "both_incorrect_different_output"
                ] += 1

        if not same:

            position = first_mismatch(
                seq_a, seq_b
            )

            mismatched_pairs.append({
                "prompt_id": pid,

                "repetition": repetition,

                "left_reference_correct": correct_a,

                "right_reference_correct": correct_b,

                "first_direct_mismatch_zero_based":
                    position,

                "left_output_tokens": len(seq_a),

                "right_output_tokens": len(seq_b),
            })

    return {
        "left": left,
        "right": right,
        "gamma": gamma,

        **counts,

        "direct_token_agreement": (
            counts["direct_token_matches"]
            / counts["paired_trials"]
        ),

        "direct_mismatch_pairs": mismatched_pairs,
    }


def correctness_sets(indexed, gammas):

    by_prompt = defaultdict(list)

    for key, row in indexed.items():

        by_prompt[key[0]].append(row)

    expected_trials = (
        4 * len(gammas) * 3
    )

    common_correct = []

    divergent = []

    for pid, rows in by_prompt.items():

        assert len(rows) == expected_trials

        if all(
            row["clean_reference_match"]
            for row in rows
        ):

            common_correct.append(pid)

        else:

            divergent.append(pid)

    return {
        "total_prompts": len(by_prompt),

        "common_correct_prompts":
            len(common_correct),

        "common_correct_prompt_ids":
            sorted(common_correct),

        "divergent_prompt_ids":
            sorted(divergent),
    }


def analyze_gamma_transitions(indexed):

    output = []

    for condition in CONDITIONS:

        for left, right in combinations(GAMMAS, 2):

            pids = sorted({
                key[0]
                for key in indexed
            })

            counts = {
                "left_gamma": left,
                "right_gamma": right,
                "condition": condition,
                "paired_trials": 0,

                "direct_token_matches": 0,

                "both_reference_correct": 0,

                "left_only_correct": 0,

                "right_only_correct": 0,

                "both_incorrect": 0,
            }

            for pid in pids:

                for repetition in range(1, 4):

                    a = indexed[
                        (pid, condition, left, repetition)
                    ]

                    b = indexed[
                        (pid, condition, right, repetition)
                    ]

                    ca = a["clean_reference_match"]

                    cb = b["clean_reference_match"]

                    counts["paired_trials"] += 1

                    counts["direct_token_matches"] += int(
                        token_ids(a) == token_ids(b)
                    )

                    if ca and cb:

                        counts["both_reference_correct"] += 1

                    elif ca:

                        counts["left_only_correct"] += 1

                    elif cb:

                        counts["right_only_correct"] += 1

                    else:

                        counts["both_incorrect"] += 1

            output.append(counts)

    return output


def analyze_cross_experiment(e20, e21):

    output = {}

    pids = sorted({
        key[0]
        for key in e21
    })

    for condition in CONDITIONS:

        counts = {
            "shared_prompts": len(pids),

            "paired_trials": 0,

            "direct_token_matches": 0,

            "both_reference_correct": 0,

            "E20_only_correct": 0,

            "E21_only_correct": 0,

            "both_incorrect": 0,
        }

        for pid in pids:

            for repetition in range(1, 4):

                key = (
                    pid,
                    condition,
                    4,
                    repetition,
                )

                a = e20[key]

                b = e21[key]

                ca = a["clean_reference_match"]

                cb = b["clean_reference_match"]

                counts["paired_trials"] += 1

                counts["direct_token_matches"] += int(
                    token_ids(a) == token_ids(b)
                )

                if ca and cb:

                    counts["both_reference_correct"] += 1

                elif ca:

                    counts["E20_only_correct"] += 1

                elif cb:

                    counts["E21_only_correct"] += 1

                else:

                    counts["both_incorrect"] += 1

        output[condition] = counts

    return output


def divergent_prompt_details(
    indexed,
    experiment,
    references,
):

    groups = defaultdict(list)

    for key, row in indexed.items():

        groups[key[0]].append(row)

    output = []

    for pid, rows in sorted(groups.items()):

        if all(
            row["clean_reference_match"]
            for row in rows
        ):

            continue

        expected = tuple(
            references[pid]["generated_token_ids"]
        )

        patterns = defaultdict(list)

        for row in rows:

            actual = token_ids(row)

            patterns[actual].append({
                "condition": row["condition"],
                "gamma": row["gamma"],
                "repetition": row["repetition"],
            })

        distinct_sequences = []

        for actual, trials in patterns.items():

            distinct_sequences.append({
                **mismatch_details(
                    actual, expected
                ),

                "trials": trials,
            })

        output.append({
            "experiment": experiment,

            "prompt_id": pid,

            "dataset":
                rows[0]["identity"]["dataset"],

            "distinct_output_sequences":
                len(patterns),

            "sequences":
                distinct_sequences,
        })

    return output


def make_figures(summary, details):

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(9, 3.8)
    )

    colors = [
        "#888888",
        "#4477AA",
        "#DDAA33",
        "#228833",
    ]

    # Panel A: E20 agreement.

    rates = [
        summary["E20"]["condition_summary"]["4"][c][
            "reference_agreement"
        ] * 100

        for c in CONDITIONS
    ]

    axes[0].bar(
        CONDITIONS,
        rates,
        color=colors,
    )

    axes[0].set_ylim(0, 105)

    axes[0].set_ylabel(
        "Exact reference agreement (%)"
    )

    axes[0].set_title(
        "E20: full benchmark"
    )

    for i, value in enumerate(rates):

        axes[0].text(
            i,
            value + 1,
            f"{value:.2f}",
            ha="center",
        )

    # Panel B: E21 gamma-dependent agreement.

    for condition, color in zip(
        CONDITIONS, colors
    ):

        values = [
            100 * summary["E21"][
                "condition_summary"
            ][str(g)][condition][
                "reference_agreement"
            ]

            for g in GAMMAS
        ]

        axes[1].plot(
            GAMMAS,
            values,
            marker="o",
            label=condition,
            color=color,
        )

    axes[1].set_xticks(GAMMAS)

    axes[1].set_xlabel(
        "Speculation length"
    )

    axes[1].set_ylabel(
        "Exact reference agreement (%)"
    )

    axes[1].set_ylim(95, 100.3)

    axes[1].set_title(
        "E21: gamma sensitivity"
    )

    axes[1].legend(
        frameon=False,
        ncol=2,
    )

    fig.tight_layout()

    for ext in ["pdf", "png"]:

        fig.savefig(
            FIGURES / (
                f"F17d_reference_agreement.{ext}"
            ),

            dpi=300,

            bbox_inches="tight",
        )

    plt.close(fig)

    # First mismatch position: deduplicate repeated
    # observations within prompt/configuration/gamma.

    unique = details.drop_duplicates([
        "experiment",
        "prompt_id",
        "condition",
        "gamma",
        "first_mismatch_one_based",
    ])

    fig, ax = plt.subplots(
        figsize=(7, 3.8)
    )

    for experiment, color in [
        ("E20", "#4477AA"),
        ("E21", "#DDAA33"),
    ]:

        positions = unique.loc[
            unique["experiment"] == experiment,

            "first_mismatch_one_based",
        ]

        ax.hist(
            positions,

            bins=np.arange(0.5, 66.5, 5),

            alpha=0.65,

            color=color,

            label=experiment,
        )

    ax.set_xlabel(
        "First divergent token position"
    )

    ax.set_ylabel(
        "Prompt/configuration/gamma cases"
    )

    ax.legend(frameon=False)

    fig.tight_layout()

    for ext in ["pdf", "png"]:

        fig.savefig(
            FIGURES / (
                f"F17e_first_mismatch_position.{ext}"
            ),

            dpi=300,

            bbox_inches="tight",
        )

    plt.close(fig)


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    protocol = load_inference_protocol()

    workload = load_reference_workload(protocol)

    references = load_references(
        workload,
        protocol,
    )

    summary = {
        "analysis_id": "E23",

        "source_sha256": {
            name: checksum

            for name, (_, checksum) in SOURCES.items()
        },

        "reference_metadata_sha256": file_sha256(
            ROOT / "results/references"
            / "reference_generation_metadata.json"
        ),
    }

    all_details = []

    all_patterns = []

    indices = {}

    for experiment, gammas in [
        ("E20", [4]),
        ("E21", GAMMAS),
    ]:

        data = load_artifact(experiment)

        indexed, details = collect_records(
            experiment,
            data,
            references,
        )

        indices[experiment] = indexed

        all_details.extend(details)

        patterns = divergent_prompt_details(
            indexed,
            experiment,
            references,
        )

        all_patterns.extend(patterns)

        summary[experiment] = {
            "trials": len(indexed),

            "reference_matches": (
                len(indexed) - len(details)
            ),

            "reference_mismatches": len(details),

            "correctness_sets":
                correctness_sets(
                    indexed,
                    gammas,
                ),

            "condition_summary": {
                str(gamma): condition_summary(
                    indexed,
                    gamma,
                )

                for gamma in gammas
            },

            "pairwise_comparisons": [
                compare_conditions(
                    indexed,
                    gamma,
                    left,
                    right,
                )

                for gamma in gammas

                for left, right in COMPARISONS
            ],
        }

        if experiment == "E21":

            summary[experiment][
                "clean_profile_token_matches"
            ] = sum(
                row["profile_clean_match"]

                for row in indexed.values()
            )

        print(
            f"\n===== {experiment} CORRECTNESS ====="
        )

        print(json.dumps({
            "trials":
                summary[experiment]["trials"],

            "reference_matches":
                summary[experiment]["reference_matches"],

            "reference_mismatches":
                summary[experiment]["reference_mismatches"],

            "correctness_sets":
                summary[experiment]["correctness_sets"],
        }, indent=2))

        print(
            f"\n===== {experiment} PAIRWISE AGREEMENT ====="
        )

        for row in summary[experiment][
            "pairwise_comparisons"
        ]:

            print(json.dumps({
                key: value

                for key, value in row.items()

                if key != "direct_mismatch_pairs"
            }))

    summary["E21"]["gamma_transitions"] = (
        analyze_gamma_transitions(
            indices["E21"]
        )
    )

    summary["E20_E21_gamma4_reproducibility"] = (
        analyze_cross_experiment(
            indices["E20"],
            indices["E21"],
        )
    )

    summary["divergent_prompt_patterns"] = (
        all_patterns
    )

    details_df = pd.DataFrame(all_details)

    details_path = (
        OUTPUT / "reference_mismatches.csv"
    )

    details_df.to_csv(
        details_path,
        index=False,
    )

    for experiment in ["E20", "E21"]:

        group = details_df[
            details_df["experiment"] == experiment
        ]

        positions = group[
            "first_mismatch_one_based"
        ]

        summary[experiment]["mismatch_position_summary"] = {
            "minimum": (
                int(positions.min())
                if len(positions)
                else None
            ),

            "median": (
                float(positions.median())
                if len(positions)
                else None
            ),

            "maximum": (
                int(positions.max())
                if len(positions)
                else None
            ),

            "length_changing_trials": int(
                (~group["same_length"]).sum()
            ),
        }

    summary["limitations"] = [
        "Exact agreement is relative to frozen FP16 greedy AR outputs.",
        "Token disagreement is not a semantic task-quality measurement.",
        "Aggregate agreement does not prove algorithmic equivalence.",
        "Shared discrepancies do not establish their numerical cause.",
        "Cross-experiment comparison is restricted to shared prompts.",
        "No new GPU generation was performed.",
    ]

    make_figures(
        summary,
        details_df,
    )

    output_path = (
        OUTPUT / "correctness_analysis.json"
    )

    output_path.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("\n===== DIVERGENT PROMPT PATTERNS =====")

    for row in all_patterns:

        print(json.dumps(row))

    print("\n===== MISMATCH POSITIONS =====")

    print(json.dumps({
        experiment: summary[experiment][
            "mismatch_position_summary"
        ]

        for experiment in ["E20", "E21"]

    }, indent=2))

    print("\n===== CROSS-EXPERIMENT REPRODUCIBILITY =====")

    print(json.dumps(
        summary["E20_E21_gamma4_reproducibility"],

        indent=2,
    ))

    print("\n===== E23 ARTIFACTS =====")

    print("Artifact:", output_path)

    print(
        "Artifact SHA256:",
        file_sha256(output_path),
    )

    print(
        "Mismatch CSV SHA256:",
        file_sha256(details_path),
    )

    print("E23 correctness analysis: COMPLETE")


if __name__ == "__main__":
    main()
