"""Analyze E15c correctness discrepancies and paired performance."""

import json

from collections import Counter

import numpy as np

from src.config import PROJECT_ROOT

from src.reference_store import (
    file_sha256,
    verify_record_checksum,
)


ROOT = PROJECT_ROOT

SOURCE = (
    ROOT / "results/distillation/development_selection"
    / "development_selection.json"
)

OUTPUT = (
    ROOT / "results/distillation/development_selection"
    / "development_analysis.json"
)

EXPECTED_SHA = (
    "c8cc08a92d7223681838c0a929cde06d"
    "6035d11b508b6e179ee2cf9d2bc0177f"
)

SEED = 42
BOOTSTRAP_REPLICATES = 10000


def first_mismatch(a, b):

    for i, (x, y) in enumerate(zip(a, b)):

        if x != y:
            return i

    if len(a) != len(b):
        return min(len(a), len(b))

    return None


def token_at(ids, index):

    if index < len(ids):
        return ids[index]

    return None


def paired_statistics(ids, groups):

    arrays = {}

    for condition in ["B1", "B2"]:

        arrays[condition] = np.array([
            [
                groups[condition][pid]["generation"][
                    "wall_time_seconds"
                ] * 1000,

                groups[condition][pid]["generation"][
                    "generated_tokens"
                ],
            ]

            for pid in ids
        ], dtype=np.float64)

    a = arrays["B1"]
    b = arrays["B2"]

    def metrics(indices):

        x = a[indices]
        y = b[indices]

        pooled_a = x[:, 0].sum() / x[:, 1].sum()
        pooled_b = y[:, 0].sum() / y[:, 1].sum()

        mean_a = np.mean(x[:, 0] / x[:, 1])
        mean_b = np.mean(y[:, 0] / y[:, 1])

        return [
            pooled_a,
            pooled_b,
            pooled_a / pooled_b,
            mean_a,
            mean_b,
            mean_a / mean_b,
        ]

    estimate = metrics(np.arange(len(ids)))

    rng = np.random.default_rng(SEED)

    samples = np.asarray([
        metrics(
            rng.integers(
                0,
                len(ids),
                size=len(ids),
            )
        )

        for _ in range(BOOTSTRAP_REPLICATES)
    ])

    low, high = np.percentile(
        samples,
        [2.5, 97.5],
        axis=0,
    )

    names = [
        "B1_pooled_latency",
        "B2_pooled_latency",
        "B1_to_B2_pooled_speedup",
        "B1_mean_latency",
        "B2_mean_latency",
        "B1_to_B2_mean_speedup",
    ]

    return {
        "prompts": len(ids),

        "bootstrap_replicates": BOOTSTRAP_REPLICATES,

        "seed": SEED,

        "metrics": {
            name: {
                "estimate": float(estimate[i]),
                "ci95_low": float(low[i]),
                "ci95_high": float(high[i]),
            }

            for i, name in enumerate(names)
        },

        "B1_faster_prompts": int(np.sum(
            a[:, 0] / a[:, 1]
            < b[:, 0] / b[:, 1]
        )),

        "B2_faster_prompts": int(np.sum(
            b[:, 0] / b[:, 1]
            < a[:, 0] / a[:, 1]
        )),
    }


def main():

    assert file_sha256(SOURCE) == EXPECTED_SHA

    data = json.loads(SOURCE.read_text())

    assert data["status"] == "completed"

    assert data["completed_generations"] == 750

    assert data["selected_model"] is None

    references = {
        row["prompt_id"]: row

        for row in data["references"]
    }

    groups = {
        condition: {
            row["prompt_id"]: row

            for row in data["trials"][condition]
        }

        for condition in ["B1", "B2"]
    }

    assert len(references) == 250

    assert all(
        set(rows) == set(references)
        for rows in groups.values()
    )

    for row in references.values():
        verify_record_checksum(row)

    divergent = {
        "B1": set(),
        "B2": set(),
    }

    mismatch_details = []

    draft_agreement = 0

    for pid in sorted(references):

        ref_ids = references[pid]["generation"][
            "generated_token_ids"
        ]

        b1_ids = groups["B1"][pid]["generation"][
            "generated_token_ids"
        ]

        b2_ids = groups["B2"][pid]["generation"][
            "generated_token_ids"
        ]

        draft_agreement += int(b1_ids == b2_ids)

        for condition in ["B1", "B2"]:

            row = groups[condition][pid]

            verify_record_checksum(row)

            actual = row["generation"][
                "generated_token_ids"
            ]

            assert row["reference_match"] == (
                actual == ref_ids
            )

            index = first_mismatch(
                ref_ids,
                actual,
            )

            if index is None:
                continue

            divergent[condition].add(pid)

            mismatch_details.append({
                "condition": condition,

                "prompt_id": pid,

                "first_mismatch_index_0based":
                    index,

                "first_mismatch_position_1based":
                    index + 1,

                "reference_token_id":
                    token_at(ref_ids, index),

                "draft_condition_output_token_id":
                    token_at(actual, index),

                "reference_length":
                    len(ref_ids),

                "generated_length":
                    len(actual),

                "same_output_length":
                    len(ref_ids) == len(actual),

                "same_output_between_drafts":
                    b1_ids == b2_ids,
            })

    shared = divergent["B1"] & divergent["B2"]

    union = divergent["B1"] | divergent["B2"]

    common_correct = sorted(
        set(references) - union
    )

    correctness = {
        "B1_mismatches": len(divergent["B1"]),

        "B2_mismatches": len(divergent["B2"]),

        "shared_mismatches": len(shared),

        "B1_only_mismatches":
            len(divergent["B1"] - divergent["B2"]),

        "B2_only_mismatches":
            len(divergent["B2"] - divergent["B1"]),

        "both_match_reference":
            len(common_correct),

        "at_least_one_matches_reference":
            250 - len(shared),

        "B1_B2_exact_output_agreement":
            draft_agreement,
    }

    position_summary = {}

    for condition in ["B1", "B2"]:

        positions = [
            row["first_mismatch_position_1based"]

            for row in mismatch_details

            if row["condition"] == condition
        ]

        position_summary[condition] = {
            "minimum": min(positions),
            "maximum": max(positions),
            "median": float(np.median(positions)),

            "position_counts":
                dict(sorted(Counter(positions).items())),
        }

    report = {
        "analysis_id": "E15c_development_analysis",

        "source_sha256": file_sha256(SOURCE),

        "original_selection_rule_satisfied": False,

        "correctness": correctness,

        "first_mismatch_positions":
            position_summary,

        "all_prompts_performance":
            paired_statistics(
                sorted(references),
                groups,
            ),

        "common_correct_performance":
            paired_statistics(
                common_correct,
                groups,
            ),

        "mismatch_details":
            mismatch_details,

        "limitations": [
            "One timing repetition per prompt.",
            "Validation prompts were used for checkpoint selection.",
            "Common-correct subset is conditioned on output agreement.",
            "Floating-point cause of divergences is not established.",
            "Bootstrap intervals do not capture between-allocation variation.",
        ],
    }

    OUTPUT.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("===== CORRECTNESS ANALYSIS =====")

    print(json.dumps(correctness, indent=2))

    print("\n===== FIRST MISMATCH POSITIONS =====")

    print(json.dumps(position_summary, indent=2))

    print("\n===== ALL PROMPTS PERFORMANCE =====")

    print(json.dumps(
        report["all_prompts_performance"],
        indent=2,
    ))

    print("\n===== COMMON-CORRECT PERFORMANCE =====")

    print(json.dumps(
        report["common_correct_performance"],
        indent=2,
    ))

    print("\n===== DIVERGENT PROMPTS =====")

    print(json.dumps(mismatch_details, indent=2))

    print("\nArtifact:", OUTPUT.relative_to(ROOT))

    print("Artifact SHA256:", file_sha256(OUTPUT))

    print("E15c development analysis: COMPLETE")


if __name__ == "__main__":
    main()
