"""Scientific analysis of E04c/E05b primary baseline results."""

import csv
import json
import statistics

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.reference_store import file_sha256


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / (
    "results/baseline/primary_gamma4/"
    "benchmark_gamma4.json"
)

OUTPUT = ROOT / "figures/primary_baseline"

ANALYSIS = ROOT / "results/baseline/primary_gamma4"

EXPECTED_SHA256 = (
    "7e0e9f34c68f6b29332eb33c6a59eea"
    "888788ce5d4c1324c60dfb3560aa19430"
)

DATASETS = [
    "humaneval",
    "gsm8k",
    "cnn_dailymail",
]

LABELS = [
    "HumanEval",
    "GSM8K",
    "CNN/DailyMail",
]

COLORS = {
    "humaneval": "#4477AA",
    "gsm8k": "#CC6677",
    "cnn_dailymail": "#228833",
}


def mean(values):

    return float(statistics.mean(values))


def write_csv(path, rows):

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)


def bootstrap_speedup(rows, seed=42, samples=10000):

    rng = np.random.default_rng(seed)

    # Preserve the paired AR/SD observations.
    # For the combined workload, preserve the
    # original equal allocation across domains.

    groups = defaultdict(list)

    for row in rows:

        groups[row["dataset"]].append(row)

    ar_totals = np.zeros(samples)

    sd_totals = np.zeros(samples)

    for group in groups.values():

        a = np.array([
            row["ar_ms_per_token"]
            for row in group
        ])

        s = np.array([
            row["sd_ms_per_token"]
            for row in group
        ])

        indices = rng.integers(
            0,
            len(group),
            size=(samples, len(group)),
        )

        ar_totals += a[indices].sum(axis=1)

        sd_totals += s[indices].sum(axis=1)

    ratios = ar_totals / sd_totals

    return {
        "estimate": (
            mean([
                row["ar_ms_per_token"]
                for row in rows
            ])
            / mean([
                row["sd_ms_per_token"]
                for row in rows
            ])
        ),

        "ci95_lower": float(
            np.quantile(ratios, 0.025)
        ),

        "ci95_upper": float(
            np.quantile(ratios, 0.975)
        ),

        "bootstrap_samples": samples,

        "bootstrap_seed": seed,
    }


def save_figure(fig, name):

    for extension in ("pdf", "png"):

        fig.savefig(
            OUTPUT / f"{name}.{extension}",
            dpi=250,
            bbox_inches="tight",
        )

    plt.close(fig)


def main():

    assert file_sha256(SOURCE) == EXPECTED_SHA256

    artifact = json.loads(SOURCE.read_text())

    trials = artifact["paired_trials"]

    assert len(trials) == 900

    grouped = defaultdict(list)

    for row in trials:

        grouped[row["prompt_id"]].append(row)

    assert len(grouped) == 300

    prompts = []

    for prompt_id, rows in grouped.items():

        assert sorted(
            row["repetition"] for row in rows
        ) == [1, 2, 3]

        first = rows[0]

        ar = [
            row["autoregressive"]
            for row in rows
        ]

        sd = [
            row["speculative"]
            for row in rows
        ]

        a = mean([
            result["latency_ms_per_token"]
            for result in ar
        ])

        s = mean([
            result["latency_ms_per_token"]
            for result in sd
        ])

        exact = all(
            row["comparison"]["correctness_preserving"]
            for row in rows
        )

        mismatches = [
            row["sd_reference_comparison"]["first_mismatch"]
            for row in rows
            if not row["sd_reference_comparison"][
                "exact_token_match"
            ]
        ]

        prompts.append({
            "prompt_id": prompt_id,

            "dataset": first["identity"]["dataset"],

            "input_tokens":
                first["identity"]["input_tokens"],

            "ar_output_tokens":
                ar[0]["generated_tokens"],

            "sd_mean_output_tokens": mean([
                result["generated_tokens"]
                for result in sd
            ]),

            "ar_ms_per_token": a,

            "sd_ms_per_token": s,

            "speedup": a / s,

            "ar_mean_wall_seconds": mean([
                result["wall_time_seconds"]
                for result in ar
            ]),

            "sd_mean_wall_seconds": mean([
                result["wall_time_seconds"]
                for result in sd
            ]),

            "exact_all_repetitions": exact,

            "mismatch_repetitions":
                len(mismatches),

            "first_mismatch_positions":
                json.dumps(mismatches),

            "sd_output_repeatable": all(
                result["generated_token_ids"]
                == sd[0]["generated_token_ids"]
                for result in sd
            ),
        })

    failures = [
        row for row in prompts
        if not row["exact_all_repetitions"]
    ]

    assert len(failures) == 7

    OUTPUT.mkdir(parents=True, exist_ok=True)

    write_csv(
        ANALYSIS / "prompt_summary.csv",
        prompts,
    )

    write_csv(
        ANALYSIS / "divergent_prompts.csv",
        failures,
    )

    groups = {"overall": prompts}

    for dataset in DATASETS:

        groups[dataset] = [
            row for row in prompts
            if row["dataset"] == dataset
        ]

    diagnostic_ids = {
        row["prompt_id"]
        for row in json.loads(
            (
                ROOT / "results/diagnostics/"
                "primary_inference_validation_"
                "20261215_012153_430747.json"
            ).read_text()
        )["trials"]
    }

    groups["remaining_291"] = [
        row for row in prompts
        if row["prompt_id"] not in diagnostic_ids
    ]

    summary = {}

    for name, rows in groups.items():

        matched = [
            row for row in rows
            if row["exact_all_repetitions"]
        ]

        summary[name] = {
            "all_prompt_speedup":
                bootstrap_speedup(rows),

            "matched_prompt_speedup":
                bootstrap_speedup(matched),

            "mean_prompt_speedup_all": mean([
                row["speedup"] for row in rows
            ]),

            "median_prompt_speedup": float(
                np.median([
                    row["speedup"]
                    for row in rows
                ])
            ),

            "faster_prompts": sum(
                row["speedup"] > 1
                for row in rows
            ),

            "slower_prompts": sum(
                row["speedup"] < 1
                for row in rows
            ),

            "matching_prompts": len(matched),

            "total_prompts": len(rows),
        }

    # Investigate generation overhead as a function
    # of the frozen AR output length.

    length_groups = {}

    for low, high in [
        (1, 8),
        (9, 16),
        (17, 32),
        (33, 63),
        (64, 64),
    ]:

        rows = [
            row for row in prompts
            if low <= row["ar_output_tokens"] <= high
        ]

        if not rows:
            continue

        length_groups[f"{low}-{high}"] = {
            "prompts": len(rows),

            "matching_prompts": sum(
                row["exact_all_repetitions"]
                for row in rows
            ),

            "ar_mean_ms_per_token": mean([
                row["ar_ms_per_token"]
                for row in rows
            ]),

            "sd_mean_ms_per_token": mean([
                row["sd_ms_per_token"]
                for row in rows
            ]),

            "ratio_of_mean_latencies": (
                mean([
                    row["ar_ms_per_token"]
                    for row in rows
                ])
                / mean([
                    row["sd_ms_per_token"]
                    for row in rows
                ])
            ),
        }

    report = {
        "source_path": str(
            SOURCE.relative_to(ROOT)
        ),

        "source_sha256": EXPECTED_SHA256,

        "groups": summary,

        "output_length_groups": length_groups,

        "divergent_prompts": failures,

        "limitations": [
            "Timing includes prefill and generation.",
            "Divergent outputs may perform unequal work.",
            "Matched-subset results are conditional.",
            "Bootstrap units are prompts, not repetitions.",
            "Confidence intervals quantify workload sampling uncertainty.",
            "They do not quantify independent hardware-run variability.",
            "Output-length associations are descriptive, not causal.",
        ],
    }

    report_path = (
        ANALYSIS / "scientific_analysis.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    # ----------------------------------------------
    # F17a: Main performance and correctness results
    # ----------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 3.8),
    )

    x = np.arange(3)

    width = 0.36

    a = [
        artifact["summary"][name][
            "ar_mean_ms_per_token"
        ]
        for name in DATASETS
    ]

    s = [
        artifact["summary"][name][
            "sd_mean_ms_per_token"
        ]
        for name in DATASETS
    ]

    axes[0].bar(
        x - width / 2,
        a,
        width,
        label="AR",
        color="#4477AA",
    )

    axes[0].bar(
        x + width / 2,
        s,
        width,
        label="SD",
        color="#228833",
    )

    axes[0].set_ylabel("Latency (ms/token)")

    axes[0].legend(frameon=False)

    axes[0].set_title("(a) Mean latency")

    ci = [
        summary[name]["all_prompt_speedup"]
        for name in DATASETS
    ]

    values = [
        row["estimate"]
        for row in ci
    ]

    errors = [
        [
            row["estimate"] - row["ci95_lower"]
            for row in ci
        ],
        [
            row["ci95_upper"] - row["estimate"]
            for row in ci
        ],
    ]

    axes[1].errorbar(
        x,
        values,
        yerr=errors,
        fmt="o",
        capsize=4,
        color="#4477AA",
    )

    axes[1].axhline(
        1.0,
        color="gray",
        linestyle="--",
    )

    axes[1].set_ylabel("AR/SD speedup")

    axes[1].set_title("(b) Speedup and 95% CI")

    correctness = [
        artifact["summary"][name][
            "fully_matching_prompts"
        ]
        for name in DATASETS
    ]

    bars = axes[2].bar(
        x,
        correctness,
        color="#228833",
        width=0.55,
    )

    axes[2].bar(
        x,
        [100 - value for value in correctness],
        bottom=correctness,
        color="#CC6677",
        width=0.55,
    )

    for bar, value in zip(bars, correctness):

        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            value - 8,
            f"{value}%",
            color="white",
            ha="center",
        )

    axes[2].set_ylim(0, 105)

    axes[2].set_ylabel("Exact prompts (%)")

    axes[2].set_title("(c) Exact equivalence")

    for ax in axes:

        ax.set_xticks(x)

        ax.set_xticklabels(
            LABELS,
            rotation=15,
            ha="right",
        )

        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    save_figure(
        fig,
        "F17a_primary_baseline",
    )

    # ----------------------------------------------
    # F17b: Workload-dependent speedup
    # ----------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4),
    )

    for dataset, label in zip(DATASETS, LABELS):

        matched = [
            row for row in groups[dataset]
            if row["exact_all_repetitions"]
        ]

        for ax, field in zip(
            axes,
            ["input_tokens", "ar_output_tokens"],
        ):

            ax.scatter(
                [row[field] for row in matched],
                [row["speedup"] for row in matched],
                s=15,
                alpha=0.55,
                color=COLORS[dataset],
                label=label,
            )

    for ax, field in zip(
        axes,
        ["input_tokens", "ar_output_tokens"],
    ):

        ax.scatter(
            [row[field] for row in failures],
            [row["speedup"] for row in failures],
            color="black",
            marker="x",
            s=35,
            label="Divergent",
        )

        ax.axhline(
            1.0,
            color="gray",
            linestyle="--",
        )

        ax.set_ylabel("AR/SD speedup")

        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_xscale("log")

    axes[0].set_xlabel("Input tokens (log scale)")

    axes[0].set_title("(a) Input length")

    axes[1].set_xlabel("AR output tokens")

    axes[1].set_title("(b) Output length")

    axes[0].legend(
        frameon=False,
        fontsize=8,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "F17b_workload_dependent_speedup",
    )

    # ----------------------------------------------
    # F17c: Speedup distributions
    # ----------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7, 4),
    )

    data = [
        [
            row["speedup"]
            for row in groups[dataset]
        ]
        for dataset in DATASETS
    ]

    ax.boxplot(
        data,
        tick_labels=LABELS,
        showfliers=True,
    )

    ax.axhline(
        1.0,
        color="gray",
        linestyle="--",
    )

    ax.set_ylabel("Per-prompt AR/SD speedup")

    ax.set_title("Baseline speedup distribution")

    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()

    save_figure(
        fig,
        "F17c_speedup_distribution",
    )

    print("===== SPEEDUP AND CONFIDENCE INTERVALS =====")

    print(json.dumps(summary, indent=2))

    print("\n===== OUTPUT LENGTH ANALYSIS =====")

    print(json.dumps(length_groups, indent=2))

    print("\n===== SEVEN DIVERGENT PROMPTS =====")

    for row in failures:

        print(json.dumps(row))

    print("\nAnalysis:", report_path.relative_to(ROOT))

    print("Analysis SHA256:", file_sha256(report_path))

    print("Figure families generated: 3")

    print("CPU scientific analysis: COMPLETE")


if __name__ == "__main__":
    main()
