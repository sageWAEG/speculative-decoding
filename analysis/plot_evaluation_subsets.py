"""Analyze frozen evaluation subsets against eligible populations.

Uses existing E22 measurements and selection metadata.
No resampling, retokenization, or model inference.
"""

import csv
import hashlib
import json
import random

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "data/eval/selection_metadata.json"

OUTPUT_DIR = ROOT / "figures/evaluation_subsets"

EXPECTED_METADATA_SHA256 = (
    "4bc4a02b5c2cebfcadf37c29dd6f041503"
    "e0b809066930d57d346db4ecfc3c1a"
)

NAMES = ["humaneval", "gsm8k", "cnn_dailymail"]

LABELS = ["HumanEval", "GSM8K", "CNN/DailyMail"]

COLORS = ["#4477AA", "#CC6677", "#228833"]


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.2,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def summarize(values):

    values = np.asarray(values, dtype=np.int64)

    q = np.percentile(
        values,
        [25, 50, 75, 90, 95, 99],
        method="linear",
    )

    return {
        "num_records": len(values),
        "min": int(values.min()),
        "max": int(values.max()),
        "mean": float(values.mean()),
        "median": float(q[1]),
        "sample_std": float(values.std(ddof=1)),
        "p25": float(q[0]),
        "p75": float(q[2]),
        "p90": float(q[3]),
        "p95": float(q[4]),
        "p99": float(q[5]),
        "iqr": float(q[2] - q[0]),
        "total_input_tokens": int(values.sum()),
    }


def verify_statistics(actual, registered):

    for key, value in actual.items():

        if isinstance(value, int):

            assert value == registered[key], key

        else:

            assert np.isclose(
                value,
                registered[key],
                rtol=1e-12,
                atol=1e-10,
            ), key


def save_figure(fig, name):

    for extension in ["pdf", "png"]:

        path = OUTPUT_DIR / f"{name}.{extension}"

        fig.savefig(path, bbox_inches="tight")

        print("Saved:", path.relative_to(ROOT))

    plt.close(fig)


def load_and_verify():

    assert sha256(METADATA_PATH) == (
        EXPECTED_METADATA_SHA256
    )

    metadata = json.loads(METADATA_PATH.read_text())

    source_entry = metadata["length_analysis_artifact"]

    source_path = ROOT / source_entry["path"]

    assert sha256(source_path) == source_entry["sha256"]

    source = json.loads(source_path.read_text())

    populations = {}
    selected = {}
    summaries = []

    print("===== INDEPENDENT DISTRIBUTION VALIDATION =====")

    for name in NAMES:

        dataset = metadata["datasets"][name]

        original = source["datasets"][name]["records"]

        excluded_indices = {
            record["source_index"]
            for record in (
                dataset["duplicate_exclusions"]
                + dataset["context_exclusions"]
            )
        }

        eligible = [
            record
            for record in original
            if record["source_index"] not in excluded_indices
        ]

        eligible.sort(
            key=lambda record: record["source_index"]
        )

        chosen = dataset["selected_records"]

        # Independently verify the predefined RNG selection.
        # This does not write or replace benchmark files.

        expected = sorted(
            random.Random(42).sample(eligible, 100),
            key=lambda record: record["source_index"],
        )

        assert chosen == expected

        output = dataset["output_artifact"]

        output_path = ROOT / output["path"]

        assert sha256(output_path) == output["sha256"]

        with output_path.open(encoding="utf-8") as file:

            records = [
                json.loads(line)
                for line in file
            ]

        assert len(records) == 100

        for record, registered in zip(records, chosen):

            for field in [
                "prompt_id",
                "source_id",
                "source_index",
                "prompt_sha256",
                "input_tokens",
            ]:

                assert record[field] == registered[field]

        eligible_lengths = np.asarray([
            record["input_tokens"]
            for record in eligible
        ])

        selected_lengths = np.asarray([
            record["input_tokens"]
            for record in records
        ])

        eligible_stats = summarize(eligible_lengths)

        selected_stats = summarize(selected_lengths)

        verify_statistics(
            eligible_stats,
            dataset["eligible_statistics"],
        )

        verify_statistics(
            selected_stats,
            dataset["selected_statistics"],
        )

        populations[name] = eligible_lengths

        selected[name] = selected_lengths

        difference = (
            selected_stats["mean"]
            - eligible_stats["mean"]
        )

        relative_difference = (
            100 * difference / eligible_stats["mean"]
        )

        summaries.append({
            "dataset": name,

            "eligible_count": len(eligible_lengths),

            "selected_count": len(selected_lengths),

            "sampling_fraction_percent": (
                100 * len(selected_lengths)
                / len(eligible_lengths)
            ),

            "eligible_mean": eligible_stats["mean"],

            "selected_mean": selected_stats["mean"],

            "mean_difference": difference,

            "relative_mean_difference_percent":
                relative_difference,

            "eligible_median": eligible_stats["median"],

            "selected_median": selected_stats["median"],

            "eligible_std": eligible_stats["sample_std"],

            "selected_std": selected_stats["sample_std"],

            "eligible_p95": eligible_stats["p95"],

            "selected_p95": selected_stats["p95"],

            "eligible_max": eligible_stats["max"],

            "selected_max": selected_stats["max"],

            "selected_input_tokens":
                selected_stats["total_input_tokens"],
        })

        print(f"\n===== {name.upper()} =====")

        print("Eligible records:", len(eligible_lengths))

        print("Selected records:", len(selected_lengths))

        print("Eligible mean:", eligible_stats["mean"])

        print("Selected mean:", selected_stats["mean"])

        print("Mean difference:", difference)

        print("Relative difference (%):", relative_difference)

        print("Deterministic selection reproduction: PASS")

        print("Independent statistics: PASS")

        print("Frozen JSONL checksum: PASS")

    assert sum(map(len, populations.values())) == 12971

    assert sum(map(len, selected.values())) == 300

    assert sum(
        int(values.sum())
        for values in selected.values()
    ) == 109456

    return populations, selected, summaries


# ==================================================
# F15d: Eligible versus selected ECDFs
# ==================================================

def draw_ecdf(ax, values, **kwargs):

    values = np.sort(values)

    probability = (
        np.arange(1, len(values) + 1)
        / len(values)
    )

    ax.step(
        np.r_[values[0], values],
        np.r_[0, probability],
        where="post",
        **kwargs,
    )


def plot_distribution_comparison(populations, selected):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(6.5, 8),
        layout="constrained",
    )

    for ax, name, label, color in zip(
        axes, NAMES, LABELS, COLORS
    ):

        draw_ecdf(
            ax,
            populations[name],
            color="0.4",
            linewidth=1.7,
            linestyle="--",
            label=f"Eligible (n={len(populations[name]):,})",
        )

        draw_ecdf(
            ax,
            selected[name],
            color=color,
            linewidth=1.9,
            label="Selected (n=100)",
        )

        ax.set_title(label)

        ax.set_xlabel("Input tokens")

        ax.set_ylabel("Cumulative fraction")

        ax.set_ylim(0, 1.02)

        ax.legend(frameon=False)

    save_figure(
        fig,
        "F15d_eligible_selected_ecdf",
    )


# ==================================================
# F15e: Selected workload composition
# ==================================================

def plot_workload_composition(selected):

    counts = np.asarray([
        len(selected[name])
        for name in NAMES
    ])

    tokens = np.asarray([
        selected[name].sum()
        for name in NAMES
    ])

    shares = [
        100 * counts / counts.sum(),
        100 * tokens / tokens.sum(),
    ]

    fig, ax = plt.subplots(
        figsize=(6.5, 3.2),
        layout="constrained",
    )

    for row, values in enumerate(shares):

        left = 0

        for index, (value, color) in enumerate(
            zip(values, COLORS)
        ):

            ax.barh(
                row,
                value,
                left=left,
                color=color,
                height=0.5,
                label=LABELS[index] if row == 0 else None,
            )

            ax.text(
                left + value / 2,
                row,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=8,
            )

            left += value

    ax.set_yticks(
        [0, 1],
        labels=["Prompt count", "Input tokens"],
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 100)

    ax.set_xlabel("Share of evaluation workload (%)")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    save_figure(
        fig,
        "F15e_selected_workload_composition",
    )


def main():

    populations, selected, summaries = load_and_verify()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_distribution_comparison(
        populations,
        selected,
    )

    plot_workload_composition(selected)

    csv_path = OUTPUT_DIR / "subset_distribution_summary.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summaries[0]),
        )

        writer.writeheader()

        writer.writerows(summaries)

    print("\n===== FINAL RESULT =====")

    print("Eligible records: 12971")

    print("Selected records: 300")

    print("Selected input tokens: 109456")

    print("Selection reproduction: PASS")

    print("Independent distribution validation: PASS")

    print("Figure families: 2")

    print("PDF figures: 2")

    print("PNG figures: 2")

    print("CSV summary: GENERATED")

    print("Frozen dataset modification: NONE")

    print("GPU execution: NOT PERFORMED")


if __name__ == "__main__":
    main()
