"""Generate source-workload token-length figures."""

import argparse
import csv
import json
import hashlib

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ARTIFACT = (
    ROOT / "results/evaluation/"
    "input_lengths_20261214_181342_154898.json"
)

DEFAULT_OUTPUT = ROOT / "figures/input_lengths"

NAMES = [
    "humaneval",
    "gsm8k",
    "cnn_dailymail",
]

LABELS = [
    "HumanEval",
    "GSM8K",
    "CNN/DailyMail",
]

COLORS = [
    "#4477AA",
    "#CC6677",
    "#228833",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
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


def save_figure(fig, directory, name):

    for extension in ["pdf", "png"]:

        path = directory / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
        )

        print("Saved:", path)

    plt.close(fig)


def load_lengths(artifact):

    lengths = {}

    for name in NAMES:

        dataset = artifact["datasets"][name]

        values = np.array([
            record["input_tokens"]
            for record in dataset["records"]
        ])

        assert len(values) == (
            dataset["summary"]["num_records"]
        )

        assert np.all(values > 0)

        lengths[name] = values

    assert sum(
        len(values)
        for values in lengths.values()
    ) == 12973

    return lengths


# F15a: Per-domain normalized histograms.

def plot_histograms(lengths, directory):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(6.5, 7),
        layout="constrained",
    )

    for ax, name, label, color in zip(
        axes,
        NAMES,
        LABELS,
        COLORS,
    ):

        values = lengths[name]

        ax.hist(
            values,
            bins=25,
            weights=np.ones(len(values)) / len(values),
            color=color,
            edgecolor="white",
        )

        ax.axvline(
            np.median(values),
            color="black",
            linestyle="--",
            label=f"Median: {np.median(values):.0f}",
        )

        ax.set_title(
            f"{label} (n={len(values):,})"
        )

        ax.set_xlabel("Input tokens")
        ax.set_ylabel("Fraction of records")

        ax.legend(frameon=False)

    save_figure(
        fig,
        directory,
        "F15a_input_length_histograms",
    )


# F15b: Cross-domain distributions.

def plot_boxplots(lengths, directory):

    fig, ax = plt.subplots(
        figsize=(6.5, 3.6),
        layout="constrained",
    )

    values = [
        lengths[name]
        for name in NAMES
    ]

    result = ax.boxplot(
        values,
        tick_labels=LABELS,
        orientation="horizontal",
        patch_artist=True,
        showmeans=True,
        whis=(0, 100),
    )

    for patch, color in zip(
        result["boxes"],
        COLORS,
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.4)

    ax.set_xscale("log")

    ax.set_xlabel(
        "Input tokens (log scale)"
    )

    save_figure(
        fig,
        directory,
        "F15b_input_length_boxplots",
    )


# F15c: Empirical cumulative distributions.

def plot_ecdf(lengths, directory):

    fig, ax = plt.subplots(
        figsize=(6.5, 3.8),
        layout="constrained",
    )

    for name, label, color in zip(
        NAMES,
        LABELS,
        COLORS,
    ):

        values = np.sort(lengths[name])

        probabilities = (
            np.arange(1, len(values) + 1)
            / len(values)
        )

        ax.step(
            np.r_[values[0], values],
            np.r_[0, probabilities],
            where="post",
            color=color,
            linewidth=1.7,
            label=label,
        )

    ax.set_xscale("log")

    ax.set_xlabel(
        "Input tokens (log scale)"
    )

    ax.set_ylabel(
        "Fraction of records"
    )

    ax.set_ylim(0, 1.02)

    ax.legend(frameon=False)

    save_figure(
        fig,
        directory,
        "F15c_input_length_ecdf",
    )


def export_summary(artifact, path):

    rows = []

    for name in NAMES:

        summary = artifact["datasets"][name]["summary"]

        rows.append({
            "dataset": name,
            **{
                key: value
                for key, value in summary.items()
                if not isinstance(value, (dict, list))
            },
        })

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    artifact = json.loads(
        args.artifact.read_text()
    )

    lengths = load_lengths(artifact)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Source artifact:", args.artifact)

    print(
        "Source SHA256:",
        hashlib.sha256(
            args.artifact.read_bytes()
        ).hexdigest(),
    )

    plot_histograms(
        lengths,
        args.output_dir,
    )

    plot_boxplots(
        lengths,
        args.output_dir,
    )

    plot_ecdf(
        lengths,
        args.output_dir,
    )

    export_summary(
        artifact,
        args.output_dir / "input_length_summary.csv",
    )

    print("\n===== FINAL RESULT =====")
    print("Figure families: 3")
    print("PDF figures: 3")
    print("PNG figures: 3")
    print("CSV summary: GENERATED")
    print("Figure generation: PASS")


if __name__ == "__main__":
    main()
