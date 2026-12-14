"""Generate reproducible figures for E06 and E11b.

All numerical values are loaded from the original
gamma sweep artifact.

Instrumented timing is excluded from primary
performance figures.

Error bars represent sample standard deviations,
not confidence intervals.
"""

import argparse
import csv
import hashlib
import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_ARTIFACT = Path(
    "results/profiling/"
    "gamma_sweep_20261214_095558_943075.json"
)

DEFAULT_OUTPUT = Path(
    "figures/gamma_sweep"
)

DEFAULT_CSV = Path(
    "results/profiling/gamma_sweep_summary.csv"
)


# ==================================================
# Figure configuration
# ==================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


AR_COLOR = "#4477AA"
SD_COLOR = "#228833"
UNUSED_COLOR = "#CC6677"
NEUTRAL_COLOR = "#777777"


def save_figure(fig, output_dir, name):

    for extension in ["pdf", "png"]:

        path = output_dir / (
            f"{name}.{extension}"
        )

        fig.savefig(
            path,
            bbox_inches="tight",
        )

        print("Saved:", path)

    plt.close(fig)


def setup_axis(ax, gammas, ylabel):

    ax.set_xlabel(
        r"Speculation length $\gamma$"
    )

    ax.set_ylabel(ylabel)

    ax.set_xticks(gammas)


# ==================================================
# Load and validate measurements
# ==================================================

def load_data(path):

    artifact = json.loads(
        path.read_text()
    )

    assert artifact["experiment_id"] == (
        "E06_E11b_GAMMA_SWEEP"
    )

    rows = sorted(
        artifact["summary_by_gamma"],
        key=lambda row: row["gamma"],
    )

    gammas = [
        row["gamma"] for row in rows
    ]

    assert gammas == [1, 2, 4, 6, 8]

    assert len(artifact["paired_trials"]) == 25

    assert all(
        row["clean_target_equivalence"]
        and row["diagnostic_target_equivalence"]
        for row in rows
    )

    assert all(
        row["acceptance"]["acceptance_count_exact"]
        for row in rows
    )

    return artifact, rows, gammas


# ==================================================
# F03a: Clean end-to-end latency
# ==================================================

def plot_latency(rows, gammas, output_dir):

    ar = [
        r["autoregressive"][
            "mean_latency_ms_per_token"
        ]
        for r in rows
    ]

    sd = [
        r["speculative"][
            "mean_latency_ms_per_token"
        ]
        for r in rows
    ]

    ar_std = [
        r["autoregressive"][
            "std_latency_ms_per_token"
        ]
        for r in rows
    ]

    sd_std = [
        r["speculative"][
            "std_latency_ms_per_token"
        ]
        for r in rows
    ]

    fig, ax = plt.subplots(
        figsize=(5.8, 3.6),
        layout="constrained",
    )

    ax.errorbar(
        gammas,
        ar,
        yerr=ar_std,
        color=AR_COLOR,
        marker="s",
        linestyle="--",
        capsize=3,
        linewidth=1.5,
        label="Autoregressive",
    )

    ax.errorbar(
        gammas,
        sd,
        yerr=sd_std,
        color=SD_COLOR,
        marker="o",
        capsize=3,
        linewidth=1.8,
        label="Speculative",
    )

    setup_axis(
        ax,
        gammas,
        "Latency (ms/token)",
    )

    ax.legend(frameon=False)

    save_figure(
        fig,
        output_dir,
        "F03a_latency_vs_gamma",
    )


# ==================================================
# F03b: Primary speedup
# ==================================================

def plot_speedup(rows, gammas, output_dir):

    speedups = [
        r["speedup_ratio_of_means"]
        for r in rows
    ]

    fig, ax = plt.subplots(
        figsize=(5.8, 3.5),
        layout="constrained",
    )

    ax.axhline(
        1,
        color=NEUTRAL_COLOR,
        linestyle="--",
        linewidth=1,
        label="AR baseline",
    )

    ax.plot(
        gammas,
        speedups,
        color=SD_COLOR,
        marker="o",
        linewidth=1.8,
        label="Ratio-of-means speedup",
    )

    for gamma, speedup in zip(
        gammas, speedups
    ):

        ax.annotate(
            f"{speedup:.3f}x",
            (gamma, speedup),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    setup_axis(
        ax,
        gammas,
        "Speedup (AR / SD)",
    )

    ax.set_ylim(
        min(speedups + [1]) - 0.04,
        max(speedups + [1]) + 0.05,
    )

    ax.legend(frameon=False)

    save_figure(
        fig,
        output_dir,
        "F03b_speedup_vs_gamma",
    )


# ==================================================
# F03c: Derived average iteration cost
# ==================================================

def plot_iteration_cost(
    rows,
    gammas,
    output_dir,
):

    costs = [
        r["derived_average_sd_iteration_ms"]
        for r in rows
    ]

    fig, ax = plt.subplots(
        figsize=(5.8, 3.5),
        layout="constrained",
    )

    ax.plot(
        gammas,
        costs,
        marker="o",
        color=SD_COLOR,
        linewidth=1.8,
    )

    setup_axis(
        ax,
        gammas,
        "Derived cost per iteration (ms)",
    )

    ax.set_ylim(bottom=0)

    save_figure(
        fig,
        output_dir,
        "F03c_derived_iteration_cost",
    )


# ==================================================
# F06: Accepted-length distributions
# ==================================================

def plot_accepted_lengths(
    rows,
    gammas,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(6.5, 3.9),
        layout="constrained",
    )

    width = 0.15

    maximum = max(gammas)

    x = np.arange(maximum + 1)

    for index, row in enumerate(rows):

        gamma = row["gamma"]

        lengths = row["acceptance"][
            "accepted_lengths"
        ]

        assert all(
            value is not None
            for value in lengths
        )

        counts = np.bincount(
            lengths,
            minlength=maximum + 1,
        )

        frequencies = (
            counts / len(lengths)
        )

        offset = (
            index - (len(rows) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            frequencies,
            width=width,
            label=rf"$\gamma={gamma}$",
        )

    ax.set_xlabel(
        "Accepted tokens per iteration"
    )

    ax.set_ylabel(
        "Fraction of verification iterations"
    )

    ax.set_xticks(x)

    ax.set_ylim(bottom=0)

    ax.legend(
        frameon=False,
        ncol=3,
    )

    save_figure(
        fig,
        output_dir,
        "F06_accepted_length_distribution",
    )


# ==================================================
# F07a: Acceptance versus gamma
# ==================================================

def plot_acceptance(
    rows,
    gammas,
    output_dir,
):

    acceptance = [
        100 * r["acceptance"][
            "acceptance_rate"
        ]
        for r in rows
    ]

    full_acceptance = [
        100 * r["acceptance"][
            "full_acceptance_rate"
        ]
        for r in rows
    ]

    fig, ax = plt.subplots(
        figsize=(5.8, 3.5),
        layout="constrained",
    )

    ax.plot(
        gammas,
        acceptance,
        marker="o",
        color=SD_COLOR,
        linewidth=1.8,
        label="Candidate acceptance",
    )

    ax.plot(
        gammas,
        full_acceptance,
        marker="s",
        color=AR_COLOR,
        linestyle="--",
        label="Full proposal acceptance",
    )

    setup_axis(
        ax,
        gammas,
        "Acceptance rate (%)",
    )

    ax.set_ylim(0, 105)

    ax.legend(frameon=False)

    save_figure(
        fig,
        output_dir,
        "F07a_acceptance_vs_gamma",
    )


# ==================================================
# F07b: Accepted and unused candidates
# ==================================================

def plot_candidate_utilization(
    rows,
    gammas,
    output_dir,
):

    accepted = [
        r["acceptance"][
            "total_accepted_tokens"
        ]
        for r in rows
    ]

    unused = [
        r["acceptance"][
            "total_unaccepted_tokens"
        ]
        for r in rows
    ]

    positions = np.arange(
        len(gammas)
    )

    fig, ax = plt.subplots(
        figsize=(5.8, 3.6),
        layout="constrained",
    )

    ax.bar(
        positions,
        accepted,
        color=SD_COLOR,
        width=0.65,
        label="Accepted",
    )

    ax.bar(
        positions,
        unused,
        bottom=accepted,
        color=UNUSED_COLOR,
        width=0.65,
        label="Unaccepted",
    )

    ax.set_xticks(
        positions,
        gammas,
    )

    ax.set_xlabel(
        r"Speculation length $\gamma$"
    )

    ax.set_ylabel(
        "Total proposed draft tokens"
    )

    ax.legend(frameon=False)

    save_figure(
        fig,
        output_dir,
        "F07b_candidate_utilization",
    )


# ==================================================
# F07c: Effective generation progress
# ==================================================

def plot_effective_progress(
    rows,
    gammas,
    output_dir,
):

    accepted = [
        r["acceptance"][
            "mean_accepted_length"
        ]
        for r in rows
    ]

    emitted = [
        r["acceptance"][
            "effective_tokens_per_iteration"
        ]
        for r in rows
    ]

    fig, ax = plt.subplots(
        figsize=(5.8, 3.5),
        layout="constrained",
    )

    ax.plot(
        gammas,
        emitted,
        marker="o",
        color=SD_COLOR,
        linewidth=1.8,
        label="Emitted tokens",
    )

    ax.plot(
        gammas,
        accepted,
        marker="s",
        color=AR_COLOR,
        linestyle="--",
        label="Accepted draft tokens",
    )

    ax.axhline(
        1,
        color=NEUTRAL_COLOR,
        linestyle=":",
        label="AR progress",
    )

    setup_axis(
        ax,
        gammas,
        "Tokens per verification iteration",
    )

    ax.set_ylim(bottom=0)

    ax.legend(frameon=False)

    save_figure(
        fig,
        output_dir,
        "F07c_effective_progress",
    )


# ==================================================
# F07d: Target verification iterations
# ==================================================

def plot_verification_iterations(
    rows,
    gammas,
    output_dir,
):

    counts = [
        r["acceptance"][
            "verification_iterations"
        ]
        for r in rows
    ]

    fig, ax = plt.subplots(
        figsize=(5.8, 3.5),
        layout="constrained",
    )

    ax.bar(
        gammas,
        counts,
        width=0.65,
        color=SD_COLOR,
        label="Speculative verification",
    )

    ax.axhline(
        64,
        color=AR_COLOR,
        linestyle="--",
        label="AR generation iterations",
    )

    setup_axis(
        ax,
        gammas,
        "Generation / verification iterations",
    )

    ax.set_ylim(0, 70)

    ax.legend(frameon=False)

    save_figure(
        fig,
        output_dir,
        "F07d_verification_iterations",
    )


# ==================================================
# F14a: Individual paired speedup samples
# ==================================================

def plot_paired_speedups(
    rows,
    gammas,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(5.8, 3.6),
        layout="constrained",
    )

    positions = np.arange(
        len(gammas)
    )

    for position, row in zip(
        positions,
        rows,
    ):

        samples = np.array(
            row["paired_speedup_samples"]
        )

        jitter = np.linspace(
            -0.09,
            0.09,
            len(samples),
        )

        ax.scatter(
            position + jitter,
            samples,
            color=SD_COLOR,
            s=25,
            alpha=0.8,
        )

        ax.hlines(
            row["mean_paired_speedup"],
            position - 0.20,
            position + 0.20,
            color="black",
            linewidth=1.5,
        )

    ax.axhline(
        1,
        linestyle="--",
        color=NEUTRAL_COLOR,
        linewidth=1,
    )

    ax.set_xticks(
        positions,
        gammas,
    )

    ax.set_xlabel(
        r"Speculation length $\gamma$"
    )

    ax.set_ylabel(
        "Paired speedup (AR / SD)"
    )

    save_figure(
        fig,
        output_dir,
        "F14a_paired_speedup_distribution",
    )


# ==================================================
# Export numerical summary
# ==================================================

def export_csv(rows, output_path):

    records = []

    for row in rows:

        ar = row["autoregressive"]
        sd = row["speculative"]
        acceptance = row["acceptance"]

        records.append({

            "gamma": row["gamma"],

            "ar_mean_ms_per_token":
                ar["mean_latency_ms_per_token"],

            "ar_std_ms_per_token":
                ar["std_latency_ms_per_token"],

            "ar_cv_percent":
                ar["latency_cv_percent"],

            "sd_mean_ms_per_token":
                sd["mean_latency_ms_per_token"],

            "sd_std_ms_per_token":
                sd["std_latency_ms_per_token"],

            "sd_cv_percent":
                sd["latency_cv_percent"],

            "speedup_ratio_of_means":
                row["speedup_ratio_of_means"],

            "mean_paired_speedup":
                row["mean_paired_speedup"],

            "std_paired_speedup":
                row["std_paired_speedup"],

            "latency_reduction_percent":
                row["latency_reduction_percent"],

            "proposed_tokens":
                acceptance["total_proposed_tokens"],

            "accepted_tokens":
                acceptance["total_accepted_tokens"],

            "unaccepted_tokens":
                acceptance["total_unaccepted_tokens"],

            "emitted_tokens":
                acceptance["total_emitted_tokens"],

            "acceptance_rate":
                acceptance["acceptance_rate"],

            "full_acceptance_rate":
                acceptance["full_acceptance_rate"],

            "verification_iterations":
                acceptance["verification_iterations"],

            "effective_tokens_per_iteration":
                acceptance["effective_tokens_per_iteration"],

            "derived_iteration_cost_ms":
                row["derived_average_sd_iteration_ms"],

            "trials_faster_than_ar":
                sum(
                    x > 1
                    for x in row["paired_speedup_samples"]
                ),
        })

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0]),
        )

        writer.writeheader()

        writer.writerows(records)

    print("Saved:", output_path)


# ==================================================
# Main
# ==================================================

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

    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact, rows, gammas = load_data(
        args.artifact
    )

    print("===== FIGURE GENERATION =====")

    print("Artifact:", args.artifact)

    print(
        "Artifact SHA256:",
        hashlib.sha256(
            args.artifact.read_bytes()
        ).hexdigest(),
    )

    print(
        "Execution revision:",
        artifact["git_commit"],
    )

    print(
        "Matplotlib:",
        matplotlib.__version__,
    )

    print("Gammas:", gammas)

    plotters = [
        plot_latency,
        plot_speedup,
        plot_iteration_cost,
        plot_accepted_lengths,
        plot_acceptance,
        plot_candidate_utilization,
        plot_effective_progress,
        plot_verification_iterations,
        plot_paired_speedups,
    ]

    for plotter in plotters:

        plotter(
            rows,
            gammas,
            args.output_dir,
        )

    export_csv(
        rows,
        args.csv,
    )

    print("\n===== FINAL RESULT =====")

    print("Figure families:", len(plotters))
    print("PDF figures:", len(plotters))
    print("PNG figures:", len(plotters))
    print("CSV summary: GENERATED")
    print("Figure generation: PASS")


if __name__ == "__main__":
    main()
