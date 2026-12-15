"""Phase 3 scientific profiling figures."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.reference_store import file_sha256

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / (
    "results/profiling/component_sweep/"
    "component_sweep.json"
)

OUTPUT = ROOT / "figures/component_profiling"

EXPECTED_SHA = (
    "a95bef3b5b8fa62958a5b00fa8069df96"
    "ec2cd2073e73734fe369b4634425121"
)

GAMMAS = [1, 2, 4, 6, 8]

STAGES = [
    "candidate",
    "target_forward",
    "target_preparation",
    "post_forward",
]

LABELS = [
    "Draft candidate",
    "Target verification",
    "Target preparation",
    "Post-forward",
]

COLORS = [
    "#4477AA",
    "#228833",
    "#AA7744",
    "#AA99CC",
]


def save(fig, name):

    fig.tight_layout()

    for extension in ["pdf", "png"]:

        fig.savefig(
            OUTPUT / f"{name}.{extension}",
            dpi=250,
            bbox_inches="tight",
        )

    plt.close(fig)


def main():

    assert file_sha256(SOURCE) == EXPECTED_SHA

    artifact = json.loads(SOURCE.read_text())

    overall = {
        row["gamma"]: row

        for row in artifact["summary"]

        if row["dataset"] == "overall"
    }

    groups = defaultdict(list)

    for row in artifact["trials"]:

        groups[row["gamma"]].append(row)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # F04: stage-level bottleneck shift.

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4)
    )

    x = np.arange(len(GAMMAS))

    for ax, field, ylabel in [
        (
            axes[0],
            "component_cuda_ms_per_token",
            "CUDA ms / emitted token",
        ),
        (
            axes[1],
            "stage_cuda_fraction",
            "Measured stage share (%)",
        ),
    ]:

        bottom = np.zeros(len(GAMMAS))

        for stage, label, color in zip(
            STAGES, LABELS, COLORS
        ):

            values = np.array([
                overall[g][field][stage]
                for g in GAMMAS
            ])

            if field == "stage_cuda_fraction":

                values *= 100

            ax.bar(
                x,
                values,
                bottom=bottom,
                label=label,
                color=color,
                width=0.7,
            )

            bottom += values

        ax.set_xticks(x, GAMMAS)
        ax.set_xlabel("Speculation length")
        ax.set_ylabel(ylabel)

    axes[0].legend(
        frameon=False,
        fontsize=8,
    )

    save(fig, "F04_component_bottleneck_shift")

    # F07: acceptance versus useful progress.

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4)
    )

    for dataset, label, color in [
        ("overall", "Overall", "#333333"),
        ("humaneval", "HumanEval", "#4477AA"),
        ("gsm8k", "GSM8K", "#CC6677"),
        (
            "cnn_dailymail",
            "CNN/DailyMail",
            "#228833",
        ),
    ]:

        rows = {
            row["gamma"]: row

            for row in artifact["summary"]

            if row["dataset"] == dataset
        }

        axes[0].plot(
            GAMMAS,
            [
                100 * rows[g]["acceptance_rate"]
                for g in GAMMAS
            ],
            marker="o",
            label=label,
            color=color,
        )

        axes[1].plot(
            GAMMAS,
            [
                rows[g][
                    "effective_tokens_per_iteration"
                ]
                for g in GAMMAS
            ],
            marker="o",
            label=label,
            color=color,
        )

    axes[0].set_ylabel("Acceptance rate (%)")
    axes[1].set_ylabel("Emitted tokens / iteration")

    axes[0].set_ylim(0, 100)

    for ax in axes:

        ax.set_xlabel("Speculation length")
        ax.set_xticks(GAMMAS)

    axes[0].legend(
        frameon=False,
        fontsize=8,
    )

    save(fig, "F07_multidomain_acceptance_progress")

    # F12: iteration scaling and output length.

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4)
    )

    for stage, color, label in [
        ("candidate", "#4477AA", "Draft"),
        ("target_forward", "#228833", "Verification"),
    ]:

        for field, style, suffix in [
            (
                "first_iteration_components",
                "--",
                "first",
            ),
            (
                "cached_iteration_components",
                "-",
                "cached",
            ),
        ]:

            values = []

            for gamma in GAMMAS:

                ms = 0
                calls = 0

                for row in groups[gamma]:

                    data = row["profile"][
                        field
                    ].get(stage, {})

                    ms += data.get(
                        "cuda_stream_ms", 0
                    )

                    calls += data.get("calls", 0)

                values.append(ms / calls)

            axes[0].plot(
                GAMMAS,
                values,
                linestyle=style,
                marker="o",
                color=color,
                label=f"{label} ({suffix})",
            )

    for low, high, color in [
        (1, 8, "#CC6677"),
        (9, 63, "#4477AA"),
        (64, 64, "#228833"),
    ]:

        values = []

        for gamma in GAMMAS:

            rows = [
                row for row in groups[gamma]

                if low
                <= row["reference_output_tokens"]
                <= high
            ]

            values.append(np.mean([
                row["clean"]["latency_ms_per_token"]
                for row in rows
            ]))

        axes[1].plot(
            GAMMAS,
            values,
            marker="o",
            color=color,
            label=(
                f"{low}-{high} reference tokens"
                if low != high
                else f"{low} reference tokens"
            ),
        )

    axes[0].set_ylabel("CUDA ms / iteration")

    axes[1].set_ylabel("Mean clean ms / token")

    for ax in axes:

        ax.set_xlabel("Speculation length")

        ax.set_xticks(GAMMAS)

        ax.legend(
            frameon=False,
            fontsize=8,
        )

    save(fig, "F12_iteration_and_length_dependence")

    print("Phase 3 figure families generated: 3")

    for path in sorted(OUTPUT.glob("*")):

        print(file_sha256(path), path.relative_to(ROOT))


if __name__ == "__main__":

    main()
