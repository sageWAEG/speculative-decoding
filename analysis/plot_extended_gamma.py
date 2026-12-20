"""Publication figures for the supplemental gamma sweep."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.config import PROJECT_ROOT
from src.reference_store import file_sha256


ROOT = PROJECT_ROOT

SOURCE = (
    ROOT / "results/factorial/e21b/analysis"
    / "extended_gamma_analysis.json"
)

EXPECTED_SHA256 = (
    "a9a38537e2fe5d24eaa29fd0d3b6db847"
    "0558fbffd539987125cca4b354bd79a"
)

OUTPUT = ROOT / "figures/factorial/e21b"

assert file_sha256(SOURCE) == EXPECTED_SHA256

data = json.loads(SOURCE.read_text())

OUTPUT.mkdir(parents=True, exist_ok=True)

GAMMAS = [8, 10, 12, 16]

STYLES = {
    "C": {
        "color": "#4477AA",
        "marker": "o",
        "label": "Execution optimization",
    },
    "D": {
        "color": "#228833",
        "marker": "s",
        "label": "Combined optimization",
    },
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def plot_metric(ax, subset, metric):

    for condition, style in STYLES.items():

        rows = [
            subset["conditions"][condition][str(g)][metric]
            for g in GAMMAS
        ]

        y = np.array([r["estimate"] for r in rows])
        low = np.array([r["ci95_low"] for r in rows])
        high = np.array([r["ci95_high"] for r in rows])

        ax.errorbar(
            GAMMAS,
            y,
            yerr=np.vstack([y - low, high - y]),
            linewidth=1.6,
            capsize=3,
            markersize=5,
            **style,
        )

    ax.set_xticks(GAMMAS)
    ax.set_xlabel("Speculation length")
    ax.grid(axis="y", alpha=0.2)


def save(fig, name):

    for extension in ["pdf", "png"]:

        path = OUTPUT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
        )

        print(path)
        print("SHA256:", file_sha256(path))

    plt.close(fig)


full = data["full_workload"]
common = data["common_correct_workload"]

# Figure 1: absolute latency on the full workload.

fig, axes = plt.subplots(
    1, 2,
    figsize=(8.5, 3.4),
    constrained_layout=True,
)

plot_metric(axes[0], full, "pooled_latency")
plot_metric(axes[1], full, "mean_latency")

axes[0].set_title("Pooled latency")
axes[1].set_title("Equal-request mean latency")

for ax in axes:
    ax.set_ylabel("Latency (ms/token)")

axes[0].legend(frameon=False, fontsize=8)

save(fig, "F23_extended_gamma_latency")


# Figure 2: relative performance and uncertainty.

fig, axes = plt.subplots(
    2, 2,
    figsize=(8.5, 6.4),
    constrained_layout=True,
)

for row, subset, label in [
    (0, full, "Full workload (90 prompts)"),
    (1, common, "Common-correct (88 prompts)"),
]:

    plot_metric(
        axes[row, 0],
        subset,
        "pooled_speedup_vs_gamma8",
    )

    plot_metric(
        axes[row, 1],
        subset,
        "mean_speedup_vs_gamma8",
    )

    axes[row, 0].set_title(f"{label}: pooled")
    axes[row, 1].set_title(f"{label}: mean")

    for ax in axes[row]:

        ax.axhline(
            1.0,
            color="gray",
            linestyle="--",
            linewidth=1,
        )

        ax.set_ylabel("Speedup relative to gamma 8")

axes[0, 0].legend(frameon=False, fontsize=8)

save(fig, "F24_extended_gamma_bootstrap")

print("Extended gamma figures: COMPLETE")
