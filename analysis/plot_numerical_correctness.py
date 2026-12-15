"""Generate F16 numerical correctness investigation figures.

All experimental measurements are derived from verified
E24-series artifacts and the numerical correctness manifest.

CPU-only. No inference or model loading is performed.
"""

import csv
import hashlib
import json
import subprocess

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "docs/numerical_correctness_manifest.json"

OUTPUT = ROOT / "figures/numerical_correctness"

DERIVED_MANIFEST = (
    ROOT / "docs/numerical_correctness_derived_manifest.json"
)

EXPECTED_MANIFEST_SHA256 = (
    "ce366b3afdc929ab0b05fb4aadb0e712"
    "2b8cd14606f9b2228864af55570f95db"
)

CONFIGURATIONS = [
    ("E24", "BF16 SDPA g=4"),
    ("E24b", "BF16 SDPA g=4 repeat"),
    ("E24d-1", "BF16 SDPA g=1"),
    ("E24d-2", "BF16 eager g=4"),
    ("E24e", "FP16 SDPA g=4"),
    ("E24e-repeat", "FP16 SDPA g=4 repeat"),
]

BLUE = "#4477AA"
RED = "#CC6677"
GREEN = "#228833"
ORANGE = "#AA7744"
GRAY = "#999999"

GENERATED_FILES = []


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def descriptor(path):

    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def save_figure(fig, name):

    for extension in ["pdf", "png"]:

        path = OUTPUT / f"{name}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white",
        )

        assert path.stat().st_size > 0

        GENERATED_FILES.append(path)

        print("Generated:", path.relative_to(ROOT))

    plt.close(fig)


def prompt_label(row):

    dataset = row["dataset"]

    if dataset == "humaneval":

        return "HE/" + row["prompt_id"].split("/")[-1]

    if dataset == "gsm8k":

        return "GSM/" + row["prompt_id"].split(":")[-1]

    return f"CNN ({row['input_tokens']})"


def load_verified_manifest():

    assert sha256(MANIFEST) == EXPECTED_MANIFEST_SHA256

    manifest = json.loads(MANIFEST.read_text())

    assert len(manifest["registered_artifacts"]) == 9

    for entry in manifest["registered_artifacts"]:

        path = ROOT / entry["path"]

        assert sha256(path) == entry["sha256"]

        print(entry["registration_id"], "raw checksum: PASS")

    configurations = manifest["configuration_results"]

    reference = configurations["E24"]["prompt_results"]

    identities = [
        row["prompt_id"]
        for row in reference
    ]

    assert len(identities) == len(set(identities)) == 9

    for evidence_id, _ in CONFIGURATIONS:

        configuration = configurations[evidence_id]

        rows = configuration["prompt_results"]

        assert [
            row["prompt_id"]
            for row in rows
        ] == identities

        for row in rows:

            ar = row["ar_latency_ms_per_token"]
            sd = row["sd_latency_ms_per_token"]

            assert np.isfinite(ar) and ar > 0
            assert np.isfinite(sd) and sd > 0

            assert np.isclose(
                row["speedup"],
                ar / sd,
                rtol=1e-9,
                atol=1e-12,
            )

        assert sum(
            row["exact_equivalence"]
            for row in rows
        ) == configuration["exact_equivalence_pairs"]

    assert [
        configurations[name]["exact_equivalence_pairs"]
        for name, _ in CONFIGURATIONS
    ] == [4, 4, 5, 5, 9, 9]

    return manifest


# --------------------------------------------------
# F16a: Original BF16 speedup and correctness
# --------------------------------------------------

def plot_original_bf16(configurations):

    rows = configurations["E24"]["prompt_results"]

    labels = [
        prompt_label(row)
        for row in rows
    ]

    speeds = [
        row["speedup"]
        for row in rows
    ]

    colors = [
        BLUE if row["exact_equivalence"] else RED
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.5))

    y = np.arange(len(rows))

    bars = ax.barh(
        y,
        speeds,
        color=colors,
        edgecolor="white",
    )

    for bar, row in zip(bars, rows):

        if not row["exact_equivalence"]:

            bar.set_hatch("//")

    ax.set_yticks(y, labels)

    ax.invert_yaxis()

    ax.axvline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    for i, value in enumerate(speeds):

        ax.text(
            value + 0.025,
            i,
            f"{value:.3f}x",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(
        0,
        max(speeds) + 0.25,
    )

    ax.set_xlabel("AR / SD latency per generated token")

    ax.set_title("BF16 pilot: speedup and output equivalence")

    ax.legend(
        handles=[
            Patch(
                facecolor=BLUE,
                label="Exact token equivalence",
            ),
            Patch(
                facecolor=RED,
                hatch="//",
                label="Different generated sequence",
            ),
        ],
        loc="lower right",
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        "F16a_bf16_speedup_correctness",
    )


# --------------------------------------------------
# F16b: Numerical configuration correctness matrix
# --------------------------------------------------

def plot_correctness_matrix(configurations):

    selected = [
        ("E24", "BF16\nSDPA g=4"),
        ("E24d-1", "BF16\nSDPA g=1"),
        ("E24d-2", "BF16\neager g=4"),
        ("E24e", "FP16\nSDPA g=4"),
    ]

    matrix = np.asarray([
        [
            int(row["exact_equivalence"])
            for row in configurations[
                evidence_id
            ]["prompt_results"]
        ]
        for evidence_id, _ in selected
    ]).T

    rows = configurations["E24"]["prompt_results"]

    labels = [
        prompt_label(row)
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(6.4, 5.2))

    ax.imshow(
        matrix,
        cmap=ListedColormap([RED, GREEN]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    column_labels = [
        f"{label}\n({matrix[:, i].sum()}/9)"
        for i, (_, label) in enumerate(selected)
    ]

    ax.set_xticks(
        np.arange(len(selected)),
        column_labels,
    )

    ax.set_yticks(
        np.arange(len(rows)),
        labels,
    )

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                "Match" if matrix[i, j] else "Mismatch",
                ha="center",
                va="center",
                color="white",
                fontsize=8,
            )

    ax.set_xticks(
        np.arange(-0.5, matrix.shape[1], 1),
        minor=True,
    )

    ax.set_yticks(
        np.arange(-0.5, matrix.shape[0], 1),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=1,
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    ax.tick_params(
        which="major",
        length=0,
    )

    ax.set_title("Exact greedy equivalence across configurations")

    save_figure(
        fig,
        "F16b_configuration_correctness_matrix",
    )


# --------------------------------------------------
# Extract actual first-divergence diagnostics
# --------------------------------------------------

def diagnostic_position(manifest, prompt_id, position):

    rows = manifest["score_diagnostics"]["results"]

    matches = [
        row
        for row in rows
        if row["prompt_id"] == prompt_id
    ]

    assert len(matches) == 1

    row = matches[0]

    assert row["ar_historical_output_match"]
    assert row["sd_historical_output_match"]

    positions = [
        item
        for item in row["positions"]
        if item["position"] == position
    ]

    assert len(positions) == 1

    return positions[0]


# --------------------------------------------------
# F16c: Measured target-logit preference reversal
# --------------------------------------------------

def plot_preference_reversal(manifest):

    position = diagnostic_position(
        manifest,
        "humaneval:HumanEval/129",
        1,
    )

    ar_token = position["ar_emitted_token"]
    sd_token = position["sd_emitted_token"]

    assert ar_token != sd_token

    data = position["logits"]

    ar = data["autoregressive"]
    sd = data["speculative"]

    tokens = [ar_token, sd_token]

    fig, ax = plt.subplots(figsize=(5.0, 3.7))

    for token, color in zip(tokens, [BLUE, RED]):

        values = [
            ar["competing_token_scores"][str(token)],
            sd["competing_token_scores"][str(token)],
        ]

        ax.plot(
            [0, 1],
            values,
            marker="o",
            markersize=7,
            linewidth=2.0,
            color=color,
            label=f"Token {token}",
        )

        ax.annotate(
            f"{values[0]:.4f}",
            (0, values[0]),
            xytext=(-8, 8),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=color,
        )

        ax.annotate(
            f"{values[1]:.4f}",
            (1, values[1]),
            xytext=(8, 8),
            textcoords="offset points",
            ha="left",
            fontsize=9,
            color=color,
        )

    ar_margin = (
        ar["competing_token_scores"][str(ar_token)]
        - ar["competing_token_scores"][str(sd_token)]
    )

    sd_margin = (
        sd["competing_token_scores"][str(ar_token)]
        - sd["competing_token_scores"][str(sd_token)]
    )

    assert ar_margin == 0.0625

    assert sd_margin == -0.0625

    ax.set_xticks(
        [0, 1],
        ["Autoregressive", "Speculative"],
    )

    ax.set_xlim(-0.35, 1.35)

    ax.set_ylim(15.0, 15.19)

    ax.set_ylabel("Raw target logit")

    ax.set_title("HumanEval/129: first divergence (index 1)")

    ax.legend(loc="upper center", ncol=2)

    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        "F16c_target_logit_preference_reversal",
    )


# --------------------------------------------------
# F16d: Argmax stability margin and bound
# --------------------------------------------------

def plot_stability_bound(manifest):

    cases = [
        (
            "humaneval:HumanEval/129",
            "HE/129\nMismatch",
        ),
        (
            "humaneval:HumanEval/146",
            "HE/146\nMatch",
        ),
    ]

    margins = []

    thresholds = []

    for prompt_id, _ in cases:

        position = diagnostic_position(
            manifest,
            prompt_id,
            1,
        )

        data = position["logits"]

        margin = data[
            "autoregressive"
        ]["top_two_margin"]

        epsilon = data[
            "difference"
        ]["max_absolute_difference"]

        margins.append(margin)

        thresholds.append(2 * epsilon)

    assert margins[0] < thresholds[0]

    assert margins[1] > thresholds[1]

    x = np.arange(len(cases))

    width = 0.32

    fig, ax = plt.subplots(figsize=(5.3, 3.8))

    bars1 = ax.bar(
        x - width / 2,
        margins,
        width,
        color=BLUE,
        label="AR top-two margin",
    )

    bars2 = ax.bar(
        x + width / 2,
        thresholds,
        width,
        color=ORANGE,
        label="2 × max logit difference",
    )

    ax.bar_label(
        bars1,
        fmt="%.4f",
        padding=3,
        fontsize=9,
    )

    ax.bar_label(
        bars2,
        fmt="%.4f",
        padding=3,
        fontsize=9,
    )

    ax.set_xticks(
        x,
        [label for _, label in cases],
    )

    ax.set_ylim(
        0,
        max(margins + thresholds) * 1.28,
    )

    ax.set_ylabel("Logit units")

    ax.set_title("Sufficient argmax-stability condition")

    ax.legend(loc="upper left")

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "F16d_argmax_stability_bound",
    )


# --------------------------------------------------
# F16e: FP16 cross-node speedup repeatability
# --------------------------------------------------

def plot_fp16_repeatability(configurations):

    original = configurations[
        "E24e"
    ]["prompt_results"]

    repeat = configurations[
        "E24e-repeat"
    ]["prompt_results"]

    assert all(
        row["exact_equivalence"]
        for row in original + repeat
    )

    x = np.arange(len(original))

    width = 0.36

    first = [
        row["speedup"]
        for row in original
    ]

    second = [
        row["speedup"]
        for row in repeat
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.0))

    ax.bar(
        x - width / 2,
        first,
        width,
        color=BLUE,
        label="Original FP16",
    )

    ax.bar(
        x + width / 2,
        second,
        width,
        color=ORANGE,
        label="Repeated FP16",
    )

    ax.axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks(
        x,
        [
            prompt_label(row)
            for row in original
        ],
        rotation=35,
        ha="right",
    )

    ax.set_ylim(
        0,
        max(first + second) * 1.22,
    )

    ax.set_ylabel("Latency-per-token speedup")

    ax.set_title("FP16 exact-equivalence speedup across nodes")

    ax.legend(loc="upper right")

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "F16e_fp16_speedup_repeatability",
    )


# --------------------------------------------------
# F16f: Maximum GPU allocation
# --------------------------------------------------

def plot_peak_memory(configurations):

    selected = [
        ("E24", "BF16 SDPA g=4"),
        ("E24d-1", "BF16 SDPA g=1"),
        ("E24d-2", "BF16 eager g=4"),
        ("E24e", "FP16 SDPA g=4"),
    ]

    memory = [
        configurations[name][
            "maximum_peak_allocated_gib"
        ]
        for name, _ in selected
    ]

    fig, ax = plt.subplots(figsize=(6.7, 3.6))

    y = np.arange(len(selected))

    bars = ax.barh(
        y,
        memory,
        color=[BLUE, BLUE, BLUE, GREEN],
    )

    ax.set_yticks(
        y,
        [label for _, label in selected],
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 40)

    ax.bar_label(
        bars,
        fmt="%.3f GiB",
        padding=4,
        fontsize=9,
    )

    ax.set_xlabel("Maximum peak allocated GPU memory (GiB)")

    ax.set_title("GPU memory across numerical configurations")

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        "F16f_configuration_peak_memory",
    )


# --------------------------------------------------
# Numerical CSV summary
# --------------------------------------------------

def write_summary_csv(configurations):

    path = OUTPUT / "numerical_correctness_summary.csv"

    fields = [
        "evidence_id",
        "precision",
        "attention_implementation",
        "gamma",
        "prompt_id",
        "dataset",
        "input_tokens",
        "ar_output_tokens",
        "sd_output_tokens",
        "exact_equivalence",
        "first_mismatch",
        "ar_matches_original_bf16_ar",
        "sd_matches_original_bf16_ar",
        "ar_latency_ms_per_token",
        "sd_latency_ms_per_token",
        "speedup",
        "ar_peak_allocated_gib",
        "sd_peak_allocated_gib",
    ]

    rows = []

    for evidence_id, _ in CONFIGURATIONS:

        config = configurations[evidence_id]

        for prompt in config["prompt_results"]:

            combined = {
                **prompt,
                "evidence_id": evidence_id,
                "precision": config["precision"],
                "attention_implementation":
                    config["attention_implementation"],
                "gamma": config["gamma"],
            }

            rows.append({
                field: combined[field]
                for field in fields
            })

    assert len(rows) == 54

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        writer.writerows(rows)

    GENERATED_FILES.append(path)

    print("CSV rows:", len(rows))

    return path


# --------------------------------------------------
# Derived-artifact registration
# --------------------------------------------------

def write_derived_manifest(manifest):

    pdfs = [
        descriptor(path)
        for path in GENERATED_FILES
        if path.suffix == ".pdf"
    ]

    pngs = [
        descriptor(path)
        for path in GENERATED_FILES
        if path.suffix == ".png"
    ]

    csvs = [
        descriptor(path)
        for path in GENERATED_FILES
        if path.suffix == ".csv"
    ]

    assert len(pdfs) == 6

    assert len(pngs) == 6

    assert len(csvs) == 1

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        text=True,
    ).strip()

    result = {
        "manifest_version": 1,

        "evidence_series": "E24",

        "classification":
            "numerical_correctness_derived_analysis",

        "generated_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "analysis_git_commit": commit,

        "analysis_git_status": status,

        "source_manifest": descriptor(MANIFEST),

        "plotting_implementation": descriptor(
            Path(__file__).resolve()
        ),

        "source_artifacts": [
            {
                "registration_id": row["registration_id"],
                "path": row["path"],
                "sha256": row["sha256"],
            }
            for row in manifest["registered_artifacts"]
        ],

        "software": {
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
        },

        "derived_artifacts": {
            "pdf_figures": pdfs,
            "png_figures": pngs,
            "summary_csv": csvs,
        },

        "validation": {
            "source_artifacts_verified": 9,
            "figure_families": 6,
            "pdf_files": 6,
            "png_files": 6,
            "csv_files": 1,
            "csv_rows": 54,
            "speedup_values_verified": 54,
            "gpu_execution": False,
            "model_weights_loaded": False,
            "figure_visual_inspection_complete": False,
        },

        "limitations": [
            "Diagnostic figures reuse nine selected prompts.",
            "Repeated runs are not independent workload samples.",
            "BF16 and FP16 timings are not pooled.",
            "Mismatching BF16 speedups are not correctness-preserving.",
            "No confidence intervals are estimated from these diagnostic trials.",
            "The stability condition is sufficient rather than necessary.",
            "Peak allocated memory is not total device memory usage.",
            "Visual inspection remains pending.",
        ],

        "regeneration_command": (
            "python analysis/plot_numerical_correctness.py"
        ),
    }

    DERIVED_MANIFEST.write_text(
        json.dumps(
            result,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        "Derived manifest:",
        DERIVED_MANIFEST.relative_to(ROOT),
    )

    print(
        "Derived manifest SHA256:",
        sha256(DERIVED_MANIFEST),
    )


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = load_verified_manifest()

    configurations = manifest["configuration_results"]

    plot_original_bf16(configurations)

    plot_correctness_matrix(configurations)

    plot_preference_reversal(manifest)

    plot_stability_bound(manifest)

    plot_fp16_repeatability(configurations)

    plot_peak_memory(configurations)

    write_summary_csv(configurations)

    write_derived_manifest(manifest)

    print("\n===== FINAL RESULT =====")

    print("Figure families: 6")
    print("PDF files: 6")
    print("PNG files: 6")
    print("CSV rows: 54")
    print("Source artifacts verified: 9")
    print("GPU execution: NOT PERFORMED")
    print("Model loading: NOT PERFORMED")
    print("Numerical correctness figure generation: PASS")


if __name__ == "__main__":
    main()
