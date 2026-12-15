"""Reproducible scientific analysis of E14/E15 and E14b/E15b."""

import csv
import json

from pathlib import Path
from collections import defaultdict

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT

from src.reference_store import (
    file_sha256,
    verify_record_checksum,
)


ROOT = PROJECT_ROOT

RESULTS = ROOT / "results/distillation"

OUTPUT = RESULTS / "analysis"

FIGURES = ROOT / "figures/distillation"

DOCS = ROOT / "docs"

SEED = 42

BOOTSTRAP_REPLICATES = 10000

CONDITIONS = ["A", "B1", "B2"]

LABELS = {
    "A": "Original",
    "B1": "Hard KD",
    "B2": "Hybrid KD",
}

COLORS = {
    "A": "#888888",
    "B1": "#4477AA",
    "B2": "#228833",
}

DOMAINS = [
    "humaneval",
    "gsm8k",
    "cnn_dailymail",
]

DOMAIN_LABELS = {
    "humaneval": "HumanEval",
    "gsm8k": "GSM8K",
    "cnn_dailymail": "CNN/DailyMail",
}

EXPECTED_ARTIFACTS = {
    "e15/distillation_evaluation.json":
        "0dcac6c0f38b71e43a79ac69da009942ee1d1b67cfb8f93d4670c7e0c1cb1ae0",

    "e15b/kd_variant_evaluation.json":
        "5ebdb61ae1c16f1191a151f3aeb074ebb8c76d4ec1893cc8426aa961b7c122f3",

    "student_training_summary.json":
        "a05c5416804595a1417bd20059129fe2773d922705f0a546611462b16ae4f4c2",

    "hybrid/student_training_summary.json":
        "568b4eeda8c1fe1da9b5ec8235d3642088c494b2dd68537fe04815ebae689fd4",

    "student_merge_summary.json":
        "ede55395131eaec736dafd6e972d16493253946ec12f0cc7b4b62ae371bdbf5c",

    "hybrid/student_merge_summary.json":
        "a6c4dae2f32d07d2debcc1baa8fa376be42385f38af0dcf1aec905c3f4168b4d",
}


def read_json(path):

    return json.loads(Path(path).read_text())


def write_json(path, value):

    Path(path).write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )


def overall(data, condition):

    return next(
        row for row in data["summary"][condition]
        if row["dataset"] == "overall"
    )


def domain(data, condition, dataset):

    return next(
        row for row in data["summary"][condition]
        if row["dataset"] == dataset
    )


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["pdf", "png"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def verify_artifacts():

    for filename, expected in EXPECTED_ARTIFACTS.items():

        path = RESULTS / filename

        actual = file_sha256(path)

        assert actual == expected, filename

        print("Artifact checksum: PASS", filename)


def group_trials(data):

    grouped = defaultdict(dict)

    for row in data["trials"]:

        verify_record_checksum(row)

        condition = row["condition"]

        prompt_id = row["identity"]["prompt_id"]

        repetition = row["repetition"]

        key = (prompt_id, repetition)

        assert key not in grouped[condition]

        assert row["profile_clean_match"]

        grouped[condition][key] = row

    conditions = list(grouped)

    keys = set(grouped[conditions[0]])

    assert len(keys) == 90

    for condition in conditions:

        assert set(grouped[condition]) == keys

    return grouped


def prompt_statistics(data):

    grouped = defaultdict(list)

    for row in data["trials"]:

        key = (
            row["identity"]["prompt_id"],
            row["condition"],
        )

        grouped[key].append(row)

    records = []

    for (prompt_id, condition), rows in sorted(
        grouped.items()
    ):

        assert len(rows) == 3

        assert {
            row["repetition"] for row in rows
        } == {1, 2, 3}

        clean = [
            row["clean"]
            for row in rows
        ]

        acceptance = [
            row["profile"]["acceptance"]["summary"]
            for row in rows
        ]

        emitted = sum(
            row["generated_tokens"]
            for row in clean
        )

        proposed = sum(
            row["total_proposed_tokens"]
            for row in acceptance
        )

        accepted = sum(
            row["total_accepted_tokens"]
            for row in acceptance
        )

        iterations = sum(
            row["verification_iterations"]
            for row in acceptance
        )

        wall_ms = 1000 * sum(
            row["wall_time_seconds"]
            for row in clean
        )

        records.append({
            "prompt_id": prompt_id,

            "dataset":
                rows[0]["identity"]["dataset"],

            "condition": condition,

            "reference_output_tokens":
                rows[0]["reference_output_tokens"],

            "emitted_tokens": emitted,

            "proposed_tokens": proposed,

            "accepted_tokens": accepted,

            "verification_iterations": iterations,

            "total_wall_ms": wall_ms,

            "mean_ms_per_token": float(np.mean([
                row["latency_ms_per_token"]
                for row in clean
            ])),

            "pooled_ms_per_token":
                wall_ms / emitted,

            "acceptance_rate": (
                accepted / proposed
                if proposed else None
            ),

            "reference_matches": sum(
                row["clean_reference_match"]
                for row in rows
            ),
        })

    return records


def bootstrap_comparison(
    records,
    baseline,
    treatment,
    dataset="overall",
):

    a = {
        row["prompt_id"]: row

        for row in records

        if row["condition"] == baseline

        and (
            dataset == "overall"
            or row["dataset"] == dataset
        )
    }

    b = {
        row["prompt_id"]: row

        for row in records

        if row["condition"] == treatment

        and (
            dataset == "overall"
            or row["dataset"] == dataset
        )
    }

    assert set(a) == set(b)

    ids = sorted(a)

    domains = (
        DOMAINS
        if dataset == "overall"
        else [dataset]
    )

    strata = [
        np.array([
            i for i, prompt_id in enumerate(ids)
            if a[prompt_id]["dataset"] == d
        ])

        for d in domains
    ]

    fields = [
        "total_wall_ms",
        "emitted_tokens",
        "proposed_tokens",
        "accepted_tokens",
        "verification_iterations",
        "mean_ms_per_token",
    ]

    av = np.array([
        [a[prompt_id][field] for field in fields]
        for prompt_id in ids
    ], dtype=np.float64)

    bv = np.array([
        [b[prompt_id][field] for field in fields]
        for prompt_id in ids
    ], dtype=np.float64)

    def metrics(indices):

        x = av[indices].sum(axis=0)

        y = bv[indices].sum(axis=0)

        pooled_a = x[0] / x[1]

        pooled_b = y[0] / y[1]

        return np.array([
            pooled_a / pooled_b,

            100 * (1 - pooled_b / pooled_a),

            x[5] / y[5],

            100 * (
                y[3] / y[2]
                - x[3] / x[2]
            ),

            y[1] / y[4] - x[1] / x[4],
        ])

    names = [
        "pooled_speedup",
        "pooled_latency_reduction_percent",
        "mean_latency_speedup",
        "acceptance_change_percentage_points",
        "effective_tokens_per_iteration_change",
    ]

    point = metrics(np.arange(len(ids)))

    rng = np.random.default_rng(SEED)

    samples = []

    for _ in range(BOOTSTRAP_REPLICATES):

        indices = np.concatenate([
            rng.choice(
                stratum,
                size=len(stratum),
                replace=True,
            )

            for stratum in strata
        ])

        samples.append(metrics(indices))

    samples = np.asarray(samples)

    low, high = np.percentile(
        samples,
        [2.5, 97.5],
        axis=0,
    )

    return {
        "baseline": baseline,

        "treatment": treatment,

        "dataset": dataset,

        "unique_prompts": len(ids),

        "bootstrap_replicates":
            BOOTSTRAP_REPLICATES,

        "seed": SEED,

        "resampling_unit": "paired_prompt",

        "stratified_by_domain": True,

        "metrics": {
            name: {
                "estimate": float(point[i]),

                "ci95_low": float(low[i]),

                "ci95_high": float(high[i]),
            }

            for i, name in enumerate(names)
        },

        "prompts_faster": sum(
            b[prompt_id]["mean_ms_per_token"]
            < a[prompt_id]["mean_ms_per_token"]

            for prompt_id in ids
        ),

        "prompts_slower": sum(
            b[prompt_id]["mean_ms_per_token"]
            > a[prompt_id]["mean_ms_per_token"]

            for prompt_id in ids
        ),
    }


def training_figures():

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 6),
        sharex="col",
    )

    configurations = [
        (
            "Hard KD",
            RESULTS / "student_training_history.json",
            COLORS["B1"],
        ),
        (
            "Hybrid KD",
            RESULTS / "hybrid/student_training_history.json",
            COLORS["B2"],
        ),
    ]

    for col, (name, path, color) in enumerate(
        configurations
    ):

        history = read_json(path)

        train = [
            row for row in history
            if "loss" in row
        ]

        valid = [
            row for row in history
            if "eval_loss" in row
        ]

        axes[0, col].plot(
            [row["step"] for row in train],
            [row["loss"] for row in train],
            color=color,
            linewidth=1,
        )

        axes[1, col].plot(
            [row["step"] for row in valid],
            [row["eval_loss"] for row in valid],
            color=color,
            marker="o",
            linewidth=1.2,
        )

        axes[0, col].set_title(name)

        axes[0, col].set_ylabel("Training loss")

        axes[1, col].set_ylabel("Validation loss")

        axes[1, col].set_xlabel("Optimizer step")

        for ax in axes[:, col]:

            ax.grid(alpha=0.2)

    fig.suptitle(
        "Distillation training trajectories "
        "(different objectives)"
    )

    save_figure(fig, "F08_distillation_training")


def comparison_figures(data, records, bootstrap):

    # F09: Overall and domain-level KD results.

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4),
    )

    datasets = DOMAINS + ["overall"]

    ticks = np.arange(len(datasets))

    width = 0.25

    for j, condition in enumerate(CONDITIONS):

        entries = [
            domain(data, condition, dataset)
            for dataset in datasets
        ]

        axes[0].bar(
            ticks + (j - 1) * width,

            [
                100 * row["acceptance_rate"]
                for row in entries
            ],

            width,

            label=LABELS[condition],

            color=COLORS[condition],
        )

        axes[1].bar(
            ticks + (j - 1) * width,

            [
                row["pooled_clean_wall_ms_per_token"]
                for row in entries
            ],

            width,

            label=LABELS[condition],

            color=COLORS[condition],
        )

    axes[0].set_ylabel("Acceptance rate (%)")

    axes[1].set_ylabel("Pooled latency (ms/token)")

    axes[0].set_ylim(0, 100)

    for ax in axes:

        ax.set_xticks(ticks)

        ax.set_xticklabels(
            [
                DOMAIN_LABELS.get(d, "Overall")
                for d in datasets
            ],
            rotation=15,
        )

        ax.legend(frameon=False)

        ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "F09_kd_acceptance_latency")

    # F10: Nonoverlapping component breakdown.

    fig, ax = plt.subplots(figsize=(7, 4))

    stages = [
        ("candidate", "Candidate"),
        ("target_forward", "Verification"),
        ("target_preparation", "Preparation"),
        ("post_forward", "Post-forward"),
    ]

    stage_colors = [
        "#4477AA",
        "#D29B45",
        "#999999",
        "#66AA99",
    ]

    bottom = np.zeros(3)

    for (stage, label), color in zip(
        stages,
        stage_colors,
    ):

        values = np.array([
            overall(data, condition)[
                "component_cuda_ms_per_token"
            ][stage]

            for condition in CONDITIONS
        ])

        ax.bar(
            [LABELS[c] for c in CONDITIONS],
            values,
            bottom=bottom,
            label=label,
            color=color,
        )

        bottom += values

    ax.set_ylabel("CUDA stream ms/emitted token")

    ax.legend(frameon=False)

    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "F10_kd_component_breakdown")

    # F11: Paired prompt-level speedup distributions.

    lookup = {
        (
            row["condition"],
            row["prompt_id"],
        ): row

        for row in records
    }

    ids = sorted({
        row["prompt_id"]
        for row in records
    })

    fig, ax = plt.subplots(figsize=(8, 4))

    values = []

    for condition in ["B1", "B2"]:

        values.append([
            lookup["A", prompt_id]["mean_ms_per_token"]
            /
            lookup[condition, prompt_id]["mean_ms_per_token"]

            for prompt_id in ids
        ])

    boxes = ax.boxplot(
        values,
        tick_labels=["Hard KD", "Hybrid KD"],
        patch_artist=True,
    )

    for patch, condition in zip(
        boxes["boxes"],
        ["B1", "B2"],
    ):

        patch.set_facecolor(COLORS[condition])

        patch.set_alpha(0.6)

    ax.axhline(
        1,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_ylabel("Prompt-level mean-latency speedup")

    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "F11_kd_prompt_speedup")

    # F11b: Paired bootstrap intervals.

    fig, ax = plt.subplots(figsize=(8, 4))

    entries = [
        row for row in bootstrap
        if row["dataset"] == "overall"
    ]

    for i, row in enumerate(entries):

        metric = row["metrics"]["pooled_speedup"]

        estimate = metric["estimate"]

        ax.errorbar(
            estimate,
            i,

            xerr=[[
                max(0, estimate - metric["ci95_low"])
            ], [
                max(0, metric["ci95_high"] - estimate)
            ]],

            fmt="o",

            color="#4477AA",

            capsize=4,
        )

    ax.set_yticks(range(len(entries)))

    ax.set_yticklabels([
        f"{row['baseline']} → {row['treatment']}"
        for row in entries
    ])

    ax.axvline(
        1,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlabel(
        "Pooled speedup (95% paired bootstrap CI)"
    )

    ax.grid(axis="x", alpha=0.2)

    save_figure(fig, "F11b_kd_bootstrap_intervals")


def main():

    for directory in [OUTPUT, FIGURES, DOCS]:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    verify_artifacts()

    e15 = read_json(
        RESULTS / "e15/distillation_evaluation.json"
    )

    e15b = read_json(
        RESULTS / "e15b/kd_variant_evaluation.json"
    )

    assert e15["status"] == "completed"

    assert e15b["status"] == "completed"

    assert e15["completed_generations"] == 360

    assert e15b["completed_generations"] == 540

    grouped15 = group_trials(e15)

    grouped15b = group_trials(e15b)

    assert set(grouped15) == {"A", "B"}

    assert set(grouped15b) == set(CONDITIONS)

    assert set(grouped15["A"]) == set(grouped15b["A"])

    # Current experiment: all conditions must agree
    # with the frozen reference for the analysis.

    assert all(
        row["clean_reference_match"]
        and row["profile_reference_match"]

        for row in e15["trials"] + e15b["trials"]
    )

    records15 = prompt_statistics(e15)

    records15b = prompt_statistics(e15b)

    assert len(records15) == 60

    assert len(records15b) == 90

    for name, records in [
        ("e15_prompt_summary.csv", records15),
        ("e15b_prompt_summary.csv", records15b),
    ]:

        with (OUTPUT / name).open(
            "w",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(records[0]),
            )

            writer.writeheader()

            writer.writerows(records)

    bootstrap15 = [
        bootstrap_comparison(
            records15,
            "A",
            "B",
            dataset,
        )

        for dataset in ["overall"] + DOMAINS
    ]

    bootstrap15b = [
        bootstrap_comparison(
            records15b,
            a,
            b,
            dataset,
        )

        for a, b in [
            ("A", "B1"),
            ("A", "B2"),
            ("B1", "B2"),
        ]

        for dataset in ["overall"] + DOMAINS
    ]

    reproducibility = {}

    for name, old_condition, new_condition in [
        ("original", "A", "A"),
        ("hard_kd", "B", "B1"),
    ]:

        old = overall(e15, old_condition)

        new = overall(e15b, new_condition)

        reproducibility[name] = {}

        for metric in [
            "acceptance_rate",
            "effective_tokens_per_iteration",
            "total_iterations",
            "total_proposed_tokens",
            "total_accepted_tokens",
            "total_emitted_tokens",
            "pooled_clean_wall_ms_per_token",
            "clean_mean_ms_per_token",
        ]:

            reproducibility[name][metric] = {
                "E15": old[metric],
                "E15b": new[metric],
                "change": new[metric] - old[metric],
            }

    training_figures()

    comparison_figures(
        e15b,
        records15b,
        bootstrap15b,
    )

    report = {
        "analysis_id": "phase4_distillation_analysis",

        "status": "completed",

        "bootstrap_method": {
            "replicates": BOOTSTRAP_REPLICATES,

            "seed": SEED,

            "unit": "prompt",

            "paired": True,

            "stratified_by_domain": True,

            "interval": "percentile_95",
        },

        "E15_summary": e15["summary"],

        "E15b_summary": e15b["summary"],

        "E15_bootstrap": bootstrap15,

        "E15b_bootstrap": bootstrap15b,

        "reproducibility": reproducibility,

        "source_artifacts": EXPECTED_ARTIFACTS,

        "limitations": [
            "Purposively selected 30-prompt workload.",
            "Intervals are conditional on this workload.",
            "No universal greedy-equivalence guarantee.",
            "KD variants use different micro-batches.",
            "Checkpoint-selection objectives differ.",
            "Selected checkpoints differ in training step.",
            "Teacher labels use FP16; hybrid logits use BF16.",
            "No stochastic KD comparison in Phase 4.",
            "No model selection using E15b alone.",
        ],

        "final_factorial_draft_selection": "pending",
    }

    report_path = OUTPUT / "scientific_analysis.json"

    write_json(report_path, report)

    # Compact tracked manifest, with analysis embedded.

    manifest = {
        "phase": 4,

        "status": "scientific_analysis_completed",

        "analysis_source_sha256":
            file_sha256(Path(__file__)),

        "scientific_analysis_sha256":
            file_sha256(report_path),

        "scientific_analysis": report,

        "derived_artifacts": {
            str(path.relative_to(ROOT)): {
                "sha256": file_sha256(path),

                "bytes": path.stat().st_size,
            }

            for path in sorted(
                list(OUTPUT.glob("*.csv"))
                + list(OUTPUT.glob("*.json"))
                + list(FIGURES.glob("*.pdf"))
                + list(FIGURES.glob("*.png"))
            )
        },

        "figure_visual_inspection_completed": False,

        "backup_completed": False,

        "final_draft_selection_completed": False,
    }

    manifest_path = DOCS / "distillation_manifest.json"

    write_json(manifest_path, manifest)

    print("\n===== E15b PAIRED BOOTSTRAP =====")

    print(json.dumps([
        row for row in bootstrap15b
        if row["dataset"] == "overall"
    ], indent=2))

    print("\n===== HISTORICAL REPRODUCIBILITY =====")

    print(json.dumps(
        reproducibility,
        indent=2,
    ))

    print(
        "\nScientific analysis:",
        report_path.relative_to(ROOT),
    )

    print(
        "Manifest:",
        manifest_path.relative_to(ROOT),
    )

    print(
        "Manifest SHA256:",
        file_sha256(manifest_path),
    )

    print("Phase 4 scientific analysis: COMPLETE")


if __name__ == "__main__":
    main()
