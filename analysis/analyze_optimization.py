"""E19: Scientific analysis of matched A/B/C/D experiments."""

import csv
import json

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

SOURCE = (
    ROOT / "results/optimization/e18"
    / "matched_optimization.json"
)

OUTPUT = ROOT / "results/optimization/analysis"

FIGURES = ROOT / "figures/optimization"

EXPECTED_SHA = (
    "d4717d221f64f28e3b5f0492ab027182"
    "ce113e62568f5ac9cbbf219d4d220bfe"
)

CONDITIONS = ["A", "B", "C", "D"]

DATASETS = [
    "cnn_dailymail",
    "gsm8k",
    "humaneval",
]

LABELS = [
    "Original",
    "Hard KD",
    "CUDA Graph",
    "Combined",
]

COLORS = [
    "#888888",
    "#4477AA",
    "#DDAA33",
    "#228833",
]

STAGES = [
    "candidate",
    "target_preparation",
    "target_forward",
    "post_forward",
]

SEED = 42
N_BOOTSTRAP = 10000


def group_trials(rows):

    grouped = defaultdict(
        lambda: defaultdict(dict)
    )

    identities = {}

    for row in rows:

        verify_record_checksum(row)

        identity = row["identity"]

        pid = identity["prompt_id"]

        condition = row["condition"]

        repetition = row["repetition"]

        assert repetition not in (
            grouped[pid][condition]
        )

        grouped[pid][condition][repetition] = row

        if pid in identities:
            assert identities[pid] == identity

        identities[pid] = identity

    for pid, group in grouped.items():

        assert set(group) == set(CONDITIONS)

        for condition in CONDITIONS:

            assert set(group[condition]) == {
                1, 2, 3,
            }

    return grouped, identities


def build_arrays(grouped, identities):

    prompt_ids = sorted(grouped)

    n = len(prompt_ids)

    # Shape: prompt x condition.
    wall_ms = np.zeros((n, 4))

    emitted = np.zeros((n, 4))

    request_mean = np.zeros((n, 4))

    proposed = np.zeros((n, 4))

    accepted = np.zeros((n, 4))

    iterations = np.zeros((n, 4))

    stage_ms = np.zeros((n, 4, 4))

    draft_ms = np.zeros((n, 4))

    graph_ms = np.zeros((n, 4))

    graph_calls = np.zeros((n, 4))

    reference_matches = np.zeros(
        (n, 4),
        dtype=np.int64,
    )

    common_correct = np.ones(n, dtype=bool)

    datasets = []

    for i, pid in enumerate(prompt_ids):

        datasets.append(
            identities[pid]["dataset"]
        )

        for j, condition in enumerate(CONDITIONS):

            rows = list(
                grouped[pid][condition].values()
            )

            latencies = []

            for row in rows:

                clean = row["clean"]

                profile = row["profile"]

                acceptance = profile[
                    "acceptance"
                ]["summary"]

                wall_ms[i, j] += (
                    clean["wall_time_seconds"] * 1000
                )

                emitted[i, j] += (
                    clean["generated_tokens"]
                )

                latencies.append(
                    clean["latency_ms_per_token"]
                )

                assert row["profile_clean_match"]

                common_correct[i] &= (
                    row["clean_reference_match"]
                    and row["profile_reference_match"]
                )

                reference_matches[i, j] += int(
                    row["clean_reference_match"]
                )

                proposed[i, j] += acceptance[
                    "total_proposed_tokens"
                ]

                accepted[i, j] += acceptance[
                    "total_accepted_tokens"
                ]

                iterations[i, j] += profile[
                    "iterations"
                ]

                components = profile["components"]

                for k, stage in enumerate(STAGES):

                    stage_ms[i, j, k] += (
                        components[stage][
                            "cuda_stream_ms"
                        ]
                    )

                draft_ms[i, j] += components.get(
                    "draft_forward", {}
                ).get("cuda_stream_ms", 0.0)

                graph_ms[i, j] += components.get(
                    "draft_graph_replay", {}
                ).get("cuda_stream_ms", 0.0)

                graph_calls[i, j] += (
                    row["graph_decode_calls"]
                )

            request_mean[i, j] = np.mean(
                latencies
            )

    assert np.all(emitted > 0)

    return {
        "prompt_ids": prompt_ids,
        "datasets": np.asarray(datasets),
        "wall_ms": wall_ms,
        "emitted": emitted,
        "request_mean": request_mean,
        "proposed": proposed,
        "accepted": accepted,
        "iterations": iterations,
        "stage_ms": stage_ms,
        "draft_ms": draft_ms,
        "graph_ms": graph_ms,
        "graph_calls": graph_calls,
        "reference_matches": reference_matches,
        "common_correct": common_correct,
    }


def factorial_metrics(latency):

    a, b, c, d = map(float, latency)

    return {
        "A_latency": a,
        "B_latency": b,
        "C_latency": c,
        "D_latency": d,

        "KD_speedup": a / b,

        "optimization_speedup": a / c,

        "optimization_after_KD_speedup": b / d,

        "KD_after_optimization_speedup": c / d,

        "combined_speedup": a / d,

        "combined_latency_reduction_percent":
            100 * (1 - d / a),

        "optimization_saving_original": a - c,

        "optimization_saving_distilled": b - d,

        "additive_interaction_ms_per_token":
            (b - d) - (a - c),

        "multiplicative_interaction_ratio":
            b * c / (a * d),
    }


def metrics(arrays, indices):

    emitted = arrays["emitted"][
        indices
    ].sum(axis=0)

    wall = arrays["wall_ms"][
        indices
    ].sum(axis=0)

    pooled = wall / emitted

    mean = arrays["request_mean"][
        indices
    ].mean(axis=0)

    stage = arrays["stage_ms"][
        indices
    ].sum(axis=0)

    stage_per_token = (
        stage / emitted[:, None]
    )

    stage_fraction = (
        stage / stage.sum(axis=1, keepdims=True)
    )

    accepted = arrays["accepted"][
        indices
    ].sum(axis=0)

    proposed = arrays["proposed"][
        indices
    ].sum(axis=0)

    iterations = arrays["iterations"][
        indices
    ].sum(axis=0)

    rate = accepted / proposed

    progress = emitted / iterations

    candidate = stage_per_token[:, 0]

    target = stage_per_token[:, 2]

    output = {}

    for name, values in [
        ("pooled", pooled),
        ("mean", mean),
    ]:

        for key, value in (
            factorial_metrics(values).items()
        ):

            output[f"{name}.{key}"] = value

    for j, condition in enumerate(CONDITIONS):

        output[
            f"{condition}.acceptance_rate"
        ] = float(rate[j])

        output[
            f"{condition}.effective_progress"
        ] = float(progress[j])

        for k, stage_name in enumerate(STAGES):

            output[
                f"{condition}.{stage_name}_ms_per_token"
            ] = float(stage_per_token[j, k])

            output[
                f"{condition}.{stage_name}_share"
            ] = float(stage_fraction[j, k])

        output[
            f"{condition}.target_minus_candidate_share_pp"
        ] = float(
            100 * (
                stage_fraction[j, 2]
                - stage_fraction[j, 0]
            )
        )

    output["KD_acceptance_gain_pp"] = float(
        100 * (rate[1] - rate[0])
    )

    output["KD_after_graph_acceptance_gain_pp"] = (
        float(100 * (rate[3] - rate[2]))
    )

    output["A_to_C_candidate_speedup"] = float(
        candidate[0] / candidate[2]
    )

    output["B_to_D_candidate_speedup"] = float(
        candidate[1] / candidate[3]
    )

    output["A_to_C_target_speedup"] = float(
        target[0] / target[2]
    )

    output["B_to_D_target_speedup"] = float(
        target[1] / target[3]
    )

    return output


def bootstrap(arrays, indices):

    estimate = metrics(arrays, indices)

    names = list(estimate)

    rng = np.random.default_rng(SEED)

    strata = [
        indices[
            arrays["datasets"][indices] == dataset
        ]

        for dataset in DATASETS
    ]

    strata = [
        group for group in strata
        if len(group)
    ]

    samples = np.empty(
        (N_BOOTSTRAP, len(names)),
        dtype=np.float64,
    )

    for i in range(N_BOOTSTRAP):

        draw = np.concatenate([
            rng.choice(
                group,
                size=len(group),
                replace=True,
            )

            for group in strata
        ])

        values = metrics(arrays, draw)

        samples[i] = [
            values[name] for name in names
        ]

    lower, upper = np.percentile(
        samples,
        [2.5, 97.5],
        axis=0,
    )

    return {
        name: {
            "estimate": float(estimate[name]),
            "ci95_low": float(lower[j]),
            "ci95_high": float(upper[j]),
        }

        for j, name in enumerate(names)
    }


def write_prompt_summary(arrays):

    path = OUTPUT / "e18_prompt_summary.csv"

    rows = []

    for i, pid in enumerate(
        arrays["prompt_ids"]
    ):

        latency = (
            arrays["wall_ms"][i]
            / arrays["emitted"][i]
        )

        row = {
            "prompt_id": pid,

            "dataset":
                arrays["datasets"][i],

            "common_correct":
                bool(arrays["common_correct"][i]),
        }

        row.update(
            factorial_metrics(latency)
        )

        for j, condition in enumerate(CONDITIONS):

            row[f"{condition}_reference_matches"] = (
                int(arrays["reference_matches"][i, j])
            )

            row[f"{condition}_graph_calls"] = (
                int(arrays["graph_calls"][i, j])
            )

        rows.append(row)

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)

    return rows


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["pdf", "png"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def make_figures(stats, arrays, prompt_rows):

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # F12a: End-to-end latency and throughput.

    fig, ax = plt.subplots(
        figsize=(6.6, 3.6)
    )

    values = [
        stats[f"pooled.{c}_latency"]["estimate"]
        for c in CONDITIONS
    ]

    errors = [
        [
            v - stats[
                f"pooled.{c}_latency"
            ]["ci95_low"]

            for c, v in zip(CONDITIONS, values)
        ],
        [
            stats[
                f"pooled.{c}_latency"
            ]["ci95_high"] - v

            for c, v in zip(CONDITIONS, values)
        ],
    ]

    bars = ax.bar(
        CONDITIONS,
        values,
        color=COLORS,
        yerr=errors,
        capsize=4,
        width=0.65,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9,
    )

    ax.set_ylabel("Pooled latency (ms/token)")

    ax.set_xticks(
        range(4),
        [f"{c}\n{label}" for c, label in zip(
            CONDITIONS, LABELS
        )],
    )

    ax.set_ylim(
        0,
        max(
            v + e
            for v, e in zip(values, errors[1])
        ) * 1.16,
    )

    save_figure(
        fig,
        "F12a_factorial_latency",
    )

    # F12b: Absolute and relative component costs.

    stage_totals = arrays["stage_ms"].sum(axis=0)

    emitted = arrays["emitted"].sum(axis=0)

    stage_values = (
        stage_totals / emitted[:, None]
    )

    shares = (
        stage_totals
        / stage_totals.sum(axis=1, keepdims=True)
        * 100
    )

    stage_colors = [
        "#4477AA",
        "#BBBBBB",
        "#DDAA33",
        "#66CC99",
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9.2, 3.7),
    )

    for ax, values, ylabel in [
        (
            axes[0],
            stage_values,
            "CUDA stage time (ms/token)",
        ),
        (
            axes[1],
            shares,
            "Measured stage-time share (%)",
        ),
    ]:

        bottom = np.zeros(4)

        for k, stage in enumerate(STAGES):

            ax.bar(
                CONDITIONS,
                values[:, k],
                bottom=bottom,
                color=stage_colors[k],
                label=stage.replace("_", " "),
                width=0.65,
            )

            bottom += values[:, k]

        ax.set_ylabel(ylabel)

    axes[0].set_title("Absolute component cost")

    axes[1].set_title("Bottleneck distribution")

    axes[1].set_ylim(0, 100)

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=4,
        frameon=False,
    )

    save_figure(
        fig,
        "F12b_bottleneck_migration",
    )

    # F13: Paired-bootstrap speedup intervals.

    effects = [
        ("KD_speedup", "A to B: KD"),
        ("optimization_speedup", "A to C: Graph"),
        (
            "optimization_after_KD_speedup",
            "B to D: Graph after KD",
        ),
        (
            "KD_after_optimization_speedup",
            "C to D: KD after graph",
        ),
        ("combined_speedup", "A to D: Combined"),
    ]

    fig, ax = plt.subplots(
        figsize=(6.8, 3.8)
    )

    for i, (metric, label) in enumerate(effects):

        for aggregation, offset, color in [
            ("pooled", -0.12, "#4477AA"),
            ("mean", 0.12, "#DDAA33"),
        ]:

            value = stats[
                f"{aggregation}.{metric}"
            ]

            point = value["estimate"]

            ax.errorbar(
                point,
                i + offset,
                xerr=[[
                    point - value["ci95_low"]
                ], [
                    value["ci95_high"] - point
                ]],
                fmt="o",
                color=color,
                capsize=3,
                label=(
                    aggregation
                    if i == 0 else None
                ),
            )

    ax.axvline(
        1.0,
        linestyle="--",
        color="gray",
        linewidth=1,
    )

    ax.set_yticks(
        range(len(effects)),
        [label for _, label in effects],
    )

    ax.invert_yaxis()

    ax.set_xlabel("Latency speedup (x)")

    ax.legend(frameon=False)

    save_figure(
        fig,
        "F13_factorial_speedup_intervals",
    )

    # F14: Additive and multiplicative interaction.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(8.8, 3.3),
    )

    for ax, metric, null, xlabel in [
        (
            axes[0],
            "additive_interaction_ms_per_token",
            0,
            "Additive interaction (ms/token)",
        ),
        (
            axes[1],
            "multiplicative_interaction_ratio",
            1,
            "Multiplicative interaction ratio",
        ),
    ]:

        for i, aggregation in enumerate(
            ["pooled", "mean"]
        ):

            value = stats[
                f"{aggregation}.{metric}"
            ]

            point = value["estimate"]

            ax.errorbar(
                point,
                i,
                xerr=[[
                    point - value["ci95_low"]
                ], [
                    value["ci95_high"] - point
                ]],
                fmt="o",
                capsize=4,
                color="#4477AA",
            )

        ax.axvline(
            null,
            color="gray",
            linestyle="--",
        )

        ax.set_yticks(
            [0, 1],
            ["Pooled", "Mean"],
        )

        ax.set_ylim(-0.6, 1.6)

        ax.invert_yaxis()

        ax.set_xlabel(xlabel)

    save_figure(
        fig,
        "F14_factorial_interaction",
    )

    # F15: Prompt-level combined speedup.

    fig, ax = plt.subplots(
        figsize=(7.0, 3.8)
    )

    for dataset, color in zip(
        DATASETS,
        ["#4477AA", "#DDAA33", "#228833"],
    ):

        rows = sorted(
            [
                row for row in prompt_rows
                if row["dataset"] == dataset
            ],
            key=lambda x: x["A_latency"],
        )

        ax.scatter(
            [row["A_latency"] for row in rows],
            [row["combined_speedup"] for row in rows],
            label=dataset,
            color=color,
            s=32,
            alpha=0.85,
        )

    ax.axhline(
        1.0,
        linestyle="--",
        color="gray",
    )

    ax.set_xlabel(
        "Original latency (ms/token)"
    )

    ax.set_ylabel(
        "Combined speedup (x)"
    )

    ax.set_xscale("log")

    ax.legend(frameon=False)

    save_figure(
        fig,
        "F15_prompt_level_combined_speedup",
    )


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    assert file_sha256(SOURCE) == EXPECTED_SHA

    data = json.loads(SOURCE.read_text())

    assert data["status"] == "completed"

    assert data["completed_trials"] == 360

    assert data["completed_generations"] == 720

    grouped, identities = group_trials(
        data["trials"]
    )

    assert len(grouped) == 30

    arrays = build_arrays(
        grouped,
        identities,
    )

    indices = np.arange(len(grouped))

    common = indices[
        arrays["common_correct"]
    ]

    overall = bootstrap(
        arrays,
        indices,
    )

    common_correct = (
        overall
        if np.array_equal(indices, common)
        else bootstrap(arrays, common)
    )

    # Domain-level descriptive effects.

    domain_results = {}

    for dataset in DATASETS:

        selected = indices[
            arrays["datasets"] == dataset
        ]

        domain_results[dataset] = {
            "prompts": len(selected),
            "metrics": metrics(
                arrays,
                selected,
            ),
        }

    prompt_rows = write_prompt_summary(
        arrays
    )

    make_figures(
        overall,
        arrays,
        prompt_rows,
    )

    consistency = {}

    for condition in CONDITIONS:

        selected = [
            row for row in data["trials"]
            if row["condition"] == condition
        ]

        consistency[condition] = {
            "clean_reference_matches": sum(
                row["clean_reference_match"]
                for row in selected
            ),

            "profile_reference_matches": sum(
                row["profile_reference_match"]
                for row in selected
            ),

            "profile_clean_matches": sum(
                row["profile_clean_match"]
                for row in selected
            ),

            "graph_decode_calls": sum(
                row["graph_decode_calls"]
                for row in selected
            ),
        }

    prompt_wins = {
        "KD_faster_than_A": sum(
            row["KD_speedup"] > 1
            for row in prompt_rows
        ),

        "Graph_faster_than_A": sum(
            row["optimization_speedup"] > 1
            for row in prompt_rows
        ),

        "Combined_faster_than_A": sum(
            row["combined_speedup"] > 1
            for row in prompt_rows
        ),

        "Combined_faster_than_Graph": sum(
            row["KD_after_optimization_speedup"] > 1
            for row in prompt_rows
        ),

        "negative_additive_interaction": sum(
            row["additive_interaction_ms_per_token"] < 0
            for row in prompt_rows
        ),
    }

    # Confirm analysis aggregation reproduces
    # the original E18 point estimates.

    for aggregation in ["pooled", "mean"]:

        expected = data["factorial_effects"][
            aggregation
        ]["combined_speedup"]

        actual = overall[
            f"{aggregation}.combined_speedup"
        ]["estimate"]

        assert np.isclose(
            expected,
            actual,
            rtol=1e-10,
        )

    report = {
        "analysis_id": "E19",

        "source_sha256": file_sha256(SOURCE),

        "bootstrap": {
            "replicates": N_BOOTSTRAP,
            "seed": SEED,
            "unit": "prompt_cluster",
            "stratified_by": "dataset",
            "interval": "percentile_95",
            "multiplicity_adjustment": False,
        },

        "prompts": len(indices),

        "common_correct_prompts": len(common),

        "all_prompt_intervals": overall,

        "common_correct_intervals":
            common_correct,

        "domain_results": domain_results,

        "prompt_wins": prompt_wins,

        "agreement": consistency,

        "limitations": [
            "Purposively selected 30-prompt workload.",
            "One GPU allocation.",
            "Three repetitions per condition and prompt.",
            "Graph initialization excluded from primary latency.",
            "Static cache and graph candidate scheduling jointly constitute the optimization.",
            "Confidence intervals are conditional on workload and do not capture allocation-level variation.",
            "Exact agreement on this workload does not establish universal equivalence.",
        ],
    }

    path = OUTPUT / "scientific_analysis.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("===== E19 POOLED LATENCY =====")

    print(json.dumps({
        key: value

        for key, value in overall.items()

        if key.startswith("pooled.")
    }, indent=2))

    print("\n===== E19 MEAN LATENCY =====")

    print(json.dumps({
        key: value

        for key, value in overall.items()

        if key.startswith("mean.")
    }, indent=2))

    print("\n===== BOTTLENECK MIGRATION =====")

    print(json.dumps({
        key: value

        for key, value in overall.items()

        if (
            "target_minus_candidate" in key
            or "candidate_speedup" in key
            or "target_speedup" in key
        )
    }, indent=2))

    print("\n===== DOMAIN RESULTS =====")

    print(json.dumps({
        dataset: {
            key: value

            for key, value in entry["metrics"].items()

            if key.startswith("pooled.")
        }

        for dataset, entry in domain_results.items()
    }, indent=2))

    print("\n===== PROMPT WINS =====")

    print(json.dumps(
        prompt_wins,
        indent=2,
    ))

    print("\n===== GENERATED FIGURES =====")

    for figure in sorted(FIGURES.iterdir()):

        print(
            figure.name,
            figure.stat().st_size,
        )

    print("\nArtifact:", path)

    print("Artifact SHA256:", file_sha256(path))

    print("E19 scientific analysis: COMPLETE")


if __name__ == "__main__":
    main()
