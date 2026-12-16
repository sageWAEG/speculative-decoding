"""E25: Paired factorial and gamma-sensitivity statistics."""

import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT
from src.reference_store import file_sha256

ROOT = PROJECT_ROOT
OUTPUT = ROOT / "results/factorial/analysis"
FIGURES = ROOT / "figures/factorial"

CONDITIONS = ["A", "B", "C", "D"]
GAMMAS = [1, 2, 4, 6, 8]

BOOTSTRAPS = 10000
SEED = 42

COLORS = {
    "A": "#888888",
    "B": "#4477AA",
    "C": "#DDAA33",
    "D": "#228833",
}

EXPECTED = {
    "workload_analysis.json":
        "4133b2c5913a46c6a76a1072444a2acbf"
        "8700529d2d0d493c60c4b1bf8da554c",

    "correctness_analysis.json":
        "2c7384f86026be32b9c0d613824e63cb0"
        "ae49bf2e4ba687c4523a0582890fe3f",

    "cost_model_dataset.json":
        "527eef1920cf1f457559aef0ce9f468d7"
        "ebe1f01fb28c00b96ed44e3e5c46042",
}

STAGES = [
    "candidate",
    "target_preparation",
    "target_forward",
    "post_forward",
]


def load_inputs():

    for filename, expected in EXPECTED.items():

        assert file_sha256(
            OUTPUT / filename
        ) == expected, filename

    correctness = json.loads(
        (OUTPUT / "correctness_analysis.json").read_text()
    )

    trials = pd.read_csv(
        OUTPUT / "factorial_trials.csv"
    )

    assert len(trials) == 9000

    return trials, correctness


def interval(point, samples):

    samples = np.asarray(samples)

    assert np.isfinite(samples).all()

    low, high = np.quantile(
        samples, [0.025, 0.975]
    )

    return {
        "estimate": float(point),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def factorial(latency):

    # Last axis is configuration A/B/C/D.
    a, b, c, d = np.moveaxis(latency, -1, 0)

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


def make_arrays(df, gammas):

    identities = (
        df[["prompt_id", "dataset"]]
        .drop_duplicates()
        .sort_values(["dataset", "prompt_id"])
        .reset_index(drop=True)
    )

    pids = identities["prompt_id"].tolist()

    shape = (len(pids), len(gammas), 4)

    columns = [
        "wall_ms",
        "generated_tokens",
        "latency_ms_per_token",
    ]

    if df["iterations"].notna().all():

        columns += [
            "iterations",
            "proposed_tokens",
            "accepted_tokens",
        ]

        columns += [
            f"{name}_cuda_ms"
            for name in STAGES
        ]

    arrays = {
        name: np.zeros(shape, dtype=np.float64)
        for name in columns
    }

    index = {
        pid: i
        for i, pid in enumerate(pids)
    }

    for (pid, gamma, condition), group in df.groupby([
        "prompt_id", "gamma", "condition"
    ]):

        assert len(group) == 3

        i = index[pid]
        j = gammas.index(gamma)
        c = CONDITIONS.index(condition)

        for name in columns:

            if name == "latency_ms_per_token":

                value = group[name].mean()

            else:

                value = group[name].sum()

            arrays[name][i, j, c] = value

    assert (arrays["generated_tokens"] > 0).all()

    assert len(df) == len(pids) * len(gammas) * 4 * 3

    return arrays, identities


def bootstrap_weights(identities):

    rng = np.random.default_rng(SEED)

    n = len(identities)

    weights = np.zeros(
        (BOOTSTRAPS, n),
        dtype=np.float64,
    )

    for dataset in identities["dataset"].unique():

        idx = np.flatnonzero(
            identities["dataset"].to_numpy() == dataset
        )

        size = len(idx)

        # Multinomial counts are equivalent to
        # sampling prompt indices with replacement.

        weights[:, idx] = rng.multinomial(
            size,
            np.full(size, 1 / size),
            size=BOOTSTRAPS,
        )

    return weights


def aggregate(arrays, weights=None):

    output = {}

    for name, values in arrays.items():

        if weights is None:

            output[name] = values.sum(axis=0)

        else:

            shape = values.shape

            flattened = values.reshape(shape[0], -1)

            output[name] = (
                weights @ flattened
            ).reshape(
                len(weights), shape[1], shape[2]
            )

    return output


def bootstrap_analysis(df, gammas):

    arrays, identities = make_arrays(df, gammas)

    weights = bootstrap_weights(identities)

    point = aggregate(arrays)

    sampled = aggregate(arrays, weights)

    n = len(identities)

    pooled = point["wall_ms"] / point["generated_tokens"]

    pooled_boot = (
        sampled["wall_ms"] / sampled["generated_tokens"]
    )

    mean = point["latency_ms_per_token"] / n

    mean_boot = sampled["latency_ms_per_token"] / n

    report = {
        "prompts": n,
        "trials": len(df),
        "domain_counts": {
            k: int(v)
            for k, v in
            identities["dataset"].value_counts().items()
        },
        "by_gamma": {},
    }

    for j, gamma in enumerate(gammas):

        result = {}

        for name, values, samples in [
            ("pooled", pooled, pooled_boot),
            ("mean", mean, mean_boot),
        ]:

            effects = factorial(values[j])

            boot_effects = factorial(samples[:, j, :])

            result[name] = {
                key: interval(value, boot_effects[key])
                for key, value in effects.items()
            }

        if "iterations" in point:

            stage_total = sum(
                point[f"{s}_cuda_ms"]
                for s in STAGES
            )

            stage_boot = sum(
                sampled[f"{s}_cuda_ms"]
                for s in STAGES
            )

            component_results = {}

            for c, condition in enumerate(CONDITIONS):

                target_minus_candidate = 100 * (
                    point["target_forward_cuda_ms"]
                    - point["candidate_cuda_ms"]
                ) / stage_total

                target_minus_candidate_boot = 100 * (
                    sampled["target_forward_cuda_ms"]
                    - sampled["candidate_cuda_ms"]
                ) / stage_boot

                progress = (
                    point["generated_tokens"]
                    / point["iterations"]
                )

                progress_boot = (
                    sampled["generated_tokens"]
                    / sampled["iterations"]
                )

                acceptance = (
                    point["accepted_tokens"]
                    / point["proposed_tokens"]
                )

                acceptance_boot = (
                    sampled["accepted_tokens"]
                    / sampled["proposed_tokens"]
                )

                component_results[condition] = {
                    "target_minus_candidate_share_pp":
                        interval(
                            target_minus_candidate[j, c],
                            target_minus_candidate_boot[:, j, c],
                        ),

                    "effective_progress":
                        interval(
                            progress[j, c],
                            progress_boot[:, j, c],
                        ),

                    "acceptance_rate":
                        interval(
                            acceptance[j, c],
                            acceptance_boot[:, j, c],
                        ),
                }

            result["components"] = component_results

        report["by_gamma"][str(gamma)] = result

    if len(gammas) > 1:

        report["gamma_selection"] = {}

        for name, values, samples in [
            ("pooled", pooled, pooled_boot),
            ("mean", mean, mean_boot),
        ]:

            best = np.argmin(values, axis=0)

            sampled_best = np.argmin(samples, axis=1)

            minima = values.min(axis=0)

            sampled_minima = samples.min(axis=1)

            entries = {}

            for c, condition in enumerate(CONDITIONS):

                fixed_index = best[c]

                entries[condition] = {
                    "best_tested_gamma":
                        gammas[fixed_index],

                    "best_tested_latency":
                        float(minima[c]),

                    "bootstrap_selection_frequency": {
                        str(gamma): float(
                            (sampled_best[:, c] == j).mean()
                        )

                        for j, gamma in enumerate(gammas)
                    },

                    "latency_differences_vs_point_best": {
                        str(gamma): interval(
                            values[j, c]
                            - values[fixed_index, c],

                            samples[:, j, c]
                            - samples[:, fixed_index, c],
                        )

                        for j, gamma in enumerate(gammas)
                    },
                }

            report["gamma_selection"][name] = {
                "conditions": entries,

                "best_to_best_combined_speedup":
                    interval(
                        minima[0] / minima[3],

                        sampled_minima[:, 0]
                        / sampled_minima[:, 3],
                    ),

                "fixed_point_optima_combined_speedup":
                    interval(
                        values[best[0], 0]
                        / values[best[3], 3],

                        samples[:, best[0], 0]
                        / samples[:, best[3], 3],
                    ),

                "best_to_best_latency_reduction_percent":
                    interval(
                        100 * (1 - minima[3] / minima[0]),

                        100 * (
                            1
                            - sampled_minima[:, 3]
                            / sampled_minima[:, 0]
                        ),
                    ),
            }

    return report


def save_figure(fig, name):

    fig.tight_layout()

    for ext in ["pdf", "png"]:

        fig.savefig(
            FIGURES / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def make_figures(report, cost_summary):

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    # Full benchmark factorial estimates.

    full = report["E20"]["all_prompts"]["by_gamma"]["4"]

    metrics = [
        "KD_speedup",
        "optimization_speedup",
        "optimization_after_KD_speedup",
        "KD_after_optimization_speedup",
        "combined_speedup",
    ]

    labels = [
        "KD",
        "Graph",
        "Graph after KD",
        "KD after graph",
        "Combined",
    ]

    fig, ax = plt.subplots(figsize=(7, 3.8))

    for i, (aggregation, color) in enumerate([
        ("pooled", "#4477AA"),
        ("mean", "#DDAA33"),
    ]):

        values = [
            full[aggregation][key]
            for key in metrics
        ]

        point = np.array([
            v["estimate"] for v in values
        ])

        low = np.array([
            v["ci95_low"] for v in values
        ])

        high = np.array([
            v["ci95_high"] for v in values
        ])

        y = np.arange(len(metrics)) + (i - .5) * .23

        ax.hlines(y, low, high, color=color)

        ax.plot(
            point, y, "o",
            color=color,
            label=aggregation,
        )

    ax.axvline(1, linestyle="--", color="gray")

    ax.set_yticks(np.arange(len(labels)), labels)

    ax.invert_yaxis()

    ax.set_xlabel("Speedup (x)")

    ax.legend(frameon=False)

    save_figure(fig, "F18a_full_factorial_intervals")

    # E21 latency curves and pointwise intervals.

    sweep = report["E21"]["all_prompts"]["by_gamma"]

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.8)
    )

    for ax, aggregation in zip(
        axes, ["pooled", "mean"]
    ):

        for condition in CONDITIONS:

            entries = [
                sweep[str(g)][aggregation][
                    f"{condition}_latency"
                ]
                for g in GAMMAS
            ]

            point = [r["estimate"] for r in entries]
            low = [r["ci95_low"] for r in entries]
            high = [r["ci95_high"] for r in entries]

            ax.plot(
                GAMMAS, point,
                marker="o",
                color=COLORS[condition],
                label=condition,
            )

            ax.fill_between(
                GAMMAS, low, high,
                color=COLORS[condition],
                alpha=.12,
            )

        ax.set_xticks(GAMMAS)
        ax.set_xlabel("Speculation length")
        ax.set_ylabel("Latency (ms/token)")
        ax.set_title(aggregation.capitalize())

    axes[0].legend(frameon=False)

    save_figure(fig, "F18b_gamma_latency_intervals")

    # Interaction uncertainty across gamma.

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.8)
    )

    for ax, metric, null, ylabel in [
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
            "Multiplicative interaction",
        ),
    ]:

        rows = [
            sweep[str(g)]["pooled"][metric]
            for g in GAMMAS
        ]

        point = [r["estimate"] for r in rows]
        low = [r["ci95_low"] for r in rows]
        high = [r["ci95_high"] for r in rows]

        ax.vlines(GAMMAS, low, high, color="#4477AA")

        ax.plot(
            GAMMAS, point,
            marker="o",
            color="#4477AA",
        )

        ax.axhline(
            null, linestyle="--", color="gray"
        )

        ax.set_xticks(GAMMAS)
        ax.set_xlabel("Speculation length")
        ax.set_ylabel(ylabel)

    save_figure(fig, "F18c_gamma_interaction")

    # Bottleneck crossover.

    fig, ax = plt.subplots(figsize=(7, 4))

    for condition in CONDITIONS:

        entries = [
            sweep[str(g)]["components"][condition][
                "target_minus_candidate_share_pp"
            ]

            for g in GAMMAS
        ]

        point = [r["estimate"] for r in entries]
        low = [r["ci95_low"] for r in entries]
        high = [r["ci95_high"] for r in entries]

        ax.plot(
            GAMMAS, point,
            marker="o",
            color=COLORS[condition],
            label=condition,
        )

        ax.fill_between(
            GAMMAS, low, high,
            color=COLORS[condition],
            alpha=.10,
        )

    ax.axhline(0, linestyle="--", color="gray")

    ax.set_xticks(GAMMAS)

    ax.set_xlabel("Speculation length")

    ax.set_ylabel(
        "Target minus candidate share (pp)"
    )

    ax.legend(frameon=False)

    save_figure(fig, "F18d_bottleneck_crossover")

    # Empirical iteration costs and progress.

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.8)
    )

    for condition in CONDITIONS:

        rows = [
            cost_summary[f"{condition}_g{g}"]
            for g in GAMMAS
        ]

        axes[0].plot(
            GAMMAS,
            [
                r["candidate_cached_mean_cuda_ms"]
                for r in rows
            ],
            marker="o",
            color=COLORS[condition],
            label=condition,
        )

        axes[0].plot(
            GAMMAS,
            [
                r["target_cached_mean_cuda_ms"]
                for r in rows
            ],
            linestyle="--",
            color=COLORS[condition],
        )

        axes[1].plot(
            GAMMAS,
            [
                r["effective_progress"]
                for r in rows
            ],
            marker="o",
            color=COLORS[condition],
            label=condition,
        )

        axes[1].plot(
            GAMMAS,
            [
                r["constant_alpha_geometric_progress"]
                for r in rows
            ],
            linestyle="--",
            color=COLORS[condition],
        )

    axes[0].set_title(
        "Candidate (solid), target (dashed)"
    )

    axes[1].set_title(
        "Observed (solid), geometric (dashed)"
    )

    axes[0].set_ylabel(
        "Cached cost per iteration (ms)"
    )

    axes[1].set_ylabel(
        "Tokens per iteration"
    )

    for ax in axes:

        ax.set_xlabel("Speculation length")
        ax.set_xticks(GAMMAS)

    axes[0].legend(frameon=False)

    save_figure(fig, "F19_cost_and_progress")


def main():

    df, correctness = load_inputs()

    report = {
        "analysis_id": "E25",

        "bootstrap": {
            "replicates": BOOTSTRAPS,
            "seed": SEED,
            "resampling_unit": "prompt_cluster",
            "stratification": "dataset",
            "interval": "individual_percentile_95",
            "multiplicity_adjusted": False,
        },

        "E20": {},
        "E21": {},

        "source_sha256": {
            **EXPECTED,

            "factorial_trials.csv":
                file_sha256(
                    OUTPUT / "factorial_trials.csv"
                ),
        },
    }

    for experiment, gammas in [
        ("E20", [4]),
        ("E21", GAMMAS),
    ]:

        source = df[
            df["experiment"] == experiment
        ].copy()

        correct_ids = set(
            correctness[experiment]["correctness_sets"][
                "common_correct_prompt_ids"
            ]
        )

        subsets = {
            "all_prompts": source,

            "common_correct": source[
                source["prompt_id"].isin(correct_ids)
            ],

            "additional_prompts": source[
                ~source["previously_focused"]
            ],

            "focused_prompts": source[
                source["previously_focused"]
            ],
        }

        for name, group in subsets.items():

            report[experiment][name] = (
                bootstrap_analysis(group, gammas)
            )

        # Descriptive subgroup comparisons with
        # individual bootstrap intervals.
        report[experiment]["workload_groups"] = {}

        for dimension in [
            "dataset",
            "input_group",
            "output_group",
            "cache_bucket",
        ]:

            entries = {}

            for label, group in source.groupby(dimension):

                n = group["prompt_id"].nunique()

                if n < 10:

                    entries[str(label)] = {
                        "prompts": int(n),

                        "intervals_omitted":
                            "fewer_than_10_prompts",
                    }

                    continue

                entries[str(label)] = (
                    bootstrap_analysis(group, gammas)
                )

            report[experiment]["workload_groups"][
                dimension
            ] = entries

        print(
            f"{experiment} bootstrap analysis: COMPLETE",
            flush=True,
        )

    cost = json.loads(
        (OUTPUT / "cost_model_dataset.json").read_text()
    )

    make_figures(
        report,
        cost["cost_and_progress_summary"],
    )

    report["limitations"] = [
        "Prompt-level resampling does not capture GPU-allocation variability.",
        "Intervals are individual and not multiplicity adjusted.",
        "Subgroups are exploratory and may have correlated characteristics.",
        "Groups with fewer than ten prompts omit bootstrap intervals.",
        "Gamma minima are selected on the evaluated workload.",
        "Bootstrap selection frequencies are not posterior probabilities.",
        "Best-to-best bootstrap estimates include reselection within resamples.",
        "Common-correct results condition on observed reference agreement.",
        "No independent tuning or out-of-sample model evaluation is performed.",
        "All conclusions are restricted to the tested greedy decoding protocol.",
    ]

    path = OUTPUT / "final_statistical_analysis.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    for name in [
        "all_prompts",
        "common_correct",
        "additional_prompts",
    ]:

        print(f"\n===== E20 {name.upper()} =====")

        print(json.dumps(
            report["E20"][name]["by_gamma"]["4"],
            indent=2,
        ))

    print("\n===== E21 POOLED FACTORIAL EFFECTS =====")

    for gamma in GAMMAS:

        print("Gamma:", gamma)

        print(json.dumps(
            report["E21"]["all_prompts"]["by_gamma"][
                str(gamma)
            ]["pooled"],
            indent=2,
        ))

    for name in [
        "all_prompts",
        "common_correct",
    ]:

        print(f"\n===== E21 GAMMA SELECTION {name.upper()} =====")

        print(json.dumps(
            report["E21"][name]["gamma_selection"],
            indent=2,
        ))

    print("\n===== E21 BOTTLENECK CROSSOVER =====")

    for gamma in GAMMAS:

        print("Gamma:", gamma)

        print(json.dumps({
            condition:
                report["E21"]["all_prompts"]["by_gamma"][
                    str(gamma)
                ]["components"][condition][
                    "target_minus_candidate_share_pp"
                ]

            for condition in CONDITIONS
        }, indent=2))

    print("\n===== E25 ARTIFACTS =====")

    print("Artifact:", path)

    print("Artifact SHA256:", file_sha256(path))

    print("E25 statistical analysis: COMPLETE")


if __name__ == "__main__":
    main()
