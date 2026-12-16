"""E22: Workload-dependent speculative decoding performance."""

import json
from pathlib import Path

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

COLORS = {
    "A": "#888888",
    "B": "#4477AA",
    "C": "#DDAA33",
    "D": "#228833",
}

SOURCES = {
    "E20": (
        ROOT / "results/factorial/e20/full_factorial.json",
        "9f9ba9b902495436d2525a518dd78bd7f32aaa03aa12d44995c680dddd822619",
    ),
    "E21": (
        ROOT / "results/factorial/e21/gamma_sweep.json",
        "bdb582b3db7769208a663db5485feefe29462a5ccd8a3dcee02c318da2f68796",
    ),
}

STAGES = [
    "candidate",
    "target_preparation",
    "target_forward",
    "post_forward",
    "draft_forward",
    "draft_graph_replay",
]


def load_artifact(experiment):

    path, expected = SOURCES[experiment]

    assert file_sha256(path) == expected

    data = json.loads(path.read_text())

    assert data["status"] == "completed"

    return data


def input_group(n):

    if n <= 128:
        return "001-128"

    if n <= 256:
        return "129-256"

    if n <= 512:
        return "257-512"

    if n <= 1024:
        return "513-1024"

    return "1025+"


def output_group(n):

    if n <= 16:
        return "01-16"

    if n <= 32:
        return "17-32"

    if n <= 48:
        return "33-48"

    return "49-64"


def capacity_bucket(n):

    return next(
        bucket
        for bucket in [256, 512, 1024, 2048, 4096]
        if n + 64 <= bucket
    )


def extract_records(e20, e21):

    reference_lengths = {}

    for row in e20["trials"]:

        pid = row["identity"]["prompt_id"]

        n = row["reference_output_tokens"]

        if pid in reference_lengths:
            assert reference_lengths[pid] == n

        reference_lengths[pid] = n

    assert len(reference_lengths) == 300

    focused_ids = set(
        e20["signature"]["focused_prompt_ids"]
    )

    records = []

    for experiment, data in [
        ("E20", e20),
        ("E21", e21),
    ]:

        for row in data["trials"]:

            identity = row["identity"]
            clean = row["clean"]

            pid = identity["prompt_id"]

            input_tokens = identity["input_tokens"]
            reference_tokens = reference_lengths[pid]

            entry = {
                "experiment": experiment,
                "prompt_id": pid,
                "dataset": identity["dataset"],
                "source_index": identity["source_index"],
                "condition": row["condition"],
                "gamma": row["gamma"],
                "repetition": row["repetition"],

                "input_tokens": input_tokens,
                "reference_output_tokens": reference_tokens,
                "generated_tokens": clean["generated_tokens"],

                "input_group": input_group(input_tokens),
                "output_group": output_group(reference_tokens),
                "cache_bucket": capacity_bucket(input_tokens),

                "previously_focused": pid in focused_ids,

                "distilled": row["condition"] in ["B", "D"],
                "optimized": row["condition"] in ["C", "D"],

                "wall_ms": clean["wall_time_seconds"] * 1000,
                "latency_ms_per_token": clean["latency_ms_per_token"],

                "reference_match": row["clean_reference_match"],

                "peak_allocated_gib":
                    clean["peak_allocated_gib"],

                "peak_reserved_gib":
                    clean["peak_reserved_gib"],

                "graph_decode_calls":
                    row["graph_decode_calls"],
            }

            if experiment == "E21":

                profile = row["profile"]

                acceptance = profile["acceptance"]["summary"]

                entry["iterations"] = profile["iterations"]

                entry["proposed_tokens"] = (
                    acceptance["total_proposed_tokens"]
                )

                entry["accepted_tokens"] = (
                    acceptance["total_accepted_tokens"]
                )

                entry["profile_clean_match"] = (
                    row["profile_clean_match"]
                )

                entry["profile_reference_match"] = (
                    row["profile_reference_match"]
                )

                for stage in STAGES:

                    entry[f"{stage}_cuda_ms"] = (
                        profile["components"]
                        .get(stage, {})
                        .get("cuda_stream_ms", 0.0)
                    )

            records.append(entry)

    df = pd.DataFrame(records)

    assert len(df) == 9000

    assert not df.duplicated([
        "experiment",
        "prompt_id",
        "condition",
        "gamma",
        "repetition",
    ]).any()

    return df


def summarize(group):

    total_tokens = group["generated_tokens"].sum()
    total_ms = group["wall_ms"].sum()

    result = {
        "prompts": int(group["prompt_id"].nunique()),
        "trials": int(len(group)),

        "pooled_ms_per_token":
            float(total_ms / total_tokens),

        "mean_ms_per_token":
            float(group["latency_ms_per_token"].mean()),

        "tokens_per_second":
            float(1000 * total_tokens / total_ms),

        "reference_agreement":
            float(group["reference_match"].mean()),
    }

    if group["iterations"].notna().all():

        iterations = group["iterations"].sum()

        result["acceptance_rate"] = float(
            group["accepted_tokens"].sum()
            / group["proposed_tokens"].sum()
        )

        result["effective_progress"] = float(
            total_tokens / iterations
        )

        for stage in STAGES:

            result[f"{stage}_ms_per_token"] = float(
                group[f"{stage}_cuda_ms"].sum()
                / total_tokens
            )

    return result


def factorial_effects(values):

    a, b, c, d = (
        float(values[x])
        for x in CONDITIONS
    )

    return {
        "KD_speedup": a / b,

        "optimization_speedup": a / c,

        "optimization_after_KD_speedup": b / d,

        "KD_after_optimization_speedup": c / d,

        "combined_speedup": a / d,

        "combined_latency_reduction_percent":
            100 * (1 - d / a),

        "additive_interaction_ms_per_token":
            (b - d) - (a - c),

        "multiplicative_interaction_ratio":
            b * c / (a * d),
    }


def analyze_groups(df):

    output = []

    dimensions = [
        "dataset",
        "input_group",
        "output_group",
        "cache_bucket",
        "previously_focused",
    ]

    for experiment, source in df.groupby("experiment"):

        for dimension in dimensions:

            for (label, gamma), group in source.groupby([
                dimension, "gamma"
            ]):

                summaries = {
                    condition: summarize(part)

                    for condition, part
                    in group.groupby("condition")
                }

                values = {
                    c: summaries[c]["pooled_ms_per_token"]
                    for c in CONDITIONS
                }

                row = {
                    "experiment": experiment,
                    "dimension": dimension,
                    "group": str(label),
                    "gamma": int(gamma),

                    "prompts": int(
                        group["prompt_id"].nunique()
                    ),

                    "conditions": summaries,

                    "pooled_effects":
                        factorial_effects(values),
                }

                output.append(row)

    return output


def analyze_group_optima(df):

    source = df[df["experiment"] == "E21"]

    output = []

    for dimension in [
        "dataset",
        "input_group",
        "output_group",
        "cache_bucket",
        "previously_focused",
    ]:

        for (label, condition), group in source.groupby([
            dimension, "condition"
        ]):

            curves = {}

            for gamma, part in group.groupby("gamma"):

                summary = summarize(part)

                curves[str(gamma)] = {
                    "pooled": summary["pooled_ms_per_token"],
                    "mean": summary["mean_ms_per_token"],
                    "reference_agreement":
                        summary["reference_agreement"],
                }

            best_pooled = min(
                GAMMAS,
                key=lambda g: curves[str(g)]["pooled"],
            )

            best_mean = min(
                GAMMAS,
                key=lambda g: curves[str(g)]["mean"],
            )

            output.append({
                "dimension": dimension,
                "group": str(label),
                "condition": condition,

                "prompts": int(
                    group["prompt_id"].nunique()
                ),

                "best_pooled_gamma": best_pooled,
                "best_mean_gamma": best_mean,

                "best_pooled_latency":
                    curves[str(best_pooled)]["pooled"],

                "best_mean_latency":
                    curves[str(best_mean)]["mean"],

                "curves": curves,
            })

    return output


def analyze_prompt_optima(df):

    source = df[df["experiment"] == "E21"].copy()

    prompt_rows = []

    for (pid, condition, gamma), group in source.groupby([
        "prompt_id", "condition", "gamma"
    ]):

        assert len(group) == 3

        first = group.iloc[0]

        prompt_rows.append({
            "prompt_id": pid,
            "dataset": first["dataset"],
            "condition": condition,
            "gamma": int(gamma),
            "input_tokens": int(first["input_tokens"]),
            "reference_output_tokens":
                int(first["reference_output_tokens"]),

            "input_group": first["input_group"],
            "output_group": first["output_group"],

            "wall_ms": float(group["wall_ms"].sum()),

            "generated_tokens":
                int(group["generated_tokens"].sum()),

            "latency_ms_per_token": float(
                group["wall_ms"].sum()
                / group["generated_tokens"].sum()
            ),

            "all_reference_matches": bool(
                group["reference_match"].all()
            ),
        })

    prompt_df = pd.DataFrame(prompt_rows)

    assert len(prompt_df) == 1800

    prompt_df.to_csv(
        OUTPUT / "e21_prompt_gamma_summary.csv",
        index=False,
    )

    # Require exact reference agreement across every
    # condition, gamma and repetition for oracle analysis.

    correct = (
        prompt_df.groupby("prompt_id")
        ["all_reference_matches"].all()
    )

    common_ids = correct[correct].index

    common = prompt_df[
        prompt_df["prompt_id"].isin(common_ids)
    ]

    assert len(common_ids) > 0

    oracle_rows = []
    oracle_results = {}

    for condition in CONDITIONS:

        group = common[
            common["condition"] == condition
        ]

        fixed = {}

        for gamma, part in group.groupby("gamma"):

            fixed[str(gamma)] = float(
                part["wall_ms"].sum()
                / part["generated_tokens"].sum()
            )

        best_fixed = min(
            GAMMAS,
            key=lambda g: fixed[str(g)],
        )

        oracle_ms = 0.0
        oracle_tokens = 0

        for pid, part in group.groupby("prompt_id"):

            part = part.sort_values("gamma")

            best = part.loc[
                part["latency_ms_per_token"].idxmin()
            ]

            fixed_row = part[
                part["gamma"] == best_fixed
            ].iloc[0]

            oracle_ms += float(best["wall_ms"])
            oracle_tokens += int(best["generated_tokens"])

            oracle_rows.append({
                "prompt_id": pid,
                "dataset": best["dataset"],
                "condition": condition,

                "input_tokens": int(best["input_tokens"]),

                "reference_output_tokens":
                    int(best["reference_output_tokens"]),

                "input_group": best["input_group"],
                "output_group": best["output_group"],

                "oracle_gamma": int(best["gamma"]),

                "oracle_latency":
                    float(best["latency_ms_per_token"]),

                "best_fixed_gamma": best_fixed,

                "fixed_latency":
                    float(fixed_row["latency_ms_per_token"]),

                "fixed_gamma_regret_percent": float(
                    100 * (
                        fixed_row["latency_ms_per_token"]
                        / best["latency_ms_per_token"]
                        - 1
                    )
                ),
            })

        oracle_latency = oracle_ms / oracle_tokens

        fixed_latency = fixed[str(best_fixed)]

        oracle_results[condition] = {
            "common_correct_prompts": len(common_ids),

            "best_fixed_gamma": best_fixed,

            "best_fixed_latency": fixed_latency,

            "oracle_latency": oracle_latency,

            "oracle_speedup_over_best_fixed":
                fixed_latency / oracle_latency,

            "oracle_latency_reduction_percent":
                100 * (1 - oracle_latency / fixed_latency),
        }

    oracle_df = pd.DataFrame(oracle_rows)

    oracle_df.to_csv(
        OUTPUT / "e21_prompt_oracle.csv",
        index=False,
    )

    for condition in CONDITIONS:

        subset = oracle_df[
            oracle_df["condition"] == condition
        ]

        oracle_results[condition]["gamma_distribution"] = {
            str(gamma): int(
                (subset["oracle_gamma"] == gamma).sum()
            )
            for gamma in GAMMAS
        }

    return oracle_results, oracle_df


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["pdf", "png"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def make_figures(df, groups, oracle_df):

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    # F16a: Full-workload acceleration by context/output length.

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.8)
    )

    for ax, dimension, xlabel in [
        (axes[0], "input_group", "Input tokens"),
        (axes[1], "output_group", "Reference output tokens"),
    ]:

        rows = sorted(
            [
                row for row in groups
                if row["experiment"] == "E20"
                and row["dimension"] == dimension
            ],
            key=lambda row: row["group"],
        )

        x = np.arange(len(rows))

        for metric, label, color in [
            ("KD_speedup", "KD", COLORS["B"]),
            ("optimization_speedup", "Graph", COLORS["C"]),
            ("combined_speedup", "Combined", COLORS["D"]),
        ]:

            ax.plot(
                x,
                [r["pooled_effects"][metric] for r in rows],
                marker="o",
                label=label,
                color=color,
            )

        ax.axhline(
            1, linestyle="--", color="gray"
        )

        ax.set_xticks(
            x,
            [
                f'{r["group"]}\n(n={r["prompts"]})'
                for r in rows
            ],
            rotation=20,
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Pooled speedup (x)")

    axes[0].legend(frameon=False)

    save_figure(fig, "F16a_workload_speedup")


    # F16b: Gamma sensitivity by reference output length.

    source = df[df["experiment"] == "E21"]

    labels = sorted(source["output_group"].unique())

    fig, axes = plt.subplots(
        2, 2, figsize=(9, 6.5),
        sharex=True,
    )

    for ax, label in zip(axes.flat, labels):

        subset = source[
            source["output_group"] == label
        ]

        for condition in CONDITIONS:

            values = []

            for gamma in GAMMAS:

                group = subset[
                    (subset["condition"] == condition)
                    & (subset["gamma"] == gamma)
                ]

                values.append(
                    summarize(group)["pooled_ms_per_token"]
                )

            ax.plot(
                GAMMAS, values,
                marker="o",
                color=COLORS[condition],
                label=condition,
            )

        n = subset["prompt_id"].nunique()

        ax.set_title(
            f"Output length {label}, n={n}"
        )

        ax.set_xticks(GAMMAS)
        ax.set_xlabel("Speculation length")
        ax.set_ylabel("Pooled ms/token")

    axes[0, 0].legend(frameon=False)

    save_figure(fig, "F16b_gamma_by_output_length")


    # F16c: Retrospective optimal-gamma distribution.

    fig, ax = plt.subplots(figsize=(7, 3.8))

    x = np.arange(len(GAMMAS))

    width = 0.18

    for i, condition in enumerate(CONDITIONS):

        subset = oracle_df[
            oracle_df["condition"] == condition
        ]

        counts = [
            int((subset["oracle_gamma"] == g).sum())
            for g in GAMMAS
        ]

        ax.bar(
            x + (i - 1.5) * width,
            counts,
            width=width,
            label=condition,
            color=COLORS[condition],
        )

    ax.set_xticks(x, GAMMAS)

    ax.set_xlabel("Empirical best tested gamma")
    ax.set_ylabel("Number of prompts")
    ax.legend(frameon=False)

    save_figure(fig, "F16c_prompt_optimal_gamma")


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    e20 = load_artifact("E20")
    e21 = load_artifact("E21")

    df = extract_records(e20, e21)

    df.to_csv(
        OUTPUT / "factorial_trials.csv",
        index=False,
    )

    groups = analyze_groups(df)

    optima = analyze_group_optima(df)

    oracle, oracle_df = analyze_prompt_optima(df)

    make_figures(df, groups, oracle_df)

    report = {
        "analysis_id": "E22",

        "source_sha256": {
            name: checksum
            for name, (_, checksum) in SOURCES.items()
        },

        "trial_counts": {
            experiment: int(len(group))
            for experiment, group in df.groupby("experiment")
        },

        "workload_results": groups,

        "group_optimal_gamma": optima,

        "common_correct_prompt_oracle": oracle,

        "limitations": [
            "Workload grouping is retrospective.",
            "Reference output length is not known at inference time.",
            "E21 selected prompts are not a random representative sample.",
            "Group minima are descriptive, not independently tuned.",
            "Oracle selects gamma using observed evaluation latencies.",
            "Oracle gains may be optimistic due to timing noise.",
            "E20 and E21 timings are analyzed separately.",
            "Small groups require cautious interpretation.",
            "Confidence intervals are deferred to E25.",
        ],
    }

    path = OUTPUT / "workload_analysis.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("===== E22 EXTRACTED TRIALS =====")

    print(df.groupby("experiment").size().to_string())

    print("\n===== E20 WORKLOAD EFFECTS =====")

    for row in groups:

        if row["experiment"] != "E20":
            continue

        print(json.dumps({
            "dimension": row["dimension"],
            "group": row["group"],
            "prompts": row["prompts"],
            **row["pooled_effects"],
        }))

    print("\n===== E21 GROUP OPTIMAL GAMMA =====")

    for row in optima:

        print(json.dumps({
            key: value
            for key, value in row.items()
            if key != "curves"
        }))

    print("\n===== E21 COMMON-CORRECT ORACLE =====")

    print(json.dumps(oracle, indent=2))

    print("\n===== E22 ARTIFACTS =====")

    print("Artifact:", path)
    print("Artifact SHA256:", file_sha256(path))

    print("E22 workload analysis: COMPLETE")


if __name__ == "__main__":
    main()
