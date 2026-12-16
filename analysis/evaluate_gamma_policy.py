"""Phase 7.3: Held-out gamma selection and latency evaluation."""

import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import PROJECT_ROOT
from src.reference_store import file_sha256

ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/modeling"
FIGURES = ROOT / "figures/modeling"

CONDITIONS = ["A", "B", "C", "D"]
GAMMAS = [1, 2, 4, 6, 8]

EXPECTED_SHA = (
    "37d8080bc1cd61e30d7a2f5c69fa085df"
    "4d6b3629443d71002424a902a83960e"
)

MODELS = {
    "direct_latency":
        "pred_direct_latency",

    "empirical_prefix":
        "empirical_prefix_predicted_ms_per_token",

    "direct_progress":
        "direct_progress_predicted_ms_per_token",

    "geometric":
        "geometric_predicted_ms_per_token",

    "prefix_constant_target":
        "prefix_constant_target_predicted_ms_per_token",
}

POLICIES = [
    "fixed_gamma",
    "domain_gamma",
    "direct_latency",
    "empirical_prefix",
    "direct_progress",
    "geometric",
    "prefix_constant_target",
    "oracle",
]


def load_inputs():

    path = OUTPUT / "model_fitting_summary.json"

    assert file_sha256(path) == EXPECTED_SHA

    manifest = json.loads(path.read_text())

    for name, entry in manifest["artifacts"].items():

        assert file_sha256(
            OUTPUT / name
        ) == entry["sha256"], name

    df = pd.read_csv(
        OUTPUT / "out_of_fold_predictions.csv"
    )

    assert len(df) == 10800

    assert df["prompt_id"].nunique() == 90

    assert not df.duplicated([
        "prompt_id",
        "condition",
        "gamma",
        "repetition",
        "mode",
    ]).any()

    return df


def errors(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    difference = predicted - actual

    return {
        "MAE": float(np.abs(difference).mean()),

        "RMSE": float(
            np.sqrt(np.mean(difference**2))
        ),

        "MAPE_percent": float(
            100 * np.mean(
                np.abs(difference) / actual
            )
        ),

        "bias": float(difference.mean()),
    }


def evaluate_prediction_errors(df):

    rows = []

    for mode, source in df.groupby("mode"):

        groups = [
            ("overall", "all", source)
        ]

        for dimension in [
            "condition",
            "gamma",
            "dataset",
        ]:

            for label, group in source.groupby(
                dimension
            ):

                groups.append((
                    dimension,
                    str(label),
                    group,
                ))

        source = source.copy()

        source["output_group"] = pd.cut(
            source["reference_output_tokens"],
            bins=[0, 16, 32, 48, 64],
            labels=[
                "01-16",
                "17-32",
                "33-48",
                "49-64",
            ],
        )

        for label, group in source.groupby(
            "output_group",
            observed=True,
        ):

            groups.append((
                "output_group",
                str(label),
                group,
            ))

        for dimension, label, group in groups:

            for model, column in MODELS.items():

                rows.append({
                    "mode": mode,

                    "dimension": dimension,

                    "group": label,

                    "model": model,

                    "prompts":
                        int(group["prompt_id"].nunique()),

                    "trials": len(group),

                    **errors(
                        group["clean_ms_per_token"],
                        group[column],
                    ),
                })

    return pd.DataFrame(rows)


def aggregate_prompts(df):

    rows = []

    keys = [
        "prompt_id",
        "condition",
        "gamma",
    ]

    for key, group in df.groupby(keys):

        pid, condition, gamma = key

        assert len(group) == 3

        first = group.iloc[0]

        wall = group["clean_wall_ms"].sum()

        tokens = group["generated_tokens"].sum()

        row = {
            "prompt_id": pid,

            "condition": condition,

            "gamma": int(gamma),

            "dataset": first["dataset"],

            "fold": int(first["fold"]),

            "input_tokens":
                int(first["input_tokens"]),

            "reference_output_tokens":
                int(first["reference_output_tokens"]),

            "common_correct":
                bool(group["common_correct"].all()),

            "reference_matches":
                int(group["reference_match"].sum()),

            "trials": 3,

            "wall_ms": float(wall),

            "tokens": int(tokens),

            "actual_pooled_latency":
                float(wall / tokens),

            "actual_mean_latency":
                float(group["clean_ms_per_token"].mean()),
        }

        for model, column in MODELS.items():

            row[model] = float(
                group[column].mean()
            )

        rows.append(row)

    result = pd.DataFrame(rows)

    assert len(result) == 1800

    return result


def training_gamma(train, objective):

    values = {}

    for gamma, group in train.groupby("gamma"):

        if objective == "pooled":

            latency = (
                group["wall_ms"].sum()
                / group["tokens"].sum()
            )

        else:

            latency = (
                group["actual_mean_latency"].mean()
            )

        values[int(gamma)] = float(latency)

    return min(
        values,
        key=lambda g: (values[g], g),
    )


def choose_policy_rows(
    prompt_df,
    mode,
    objective,
):

    rows = []

    actual_column = (
        "actual_pooled_latency"
        if objective == "pooled"
        else "actual_mean_latency"
    )

    for fold in range(1, 6):

        for condition in CONDITIONS:

            # Baselines use measured outcomes from
            # training prompts only.

            train = prompt_df[
                (prompt_df["fold"] != fold)
                & (prompt_df["condition"] == condition)
            ]

            test = prompt_df[
                (prompt_df["fold"] == fold)
                & (prompt_df["condition"] == condition)
            ]

            fixed_gamma = training_gamma(
                train,
                objective,
            )

            domains = {}

            for dataset, group in train.groupby(
                "dataset"
            ):

                domains[dataset] = training_gamma(
                    group,
                    objective,
                )

            for pid, group in test.groupby(
                "prompt_id"
            ):

                group = group.sort_values("gamma")

                assert len(group) == 5

                oracle = group.loc[
                    group[actual_column].idxmin()
                ]

                dataset = group.iloc[0]["dataset"]

                choices = {
                    "fixed_gamma": fixed_gamma,

                    "domain_gamma":
                        domains[dataset],

                    "oracle":
                        int(oracle["gamma"]),
                }

                for model in MODELS:

                    choices[model] = int(
                        group.loc[
                            group[model].idxmin(),
                            "gamma",
                        ]
                    )

                for policy, gamma in choices.items():

                    selected = group[
                        group["gamma"] == gamma
                    ].iloc[0]

                    actual = selected[actual_column]

                    optimal = oracle[actual_column]

                    regret = (
                        100 * (actual / optimal - 1)
                    )

                    rows.append({
                        "mode": mode,

                        "objective": objective,

                        "prompt_id": pid,

                        "dataset": dataset,

                        "condition": condition,

                        "fold": fold,

                        "policy": policy,

                        "selected_gamma": gamma,

                        "oracle_gamma":
                            int(oracle["gamma"]),

                        "gamma_match":
                            gamma == oracle["gamma"],

                        "regret_percent":
                            float(regret),

                        "common_correct":
                            bool(selected["common_correct"]),

                        "reference_output_tokens":
                            int(selected[
                                "reference_output_tokens"
                            ]),

                        "input_tokens":
                            int(selected["input_tokens"]),

                        "wall_ms":
                            float(selected["wall_ms"]),

                        "tokens":
                            int(selected["tokens"]),

                        "actual_pooled_latency":
                            float(selected[
                                "actual_pooled_latency"
                            ]),

                        "actual_mean_latency":
                            float(selected[
                                "actual_mean_latency"
                            ]),

                        "reference_matches":
                            int(selected["reference_matches"]),

                        "trials": 3,
                    })

    return pd.DataFrame(rows)


def summarize_policies(selected):

    summaries = []

    populations = {
        "all_prompts": selected,

        "common_correct": selected[
            selected["common_correct"]
        ],
    }

    for population, source in populations.items():

        for key, group in source.groupby([
            "mode",
            "objective",
            "condition",
        ]):

            mode, objective, condition = key

            fixed = group[
                group["policy"] == "fixed_gamma"
            ]

            fixed_pooled = (
                fixed["wall_ms"].sum()
                / fixed["tokens"].sum()
            )

            fixed_mean = (
                fixed["actual_mean_latency"].mean()
            )

            oracle = group[
                group["policy"] == "oracle"
            ]

            oracle_pooled = (
                oracle["wall_ms"].sum()
                / oracle["tokens"].sum()
            )

            oracle_mean = (
                oracle["actual_mean_latency"].mean()
            )

            for policy, part in group.groupby(
                "policy"
            ):

                pooled = (
                    part["wall_ms"].sum()
                    / part["tokens"].sum()
                )

                mean = (
                    part["actual_mean_latency"].mean()
                )

                summaries.append({
                    "population": population,

                    "mode": mode,

                    "objective": objective,

                    "condition": condition,

                    "policy": policy,

                    "prompts": len(part),

                    "pooled_ms_per_token":
                        float(pooled),

                    "mean_ms_per_token":
                        float(mean),

                    "pooled_speedup_vs_fixed":
                        float(fixed_pooled / pooled),

                    "mean_speedup_vs_fixed":
                        float(fixed_mean / mean),

                    "pooled_reduction_vs_fixed_percent":
                        float(
                            100 * (
                                1 - pooled / fixed_pooled
                            )
                        ),

                    "pooled_regret_vs_oracle_percent":
                        float(
                            100 * (
                                pooled / oracle_pooled - 1
                            )
                        ),

                    "mean_regret_vs_oracle_percent":
                        float(
                            100 * (
                                mean / oracle_mean - 1
                            )
                        ),

                    "gamma_accuracy":
                        float(part["gamma_match"].mean()),

                    "average_prompt_regret_percent":
                        float(part["regret_percent"].mean()),

                    "median_prompt_regret_percent":
                        float(part["regret_percent"].median()),

                    "p90_prompt_regret_percent":
                        float(
                            part["regret_percent"]
                            .quantile(0.90)
                        ),

                    "within_5_percent_of_oracle":
                        float((
                            part["regret_percent"] <= 5
                        ).mean()),

                    "reference_agreement":
                        float(
                            part["reference_matches"].sum()
                            / part["trials"].sum()
                        ),

                    **{
                        f"gamma_{g}_count": int((
                            part["selected_gamma"] == g
                        ).sum())

                        for g in GAMMAS
                    },
                })

    return pd.DataFrame(summaries)


def bootstrap_policy_comparisons(selected):

    # Paired prompt-cluster resampling of frozen
    # out-of-fold selections.
    #
    # This does not refit models within resamples.

    result = []

    source = selected[
        (selected["mode"] == "predictive")
        & (selected["objective"] == "pooled")
        & selected["common_correct"]
    ]

    rng = np.random.default_rng(42)

    for condition in CONDITIONS:

        group = source[
            source["condition"] == condition
        ]

        fixed = group[
            group["policy"] == "fixed_gamma"
        ].sort_values("prompt_id")

        weights = np.zeros(
            (10000, len(fixed)),
            dtype=float,
        )

        for dataset in fixed["dataset"].unique():

            idx = np.flatnonzero(
                fixed["dataset"].to_numpy()
                == dataset
            )

            n = len(idx)

            weights[:, idx] = rng.multinomial(
                n,
                np.full(n, 1 / n),
                size=10000,
            )

        base_wall = weights @ fixed[
            "wall_ms"
        ].to_numpy()

        base_tokens = weights @ fixed[
            "tokens"
        ].to_numpy()

        base_latency = base_wall / base_tokens

        for policy in POLICIES:

            part = group[
                group["policy"] == policy
            ].sort_values("prompt_id")

            assert (
                fixed["prompt_id"].tolist()
                == part["prompt_id"].tolist()
            )

            wall = weights @ part[
                "wall_ms"
            ].to_numpy()

            tokens = weights @ part[
                "tokens"
            ].to_numpy()

            samples = base_latency / (wall / tokens)

            point = (
                (
                    fixed["wall_ms"].sum()
                    / fixed["tokens"].sum()
                )
                /
                (
                    part["wall_ms"].sum()
                    / part["tokens"].sum()
                )
            )

            lo, hi = np.quantile(
                samples,
                [0.025, 0.975],
            )

            result.append({
                "condition": condition,

                "policy": policy,

                "prompts": len(part),

                "speedup_vs_fixed":
                    float(point),

                "ci95_low": float(lo),

                "ci95_high": float(hi),
            })

    return result


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["pdf", "png"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def make_figures(
    prediction_errors,
    policies,
    selected,
):

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    labels = [
        "Direct latency",
        "Empirical prefix",
        "Direct progress",
        "Geometric",
        "Prefix / constant target",
    ]

    models = list(MODELS)

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    overall = prediction_errors[
        prediction_errors["dimension"] == "overall"
    ]

    x = np.arange(len(models))

    for i, (mode, color) in enumerate([
        ("explanatory", "#4477AA"),
        ("predictive", "#DDAA33"),
    ]):

        group = overall[
            overall["mode"] == mode
        ].set_index("model")

        ax.bar(
            x + (i - .5) * .35,

            group.loc[
                models, "MAPE_percent"
            ].to_numpy(),

            width=.35,

            label=mode,

            color=color,
        )

    ax.set_xticks(
        x,
        labels,
        rotation=20,
        ha="right",
    )

    ax.set_ylabel("Held-out latency MAPE (%)")

    ax.legend(frameon=False)

    save_figure(fig, "F20_model_prediction_error")

    # Policy speedups on common-correct prompts.

    source = policies[
        (policies["population"] == "common_correct")
        & (policies["mode"] == "predictive")
        & (policies["objective"] == "pooled")
    ]

    display = [
        "domain_gamma",
        "direct_latency",
        "empirical_prefix",
        "direct_progress",
        "prefix_constant_target",
        "oracle",
    ]

    names = [
        "Domain",
        "Direct latency",
        "Prefix",
        "Direct progress",
        "Prefix / constant",
        "Oracle",
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 7)
    )

    for ax, condition in zip(
        axes.flat,
        CONDITIONS,
    ):

        group = source[
            source["condition"] == condition
        ].set_index("policy")

        values = group.loc[
            display,
            "pooled_speedup_vs_fixed",
        ].to_numpy()

        colors = [
            "#4477AA"
            if v >= 1
            else "#BB6666"

            for v in values
        ]

        ax.barh(
            np.arange(len(values)),
            values - 1,
            left=1,
            color=colors,
        )

        ax.axvline(
            1,
            color="gray",
            linestyle="--",
        )

        ax.set_yticks(
            np.arange(len(names)),
            names,
        )

        ax.invert_yaxis()

        ax.set_title(condition)

        ax.set_xlabel(
            "Speedup vs training-fold fixed gamma"
        )

    save_figure(fig, "F21_held_out_gamma_policy")

    # Predictive prefix-model error by output length.

    group = prediction_errors[
        (prediction_errors["mode"] == "predictive")
        & (
            prediction_errors["dimension"]
            == "output_group"
        )
        & (
            prediction_errors["model"]
            == "empirical_prefix"
        )
    ].sort_values("group")

    fig, ax = plt.subplots(
        figsize=(7, 3.8)
    )

    x = np.arange(len(group))

    ax.bar(
        x - .18,
        group["MAE"],
        width=.36,
        color="#4477AA",
        label="MAE",
    )

    ax.bar(
        x + .18,
        group["bias"],
        width=.36,
        color="#DDAA33",
        label="Signed error",
    )

    ax.axhline(0, color="gray")

    ax.set_xticks(
        x,
        group["group"],
    )

    ax.set_xlabel("Reference output tokens")

    ax.set_ylabel("Latency error (ms/token)")

    ax.legend(frameon=False)

    save_figure(fig, "F22_output_length_error")


def main():

    FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_inputs()

    prediction_errors = evaluate_prediction_errors(
        df
    )

    selections = []

    for mode, group in df.groupby("mode"):

        prompt_df = aggregate_prompts(group)

        for objective in ["pooled", "mean"]:

            selections.append(
                choose_policy_rows(
                    prompt_df,
                    mode,
                    objective,
                )
            )

    selected = pd.concat(
        selections,
        ignore_index=True,
    )

    assert len(selected) == (
        90 * 4 * len(POLICIES) * 2 * 2
    )

    policies = summarize_policies(selected)

    bootstrap = bootstrap_policy_comparisons(
        selected
    )

    make_figures(
        prediction_errors,
        policies,
        selected,
    )

    files = {
        "prediction_errors.csv":
            prediction_errors,

        "held_out_policy_selections.csv":
            selected,

        "held_out_policy_summary.csv":
            policies,
    }

    artifacts = {}

    for name, frame in files.items():

        path = OUTPUT / name

        frame.to_csv(path, index=False)

        artifacts[name] = {
            "rows": len(frame),

            "bytes": path.stat().st_size,

            "sha256": file_sha256(path),
        }

    report = {
        "step": "7.3",

        "status": "evaluation_completed",

        "source_model_fitting_sha256":
            EXPECTED_SHA,

        "unique_prompts": 90,

        "common_correct_prompts": 87,

        "selection_records": len(selected),

        "policy_summary":
            policies.to_dict(orient="records"),

        "prediction_errors":
            prediction_errors.to_dict(
                orient="records"
            ),

        "common_correct_predictive_policy_intervals":
            bootstrap,

        "artifacts": artifacts,

        "limitations": [
            "Only 90 unique prompts.",
            "Policies select among five tested gamma values.",
            "Domain labels are assumed available.",
            "Explanatory policies use observed output length and are not deployable.",
            "Oracle is retrospective and timing-noise sensitive.",
            "Common-correct evaluation conditions on observed outcomes.",
            "Bootstrap resamples fixed out-of-fold predictions without model refitting.",
            "Bootstrap intervals are exploratory and not multiplicity adjusted.",
            "No independent external workload or GPU allocation is evaluated.",
        ],
    }

    path = OUTPUT / "model_evaluation_summary.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    columns = [
        "condition",
        "policy",
        "pooled_ms_per_token",
        "pooled_speedup_vs_fixed",
        "gamma_accuracy",
        "average_prompt_regret_percent",
        "within_5_percent_of_oracle",
        "reference_agreement",
    ]

    for population in [
        "all_prompts",
        "common_correct",
    ]:

        print(
            f"\n===== PREDICTIVE POLICY: "
            f"{population.upper()} ====="
        )

        group = policies[
            (policies["population"] == population)
            & (policies["mode"] == "predictive")
            & (policies["objective"] == "pooled")
        ]

        print(
            group[columns].round(6).to_string(
                index=False
            )
        )

    print(
        "\n===== EXPLANATORY POLICY: "
        "COMMON CORRECT ====="
    )

    group = policies[
        (policies["population"] == "common_correct")
        & (policies["mode"] == "explanatory")
        & (policies["objective"] == "pooled")
    ]

    print(
        group[columns].round(6).to_string(
            index=False
        )
    )

    print("\n===== POLICY BOOTSTRAP INTERVALS =====")

    print(
        pd.DataFrame(bootstrap)
        .round(6)
        .to_string(index=False)
    )

    print("\n===== OUTPUT LENGTH ERROR =====")

    group = prediction_errors[
        (prediction_errors["dimension"] == "output_group")
        & (prediction_errors["mode"] == "predictive")
        & (prediction_errors["model"] == "empirical_prefix")
    ]

    print(group.round(6).to_string(index=False))

    print("\n===== MODEL EVALUATION ARTIFACTS =====")

    print(json.dumps(artifacts, indent=2))

    print("Artifact:", path)

    print("Artifact SHA256:", file_sha256(path))

    print("STEP 7.3 MODEL EVALUATION: COMPLETE")


if __name__ == "__main__":
    main()
