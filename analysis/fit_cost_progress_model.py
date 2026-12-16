"""Phase 7.2: Empirical cost-and-progress model fitting."""

import json

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROJECT_ROOT
from src.reference_store import file_sha256


ROOT = PROJECT_ROOT

INPUT = ROOT / "results/factorial/analysis"
OUTPUT = ROOT / "results/modeling"

CONDITIONS = ["A", "B", "C", "D"]
GAMMAS = [1, 2, 4, 6, 8]

DATASETS = [
    "cnn_dailymail",
    "gsm8k",
    "humaneval",
]

SEED = 42
FOLDS = 5

# Fixed regularization rather than tuning on
# the held-out evaluation prompts.
RIDGE_ALPHA = 10.0

COST_DATASET_SHA = (
    "527eef1920cf1f457559aef0ce9f468d7"
    "ebe1f01fb28c00b96ed44e3e5c46042"
)

KEYS = [
    "prompt_id",
    "condition",
    "gamma",
    "repetition",
]


def load_dataset():

    manifest_path = (
        INPUT / "cost_model_dataset.json"
    )

    assert (
        file_sha256(manifest_path)
        == COST_DATASET_SHA
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    for name, metadata in manifest["artifacts"].items():

        assert (
            file_sha256(INPUT / name)
            == metadata["sha256"]
        ), name

    requests = pd.read_csv(
        INPUT / "e21_request_costs.csv"
    )

    iterations = pd.read_csv(
        INPUT / "e21_iteration_costs.csv"
    )

    assert len(requests) == 5400
    assert len(iterations) == 79086

    assert requests["prompt_id"].nunique() == 90

    assert not requests.duplicated(KEYS).any()

    # Request-level prefix survival targets.
    # Equal weight is assigned to each request,
    # rather than each verification iteration.

    prefix_columns = []

    for j in range(1, 9):

        name = f"prefix_survival_{j}"

        iterations[name] = (
            iterations["accepted_tokens"] >= j
        ).astype(float)

        prefix_columns.append(name)

    prefix = (
        iterations.groupby(KEYS)[
            prefix_columns + [
                "target_supplied_tokens"
            ]
        ]
        .mean()
        .reset_index()
        .rename(columns={
            "target_supplied_tokens":
                "mean_target_supplied"
        })
    )

    df = requests.merge(
        prefix,
        on=KEYS,
        validate="one_to_one",
    )

    df["other_cached_mean_cuda_ms"] = (
        df["target_preparation_cached_mean_cuda_ms"]
        + df["post_forward_cached_mean_cuda_ms"]
    )

    df["other_first_cuda_ms"] = (
        df["target_preparation_first_cuda_ms"]
        + df["post_forward_first_cuda_ms"]
    )

    df["request_residual_ms"] = (
        df["clean_wall_ms"]
        - df["measured_stage_cuda_ms"]
    )

    prefix_progress = (
        df[prefix_columns].sum(axis=1)
        + df["mean_target_supplied"]
    )

    assert np.allclose(
        prefix_progress,
        df["effective_progress"],
        atol=1e-9,
    )

    return df


def features(df, observed_length=False):

    """Construct features without using outcome data.

    Observed length is included only for the
    separately identified explanatory model.
    """

    x = pd.DataFrame(index=df.index)

    x["log_input"] = np.log2(
        df["input_tokens"]
    )

    x["log_capacity"] = np.log2(
        df["cache_bucket"]
    )

    x["gamma"] = df["gamma"].astype(float)

    x["gamma_log_input"] = (
        x["gamma"] * x["log_input"]
    )

    x["gamma_log_capacity"] = (
        x["gamma"] * x["log_capacity"]
    )

    # Gamma indicators allow nonlinearity without
    # fitting a high-degree polynomial.

    for gamma in GAMMAS[1:]:

        x[f"gamma_{gamma}"] = (
            df["gamma"] == gamma
        ).astype(float)

    for dataset in DATASETS[1:]:

        x[f"domain_{dataset}"] = (
            df["dataset"] == dataset
        ).astype(float)

    if observed_length:

        x["log_output"] = np.log2(
            df["generated_tokens"]
        )

        x["gamma_log_output"] = (
            x["gamma"] * x["log_output"]
        )

    return x


def length_features(df):

    x = pd.DataFrame(index=df.index)

    x["log_input"] = np.log2(
        df["input_tokens"]
    )

    for dataset in DATASETS[1:]:

        x[f"domain_{dataset}"] = (
            df["dataset"] == dataset
        ).astype(float)

    return x


def fit_ridge(x, y):

    estimator = make_pipeline(
        StandardScaler(),
        Ridge(alpha=RIDGE_ALPHA),
    )

    estimator.fit(
        x,
        np.asarray(y, dtype=float),
    )

    return estimator


def coefficients(estimator, names):

    scaler = estimator.named_steps[
        "standardscaler"
    ]

    ridge = estimator.named_steps["ridge"]

    coef = np.asarray(ridge.coef_)

    # Convert standardized coefficients back
    # to the original feature units.

    original_coef = coef / scaler.scale_

    intercept = (
        ridge.intercept_
        - original_coef @ scaler.mean_
    )

    return {
        "features": list(names),

        "coefficients":
            np.asarray(original_coef).tolist(),

        "intercept":
            np.asarray(intercept).tolist(),

        "standardized_coefficients":
            coef.tolist(),
    }


def fit_output_length(train, test):

    # Reference output length is a training label.
    # Only one row per training prompt is used.

    unique_train = train.drop_duplicates(
        "prompt_id"
    )

    x_train = length_features(unique_train)

    x_test = length_features(test)

    model = fit_ridge(
        x_train,
        unique_train[
            "reference_output_tokens"
        ],
    )

    prediction = np.clip(
        model.predict(x_test),
        1.0,
        64.0,
    )

    return (
        prediction,
        coefficients(model, x_train.columns),
    )


def fit_condition(train, test, observed_length):

    x_train = features(
        train,
        observed_length=observed_length,
    )

    x_test = features(
        test,
        observed_length=observed_length,
    )

    models = {}
    predictions = {}

    cached_train = train[
        train["cached_iterations"] > 0
    ]

    cached_x = x_train.loc[
        cached_train.index
    ]

    targets = {
        "first_candidate":
            "candidate_first_cuda_ms",

        "first_target":
            "target_forward_first_cuda_ms",

        "first_other":
            "other_first_cuda_ms",

        "cached_candidate":
            "candidate_cached_mean_cuda_ms",

        "cached_target":
            "target_forward_cached_mean_cuda_ms",

        "cached_other":
            "other_cached_mean_cuda_ms",

        "direct_progress":
            "effective_progress",

        "aggregate_acceptance":
            "acceptance_rate",

        "residual":
            "request_residual_ms",

        "direct_latency":
            "clean_ms_per_token",

        "target_supplied":
            "mean_target_supplied",
    }

    for name, column in targets.items():

        is_cached = name.startswith("cached_")

        source = (
            cached_train
            if is_cached
            else train
        )

        x = (
            cached_x
            if is_cached
            else x_train
        )

        valid = source[column].notna()

        model = fit_ridge(
            x.loc[valid],
            source.loc[valid, column],
        )

        predictions[name] = (
            model.predict(x_test)
        )

        models[name] = coefficients(
            model,
            x_train.columns,
        )

    # Fit position-specific survival using only
    # training rows where the configured gamma
    # permits the corresponding prefix position.

    survival = np.zeros(
        (len(test), 8),
        dtype=float,
    )

    for j in range(1, 9):

        column = f"prefix_survival_{j}"

        train_mask = (
            train["gamma"] >= j
        )

        test_mask = (
            test["gamma"] >= j
        )

        model = fit_ridge(
            x_train.loc[train_mask],

            train.loc[train_mask, column],
        )

        if test_mask.any():

            survival[
                test_mask.to_numpy(),
                j - 1,
            ] = model.predict(
                x_test.loc[test_mask]
            )

        models[column] = coefficients(
            model,
            x_train.columns,
        )

    survival = np.clip(
        survival,
        0.0,
        1.0,
    )

    # Ensure survival probabilities are
    # monotonically nonincreasing.

    survival = np.minimum.accumulate(
        survival,
        axis=1,
    )

    gamma = test["gamma"].to_numpy()

    beta = np.clip(
        predictions["target_supplied"],
        0.0,
        1.0,
    )

    prefix_progress = (
        survival.sum(axis=1) + beta
    )

    predictions["prefix_progress"] = (
        np.clip(
            prefix_progress,
            1.0,
            gamma + 1.0,
        )
    )

    predictions["direct_progress"] = (
        np.clip(
            predictions["direct_progress"],
            1.0,
            gamma + 1.0,
        )
    )

    alpha = np.clip(
        predictions["aggregate_acceptance"],
        0.0,
        1.0,
    )

    predictions["aggregate_acceptance"] = alpha

    predictions["geometric_progress"] = (
        np.array([
            sum(a ** j for j in range(int(g) + 1))

            for a, g in zip(alpha, gamma)
        ])
    )

    # Constant verification comparison, estimated
    # using training cached iterations only.

    constant_target = np.average(
        cached_train[
            "target_forward_cached_mean_cuda_ms"
        ],

        weights=cached_train["cached_iterations"],
    )

    predictions["constant_target"] = np.full(
        len(test),
        constant_target,
    )

    models["constant_target"] = float(
        constant_target
    )

    for name in [
        "first_candidate",
        "first_target",
        "first_other",
        "cached_candidate",
        "cached_target",
        "cached_other",
    ]:

        predictions[name] = np.maximum(
            predictions[name],
            0.001,
        )

    predictions["direct_latency"] = np.maximum(
        predictions["direct_latency"],
        0.001,
    )

    for j in range(1, 9):

        predictions[
            f"prefix_survival_{j}"
        ] = survival[:, j - 1]

    return predictions, models


def compose_latency(
    predictions,
    output_length,
    progress_name,
    constant_target=False,
):

    n = np.maximum(
        np.asarray(output_length, dtype=float),
        1.0,
    )

    progress = predictions[progress_name]

    cached_iterations = np.maximum(
        0.0,
        n / progress - 1.0,
    )

    first = (
        predictions["first_candidate"]
        + predictions["first_target"]
        + predictions["first_other"]
    )

    target = (
        predictions["constant_target"]
        if constant_target
        else predictions["cached_target"]
    )

    cached = (
        predictions["cached_candidate"]
        + target
        + predictions["cached_other"]
    )

    stage_ms = (
        first
        + cached_iterations * cached
    )

    raw_total = (
        stage_ms + predictions["residual"]
    )

    total = np.maximum(
        raw_total,
        0.001,
    )

    return {
        "predicted_ms_per_token": total / n,

        "predicted_total_ms": total,

        "predicted_stage_ms": stage_ms,

        "predicted_cached_iterations":
            cached_iterations,

        "predicted_first_cost_ms": first,

        "predicted_cached_cost_ms": cached,

        "total_latency_clipped":
            raw_total <= 0.001,
    }


def fit_fold(train, test, fold):

    assert set(train["prompt_id"]).isdisjoint(
        test["prompt_id"]
    )

    records = []

    parameters = {}

    predicted_n, length_model = (
        fit_output_length(train, test)
    )

    test = test.copy()

    test["predicted_output_length"] = (
        predicted_n
    )

    parameters["output_length"] = length_model

    for mode in ["predictive", "explanatory"]:

        observed = mode == "explanatory"

        parameters[mode] = {}

        for condition in CONDITIONS:

            tr = train[
                train["condition"] == condition
            ]

            te = test[
                test["condition"] == condition
            ]

            predicted, models = fit_condition(
                tr,
                te,
                observed_length=observed,
            )

            parameters[mode][condition] = models

            n = (
                te["generated_tokens"].to_numpy()

                if observed

                else te[
                    "predicted_output_length"
                ].to_numpy()
            )

            out = te[
                KEYS + [
                    "dataset",
                    "input_tokens",
                    "cache_bucket",
                    "reference_output_tokens",
                    "generated_tokens",
                    "reference_match",
                    "common_correct",
                    "clean_wall_ms",
                    "clean_ms_per_token",
                    "effective_progress",
                    "iterations",
                    "first_iteration_cuda_ms",
                    "cached_mean_cuda_ms",
                    "request_residual_ms",
                ]
            ].copy()

            out["fold"] = fold
            out["mode"] = mode

            out["model_output_length"] = n

            for name, value in predicted.items():

                out[f"pred_{name}"] = value

            for name, progress, constant in [
                (
                    "empirical_prefix",
                    "prefix_progress",
                    False,
                ),
                (
                    "direct_progress",
                    "direct_progress",
                    False,
                ),
                (
                    "geometric",
                    "geometric_progress",
                    False,
                ),
                (
                    "prefix_constant_target",
                    "prefix_progress",
                    True,
                ),
            ]:

                composed = compose_latency(
                    predicted,
                    n,
                    progress,
                    constant_target=constant,
                )

                for field, value in composed.items():

                    out[f"{name}_{field}"] = value

            records.append(out)

    return (
        pd.concat(records, ignore_index=True),
        parameters,
    )


def error_summary(actual, predicted):

    actual = np.asarray(actual)

    predicted = np.asarray(predicted)

    return {
        "MAE": float(
            np.abs(actual - predicted).mean()
        ),

        "RMSE": float(
            np.sqrt(
                np.mean((actual - predicted) ** 2)
            )
        ),

        "MAPE_percent": float(
            100 * np.mean(
                np.abs(actual - predicted)
                / np.maximum(np.abs(actual), 1e-9)
            )
        ),

        "mean_signed_error": float(
            (predicted - actual).mean()
        ),
    }


def preliminary_errors(predictions):

    report = {}

    for mode, group in predictions.groupby("mode"):

        report[mode] = {
            "output_length": error_summary(
                group["generated_tokens"],
                group["model_output_length"],
            ),

            "direct_progress": error_summary(
                group["effective_progress"],
                group["pred_direct_progress"],
            ),

            "prefix_progress": error_summary(
                group["effective_progress"],
                group["pred_prefix_progress"],
            ),

            "geometric_progress": error_summary(
                group["effective_progress"],
                group["pred_geometric_progress"],
            ),

            "latency": {},
        }

        for model, column in [
            (
                "direct_latency",
                "pred_direct_latency",
            ),
            (
                "empirical_prefix",
                "empirical_prefix_predicted_ms_per_token",
            ),
            (
                "direct_progress",
                "direct_progress_predicted_ms_per_token",
            ),
            (
                "geometric",
                "geometric_predicted_ms_per_token",
            ),
            (
                "prefix_constant_target",
                "prefix_constant_target_predicted_ms_per_token",
            ),
        ]:

            report[mode]["latency"][model] = (
                error_summary(
                    group["clean_ms_per_token"],
                    group[column],
                )
            )

    return report


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_dataset()

    identities = (
        df[["prompt_id", "dataset"]]
        .drop_duplicates()
        .sort_values(
            ["dataset", "prompt_id"]
        )
        .reset_index(drop=True)
    )

    splitter = StratifiedKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    all_predictions = []

    fold_parameters = {}

    fold_assignments = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(
            identities,
            identities["dataset"],
        ),
        1,
    ):

        train_ids = set(
            identities.iloc[train_idx]["prompt_id"]
        )

        test_ids = set(
            identities.iloc[test_idx]["prompt_id"]
        )

        train = df[
            df["prompt_id"].isin(train_ids)
        ]

        test = df[
            df["prompt_id"].isin(test_ids)
        ]

        assert len(train_ids) == 72
        assert len(test_ids) == 18

        assert len(train) == 4320
        assert len(test) == 1080

        predictions, parameters = fit_fold(
            train,
            test,
            fold,
        )

        all_predictions.append(predictions)

        fold_parameters[str(fold)] = parameters

        for pid in sorted(test_ids):

            fold_assignments.append({
                "prompt_id": pid,
                "fold": fold,
            })

        print(json.dumps({
            "fold": fold,

            "training_prompts": len(train_ids),

            "test_prompts": len(test_ids),

            "training_trials": len(train),

            "test_trials": len(test),

            "prediction_rows": len(predictions),
        }), flush=True)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    assert len(predictions) == 10800

    assert not predictions.duplicated(
        KEYS + ["mode"]
    ).any()

    assignments = pd.DataFrame(
        fold_assignments
    )

    assert len(assignments) == 90

    assert assignments[
        "prompt_id"
    ].nunique() == 90

    prediction_path = (
        OUTPUT / "out_of_fold_predictions.csv"
    )

    predictions.to_csv(
        prediction_path,
        index=False,
    )

    fold_path = (
        OUTPUT / "prompt_fold_assignments.csv"
    )

    assignments.to_csv(
        fold_path,
        index=False,
    )

    parameter_path = (
        OUTPUT / "fitted_fold_parameters.json"
    )

    parameter_path.write_text(
        json.dumps(
            fold_parameters,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    # Descriptive full-workload fit for final
    # coefficient interpretation.
    #
    # These predictions are NOT used for held-out
    # performance or gamma-policy evaluation.

    full_parameters = {}

    for condition in CONDITIONS:

        group = df[
            df["condition"] == condition
        ]

        _, parameters = fit_condition(
            group,
            group,
            observed_length=False,
        )

        full_parameters[condition] = parameters

    full_path = (
        OUTPUT / "descriptive_full_fit.json"
    )

    full_path.write_text(
        json.dumps(
            full_parameters,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    preliminary = preliminary_errors(
        predictions
    )

    report = {
        "step": "7.2",

        "status": "model_fitting_completed",

        "source_dataset_sha256":
            COST_DATASET_SHA,

        "prompts": 90,

        "request_records": 5400,

        "iteration_records": 79086,

        "cross_validation": {
            "folds": FOLDS,
            "seed": SEED,
            "unit": "prompt",
            "stratification": "dataset",
            "training_prompts_per_fold": 72,
            "test_prompts_per_fold": 18,
        },

        "ridge_alpha": RIDGE_ALPHA,

        "hyperparameter_tuning": False,

        "prediction_rows": len(predictions),

        "preliminary_errors": preliminary,

        "artifacts": {
            path.name: {
                "bytes": path.stat().st_size,

                "sha256": file_sha256(path),
            }

            for path in [
                prediction_path,
                fold_path,
                parameter_path,
                full_path,
            ]
        },

        "limitations": [
            "Only 90 unique prompt clusters.",
            "Domain labels assumed known.",
            "Explanatory model uses observed output length.",
            "Predictive model estimates reference output length.",
            "Reference length may differ from actual generated length.",
            "Ridge regularization is fixed before evaluation.",
            "Prefix probabilities use bounded regularized regression.",
            "Predicted iteration count is a continuous approximation.",
            "Descriptive full-data fit is not held-out evaluation.",
            "Policy evaluation remains pending Step 7.3.",
        ],
    }

    path = OUTPUT / "model_fitting_summary.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    print("\n===== PRELIMINARY MODEL ERRORS =====")

    print(json.dumps(
        preliminary,
        indent=2,
    ))

    print("\n===== MODEL FITTING ARTIFACTS =====")

    print(json.dumps(
        report["artifacts"],
        indent=2,
    ))

    print("\nArtifact:", path)

    print(
        "Artifact SHA256:",
        file_sha256(path),
    )

    print("STEP 7.2 MODEL FITTING: COMPLETE")


if __name__ == "__main__":
    main()
