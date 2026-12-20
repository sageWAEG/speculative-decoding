"""Statistical analysis of the supplemental E21b gamma sweep."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.config import PROJECT_ROOT
from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    verify_record_checksum,
)


ROOT = PROJECT_ROOT

SOURCE = (
    ROOT / "results/factorial/e21b"
    / "extended_gamma_sweep.json"
)

OUTPUT = ROOT / "results/factorial/e21b/analysis"

EXPECTED_SHA256 = (
    "ece7f3807f01125dc700fb3a15ea09cc8"
    "20ee123ecfe8dbd26e8d09ea83f8c83"
)

CONDITIONS = ["C", "D"]
GAMMAS = [8, 10, 12, 16]
REPETITIONS = [1, 2, 3]

BOOTSTRAP_REPLICATES = 10000
SEED = 42


def interval(estimate, samples):
    low, high = np.percentile(
        samples, [2.5, 97.5]
    )

    return {
        "estimate": float(estimate),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def analyze_subset(index, datasets, prompt_ids):

    prompt_ids = sorted(prompt_ids)

    assert prompt_ids

    # Dimensions:
    # prompt × condition × gamma × repetition

    shape = (
        len(prompt_ids),
        len(CONDITIONS),
        len(GAMMAS),
        len(REPETITIONS),
    )

    seconds = np.zeros(shape, dtype=np.float64)
    tokens = np.zeros(shape, dtype=np.float64)
    latency = np.zeros(shape, dtype=np.float64)

    for i, pid in enumerate(prompt_ids):
        for c, condition in enumerate(CONDITIONS):
            for g, gamma in enumerate(GAMMAS):
                for r, repetition in enumerate(REPETITIONS):

                    row = index[
                        (pid, condition, gamma, repetition)
                    ]

                    clean = row["clean"]

                    seconds[i, c, g, r] = (
                        clean["wall_time_seconds"]
                    )

                    tokens[i, c, g, r] = (
                        clean["generated_tokens"]
                    )

                    latency[i, c, g, r] = (
                        clean["latency_ms_per_token"]
                    )

    assert np.all(seconds > 0)
    assert np.all(tokens > 0)
    assert np.all(latency > 0)

    assert np.allclose(
        latency,
        1000 * seconds / tokens,
    )

    prompt_seconds = seconds.sum(axis=3)
    prompt_tokens = tokens.sum(axis=3)
    prompt_mean_latency = latency.mean(axis=3)

    pooled = (
        1000 * prompt_seconds.sum(axis=0)
        / prompt_tokens.sum(axis=0)
    )

    mean = prompt_mean_latency.mean(axis=0)

    # Preserve domain composition and resample
    # complete paired prompt clusters.

    rng = np.random.default_rng(SEED)

    domains = sorted({
        datasets[pid] for pid in prompt_ids
    })

    draws = []

    for domain in domains:

        positions = np.array([
            i for i, pid in enumerate(prompt_ids)
            if datasets[pid] == domain
        ])

        sampled = rng.choice(
            positions,
            size=(
                BOOTSTRAP_REPLICATES,
                len(positions),
            ),
            replace=True,
        )

        draws.append(sampled)

    indices = np.concatenate(draws, axis=1)

    pooled_bootstrap = (
        1000 * prompt_seconds[indices].sum(axis=1)
        / prompt_tokens[indices].sum(axis=1)
    )

    mean_bootstrap = (
        prompt_mean_latency[indices].mean(axis=1)
    )

    results = {}

    for c, condition in enumerate(CONDITIONS):

        results[condition] = {}

        for g, gamma in enumerate(GAMMAS):

            results[condition][str(gamma)] = {
                "pooled_latency": interval(
                    pooled[c, g],
                    pooled_bootstrap[:, c, g],
                ),

                "mean_latency": interval(
                    mean[c, g],
                    mean_bootstrap[:, c, g],
                ),

                "pooled_speedup_vs_gamma8": interval(
                    pooled[c, 0] / pooled[c, g],
                    pooled_bootstrap[:, c, 0]
                    / pooled_bootstrap[:, c, g],
                ),

                "mean_speedup_vs_gamma8": interval(
                    mean[c, 0] / mean[c, g],
                    mean_bootstrap[:, c, 0]
                    / mean_bootstrap[:, c, g],
                ),
            }

    # Matched comparison between optimized original
    # and optimized distilled drafts at each gamma.

    distillation_effects = {}

    for g, gamma in enumerate(GAMMAS):

        distillation_effects[str(gamma)] = {
            "pooled_speedup_C_vs_D": interval(
                pooled[0, g] / pooled[1, g],
                pooled_bootstrap[:, 0, g]
                / pooled_bootstrap[:, 1, g],
            ),

            "mean_speedup_C_vs_D": interval(
                mean[0, g] / mean[1, g],
                mean_bootstrap[:, 0, g]
                / mean_bootstrap[:, 1, g],
            ),
        }

    return {
        "unique_prompts": len(prompt_ids),

        "domain_counts": dict(Counter(
            datasets[pid] for pid in prompt_ids
        )),

        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "seed": SEED,
        "resampling_unit": "paired_prompt",
        "stratified_by_domain": True,

        "conditions": results,

        "distillation_effects": distillation_effects,

        "best_tested_gamma": {
            condition: {
                "pooled": GAMMAS[
                    int(np.argmin(pooled[c]))
                ],
                "mean": GAMMAS[
                    int(np.argmin(mean[c]))
                ],
            }
            for c, condition in enumerate(CONDITIONS)
        },
    }


def main():

    assert file_sha256(SOURCE) == EXPECTED_SHA256

    artifact = json.loads(SOURCE.read_text())

    assert artifact["status"] == "completed"
    assert artifact["completed_generations"] == 2160

    assert (
        json_sha256(artifact["signature"])
        == artifact["signature_sha256"]
    )

    rows = artifact["trials"]

    assert len(rows) == 2160

    index = {}
    datasets = {}

    for row in rows:

        verify_record_checksum(row)

        pid = row["identity"]["prompt_id"]
        dataset = row["identity"]["dataset"]

        key = (
            pid,
            row["condition"],
            row["gamma"],
            row["repetition"],
        )

        assert key not in index

        assert (
            row["experiment_signature_sha256"]
            == artifact["signature_sha256"]
        )

        clean = row["clean"]

        assert clean["gamma"] == row["gamma"]

        assert (
            clean["generated_tokens"]
            == len(clean["generated_token_ids"])
        )

        if pid in datasets:
            assert datasets[pid] == dataset

        datasets[pid] = dataset
        index[key] = row

    prompt_ids = sorted(datasets)

    assert len(prompt_ids) == 90

    expected_keys = {
        (pid, condition, gamma, repetition)
        for pid in prompt_ids
        for condition in CONDITIONS
        for gamma in GAMMAS
        for repetition in REPETITIONS
    }

    assert set(index) == expected_keys

    print("Source artifact checksum: PASS")
    print("Experiment signature: PASS")
    print("Trial checksums: PASS")
    print("Matched trial coverage: PASS")

    common_correct = []

    for pid in prompt_ids:

        correct = all(
            index[
                (pid, condition, gamma, repetition)
            ]["clean_reference_match"]

            for condition in CONDITIONS
            for gamma in GAMMAS
            for repetition in REPETITIONS
        )

        if correct:
            common_correct.append(pid)

    excluded = sorted(
        set(prompt_ids) - set(common_correct)
    )

    # Exact output consistency relative to gamma 8.

    correctness = {}

    for condition in CONDITIONS:

        correctness[condition] = {}

        for gamma in GAMMAS:

            matches = 0
            reference_matches = 0
            length_matches = 0
            mismatched_prompts = set()

            for pid in prompt_ids:
                for repetition in REPETITIONS:

                    row = index[
                        (pid, condition, gamma, repetition)
                    ]

                    anchor = index[
                        (pid, condition, 8, repetition)
                    ]

                    output = row["clean"]["generated_token_ids"]

                    anchor_output = (
                        anchor["clean"]["generated_token_ids"]
                    )

                    same_output = output == anchor_output

                    matches += int(same_output)

                    length_matches += int(
                        len(output) == len(anchor_output)
                    )

                    reference_matches += int(
                        row["clean_reference_match"]
                    )

                    if not same_output:
                        mismatched_prompts.add(pid)

            correctness[condition][str(gamma)] = {
                "paired_generations": 270,
                "exact_matches_vs_gamma8": matches,
                "length_matches_vs_gamma8": length_matches,
                "autoregressive_reference_matches":
                    reference_matches,
                "mismatched_prompt_ids":
                    sorted(mismatched_prompts),
            }

    result = {
        "experiment_id": "E21b_analysis",

        "source_sha256": file_sha256(SOURCE),

        "analysis_source_sha256":
            file_sha256(Path(__file__)),

        "full_workload": analyze_subset(
            index, datasets, prompt_ids
        ),

        "common_correct_workload": analyze_subset(
            index, datasets, common_correct
        ),

        "correctness": correctness,

        "excluded_prompt_ids": excluded,

        "limitations": [
            "Intervals reflect prompt-resampling uncertainty.",
            "GPU allocation variability is not estimated.",
            "Exploratory intervals are not multiplicity-adjusted.",
            "Best tested gamma applies only to the extended grid.",
            "Common-correct results are conditional on observed "
            "autoregressive agreement.",
        ],
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    destination = OUTPUT / "extended_gamma_analysis.json"

    atomic_write_json(destination, result)

    print("\n===== COMMON-CORRECT WORKLOAD =====")
    print("Prompts:", len(common_correct), "/ 90")
    print("Excluded:", excluded)

    print("\n===== FULL-WORKLOAD BOOTSTRAP =====")
    print(json.dumps(result["full_workload"], indent=2))

    print("\n===== COMMON-CORRECT BOOTSTRAP =====")
    print(json.dumps(
        result["common_correct_workload"],
        indent=2,
    ))

    print("\n===== TOKEN-LEVEL CORRECTNESS =====")
    print(json.dumps(correctness, indent=2))

    print("\nArtifact:", destination)
    print("Artifact SHA256:", file_sha256(destination))
    print("E21b statistical analysis: COMPLETE")


if __name__ == "__main__":
    main()
