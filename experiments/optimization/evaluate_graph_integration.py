"""E17: Integrate graph candidates with HF target verification."""

import gc
import json
import os
import socket
import subprocess

from dataclasses import replace

import torch

from src.config import PROJECT_ROOT

from src.primary_inference import (
    load_primary_ar_generator,
)

from src.inference_protocol import (
    load_inference_protocol,
)

from src.reference_workload import (
    load_reference_workload,
    verify_reference_inputs,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    seal_record,
)

from src.speculative import SpeculativeGenerator

from src.graph_candidate_generator import (
    CACHE_BUCKETS,
    GraphDecoderPool,
    use_graph_candidates,
    profile_graph_components,
)

from experiments.baseline.benchmark_primary import (
    load_references,
)

from experiments.profiling.profile_components import (
    select_workload,
    validate_generation,
)

from experiments.distillation.evaluate_kd_variants import (
    load_variant,
)

from experiments.distillation.evaluate_distillation import (
    summarize_condition,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/optimization/e17"

HISTORICAL = (
    ROOT
    / "results/distillation/e15b"
    / "kd_variant_evaluation.json"
)

HISTORICAL_SHA = (
    "5ebdb61ae1c16f1191a151f3aeb074ebb"
    "8c76d4ec1893cc8426aa961b7c122f3"
)

CONDITIONS = {
    "C": "A",
    "D": "B1",
}

GAMMA = 4


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def historical_outputs():

    assert (
        file_sha256(HISTORICAL)
        == HISTORICAL_SHA
    )

    data = json.loads(
        HISTORICAL.read_text()
    )

    outputs = {}

    for row in data["trials"]:

        if row["repetition"] != 1:

            continue

        if row["condition"] not in ("A", "B1"):

            continue

        key = (
            row["condition"],
            row["identity"]["prompt_id"],
        )

        outputs[key] = (
            row["clean"]["generated_token_ids"]
        )

    assert len(outputs) == 60

    return outputs


def statistic_delta(before, after):

    output = {}

    for capacity, entry in after.items():

        previous = before[capacity]["statistics"]

        current = entry["statistics"]

        output[capacity] = {
            key: current[key] - previous[key]

            for key in current
        }

    return output


def run_trial(
    sd,
    pool,
    protocol,
    item,
    reference,
    condition,
    historical,
):

    identity = item["identity"]

    record = item["record"]

    prompt_id = identity["prompt_id"]

    verify_reference_inputs(
        sd,
        item,
        protocol,
    )

    def generate():

        return sd.generate(
            prompt=record.prompt,

            prompt_id=prompt_id,

            config=protocol.generation,
        )

    with use_graph_candidates(
        sd.model,
        sd.draft_model,
        pool,
    ):

        before = pool.snapshot()

        clean = generate()

        after = pool.snapshot()

        clean_statistics = statistic_delta(
            before,
            after,
        )

        with profile_graph_components(
            sd.model,
            sd.draft_model,
            pool,
            GAMMA,
        ) as recorder:

            profiled = generate()

        profile = recorder.summarize(
            profiled
        )

    for result in (clean, profiled):

        validate_generation(
            result,

            record,

            sd.tokenizer.eos_token_id,
        )

    graph_calls = sum(
        entry["graph_decode_calls"]

        for entry in clean_statistics.values()
    )

    measured_graph_calls = profile[
        "components"
    ].get(
        "draft_graph_replay",
        {},
    ).get("calls", 0)

    return seal_record({
        "condition": condition,

        "identity": identity,

        "gamma": GAMMA,

        "repetition": 1,

        "execution_order": [
            "clean",
            "profile",
        ],

        "reference_output_tokens":
            reference["generated_tokens"],

        "clean": clean.to_dict(),

        "profiled_generation":
            profiled.to_dict(),

        "profile": profile,

        "clean_reference_match": (
            clean.generated_token_ids
            == reference["generated_token_ids"]
        ),

        "profile_reference_match": (
            profiled.generated_token_ids
            == reference["generated_token_ids"]
        ),

        "profile_clean_match": (
            profiled.generated_token_ids
            == clean.generated_token_ids
        ),

        "historical_baseline_match": (
            clean.generated_token_ids
            == historical
        ),

        "historical_baseline_condition":
            CONDITIONS[condition],

        "graph_statistics":
            clean_statistics,

        "clean_graph_decode_calls":
            graph_calls,

        "profiled_graph_decode_calls":
            measured_graph_calls,
    })


@torch.inference_mode()
def main():

    assert not git_output(
        "status",
        "--porcelain",
    ), "Working tree must be clean."

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_path = (
        OUTPUT / "graph_integration.json"
    )

    assert not artifact_path.exists()

    protocol = load_inference_protocol()

    assert not protocol.generation.do_sample

    workload = load_reference_workload(
        protocol
    )

    references = load_references(
        workload,
        protocol,
    )

    selected = select_workload(
        workload,
        references,
    )

    assert len(selected) == 30

    historical = historical_outputs()

    selection_path = (
        ROOT / "docs/final_draft_selection.json"
    )

    selection = json.loads(
        selection_path.read_text()
    )

    assert selection["selected_model"] == "B1"

    assert file_sha256(
        ROOT / selection["model_path"]
        / "model.safetensors"
    ) == selection["model_weights_sha256"]

    # Initialize every bucket required by the
    # complete frozen workload, not just E17.

    required = [
        item["identity"]["input_tokens"]
        + protocol.generation.max_new_tokens

        for item in workload
    ]

    ar, loaded_protocol = (
        load_primary_ar_generator()
    )

    assert loaded_protocol == protocol

    results = []

    pools = {}

    print("===== E17 GRAPH INTEGRATION =====")

    print("Prompts:", len(selected))

    print("Expected generations: 120")

    for condition, draft_condition in CONDITIONS.items():

        print(
            "\n===== CONDITION",
            condition,
            "=====",
            flush=True,
        )

        draft = load_variant(
            draft_condition,
            protocol,
        )

        sd = SpeculativeGenerator(
            target_model=ar.model,

            draft_model=draft,

            tokenizer=ar.tokenizer,

            device=protocol.device,

            gamma=GAMMA,
        )

        pool = GraphDecoderPool(draft)

        print(
            "Initializing graph buckets...",
            flush=True,
        )

        pool.initialize(required)

        pools[condition] = {
            "initialization": pool.snapshot(),
        }

        # Warm generation after graph capture.

        with use_graph_candidates(
            ar.model,
            draft,
            pool,
        ):

            sd.warmup(
                "The future of artificial intelligence is",

                config=replace(
                    protocol.generation,

                    max_new_tokens=8,
                ),

                iterations=2,
            )

        for item in selected:

            prompt_id = item["identity"]["prompt_id"]

            row = run_trial(
                sd=sd,

                pool=pool,

                protocol=protocol,

                item=item,

                reference=references[prompt_id],

                condition=condition,

                historical=historical[
                    draft_condition,
                    prompt_id,
                ],
            )

            results.append(row)

            print(json.dumps({
                "condition": condition,

                "prompt_id": prompt_id,

                "latency_ms":
                    row["clean"][
                        "latency_ms_per_token"
                    ],

                "reference_match":
                    row["clean_reference_match"],

                "historical_baseline_match":
                    row["historical_baseline_match"],

                "clean_profile_match":
                    row["profile_clean_match"],

                "graph_decode_calls":
                    row["clean_graph_decode_calls"],

                "profiled_graph_decode_calls":
                    row["profiled_graph_decode_calls"],
            }), flush=True)

        pools[condition]["final"] = (
            pool.snapshot()
        )

        del pool
        del sd
        del draft

        gc.collect()

        torch.cuda.empty_cache()

    assert len(results) == 60

    summaries = {}

    for condition in CONDITIONS:

        rows = [
            row for row in results
            if row["condition"] == condition
        ]

        assert len(rows) == 30

        summaries[condition] = {
            "components":
                summarize_condition(rows),

            "reference_matches": sum(
                row["clean_reference_match"]
                for row in rows
            ),

            "historical_baseline_matches": sum(
                row["historical_baseline_match"]
                for row in rows
            ),

            "clean_profile_matches": sum(
                row["profile_clean_match"]
                for row in rows
            ),

            "graph_decode_calls": sum(
                row["clean_graph_decode_calls"]
                for row in rows
            ),

            "profiled_graph_decode_calls": sum(
                row["profiled_graph_decode_calls"]
                for row in rows
            ),

            "graph_decode_count_matches": sum(
                row["clean_graph_decode_calls"]
                == row["profiled_graph_decode_calls"]

                for row in rows
            ),
        }

    all_clean_profile_match = all(
        row["profile_clean_match"]
        for row in results
    )

    all_graph_counts_match = all(
        row["clean_graph_decode_calls"]
        == row["profiled_graph_decode_calls"]

        for row in results
    )

    graph_usage_confirmed = all(
        summaries[condition]["graph_decode_calls"] > 0

        for condition in CONDITIONS
    )

    passed = (
        all_clean_profile_match
        and all_graph_counts_match
        and graph_usage_confirmed
    )

    artifact = {
        "experiment_id": "E17",

        "status": (
            "completed"
            if passed
            else "integration_failed"
        ),

        "execution": {
            "git_commit":
                git_output("rev-parse", "HEAD"),

            "hostname": socket.gethostname(),

            "slurm_job_id":
                os.environ.get("SLURM_JOB_ID"),

            "gpu":
                torch.cuda.get_device_name(0),
        },

        "configuration": {
            "protocol": protocol.to_dict(),

            "conditions": CONDITIONS,

            "gamma": GAMMA,

            "cache_buckets": CACHE_BUCKETS,

            "prompts": len(selected),

            "repetitions": 1,
        },

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in [
                "src/graph_candidate_generator.py",
                "src/cuda_graph_decoder.py",
                "src/component_profiler.py",
                "experiments/optimization/evaluate_graph_integration.py",
                "experiments/optimization/cuda_graph_feasibility.py",
            ]
        },

        "historical_e15b_sha256":
            HISTORICAL_SHA,

        "selected_draft_manifest_sha256":
            file_sha256(selection_path),

        "completed_trials": len(results),

        "completed_generations":
            2 * len(results),

        "graph_initialization":
            pools,

        "all_clean_profile_match":
            all_clean_profile_match,

        "all_graph_counts_match":
            all_graph_counts_match,

        "graph_usage_confirmed":
            graph_usage_confirmed,

        "summary": summaries,

        "trials": results,
    }

    atomic_write_json(
        artifact_path,
        artifact,
    )

    print("\n===== E17 SUMMARY =====")

    print(json.dumps(
        summaries,
        indent=2,
    ))

    print("\n===== GRAPH INITIALIZATION =====")

    print(json.dumps(
        pools,
        indent=2,
    ))

    print(
        "Clean/profile agreement:",
        all_clean_profile_match,
    )

    print(
        "Graph count agreement:",
        all_graph_counts_match,
    )

    print(
        "Graph usage confirmed:",
        graph_usage_confirmed,
    )

    print("Artifact:", artifact_path)

    print(
        "Artifact SHA256:",
        file_sha256(artifact_path),
    )

    if not passed:

        raise RuntimeError(
            "E17 integration checks failed"
        )

    print("E17 graph integration: COMPLETE")


if __name__ == "__main__":
    main()
