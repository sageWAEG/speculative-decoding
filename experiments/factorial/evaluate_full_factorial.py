"""E20: Full 300-prompt matched factorial evaluation."""

import gc
import json
import os
import random
import socket
import subprocess

from contextlib import nullcontext
from pathlib import Path

import torch

from src.config import PROJECT_ROOT

from src.primary_inference import (
    load_primary_ar_generator,
)

from src.reference_workload import (
    load_reference_workload,
    verify_reference_inputs,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    seal_record,
)

from src.speculative import SpeculativeGenerator

from src.graph_candidate_generator import (
    CACHE_BUCKETS,
    GraphDecoderPool,
    use_graph_candidates,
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

from experiments.optimization.evaluate_matched_optimization import (
    calculate_factorial,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/factorial/e20"

GAMMA = 4

SEED = 42

REPETITIONS = 3

CONDITIONS = {
    "A": ("A", False),
    "B": ("B1", False),
    "C": ("A", True),
    "D": ("B1", True),
}

ORDERS = [
    ["A", "C", "D", "B"],
    ["B", "D", "C", "A"],
    ["C", "A", "B", "D"],
]

OPTIMIZATION_MANIFEST_SHA = (
    "8f76789a10569cbfb2c03d569ff18d611"
    "204763afc668c25ba5ed8c8486cdac2"
)

DRAFT_SELECTION_SHA = (
    "9f83abe3df12cf3abcfc77858383c2e50"
    "b17515bbeabfcf4c5ae5d598e2aa6bb"
)


def git(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def release_memory():

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


def verify_frozen_implementation():

    manifest_path = (
        ROOT / "docs/optimization_manifest.json"
    )

    assert (
        file_sha256(manifest_path)
        == OPTIMIZATION_MANIFEST_SHA
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    for name, expected in (
        manifest["implementation_sha256"].items()
    ):

        assert file_sha256(
            ROOT / name
        ) == expected, name

    selection_path = (
        ROOT / "docs/final_draft_selection.json"
    )

    assert (
        file_sha256(selection_path)
        == DRAFT_SELECTION_SHA
    )

    selection = json.loads(
        selection_path.read_text()
    )

    assert selection["selected_model"] == "B1"

    weights = (
        ROOT / selection["model_path"]
        / "model.safetensors"
    )

    assert (
        file_sha256(weights)
        == selection["model_weights_sha256"]
    )

    assert tuple(
        manifest["cache_buckets"]
    ) == CACHE_BUCKETS

    print("Frozen implementation: PASS")

    return manifest, selection


def choose_warmup_prompts(workload, protocol):

    representatives = {}

    for item in workload:

        required = (
            item["identity"]["input_tokens"]
            + protocol.generation.max_new_tokens
        )

        capacity = next(
            bucket for bucket in CACHE_BUCKETS
            if required <= bucket
        )

        if capacity not in representatives:

            representatives[capacity] = item

    return [
        representatives[capacity]

        for capacity in sorted(representatives)
    ]


def graph_statistics(pool):

    if pool is None:

        return {}

    output = {}

    for capacity, decoder in (
        pool.decoders.items()
    ):

        for name, value in (
            decoder.statistics.items()
        ):

            output[name] = (
                output.get(name, 0) + value
            )

    return output


def run_block(
    sd,
    pool,
    condition,
    repetition,
    items,
    warmup_items,
    references,
    protocol,
    focused_ids,
    signature_hash,
    execution,
):

    rows = []

    context = (
        use_graph_candidates(
            sd.model,
            sd.draft_model,
            pool,
        )

        if pool is not None

        else nullcontext()
    )

    with context:

        # Warm one representative per required
        # capacity, with the same output budget
        # for eager and optimized conditions.

        for item in warmup_items:

            sd.warmup(
                item["record"].prompt,

                config=protocol.generation,

                iterations=1,
            )

        for index, item in enumerate(items, 1):

            identity = item["identity"]

            pid = identity["prompt_id"]

            record = item["record"]

            reference = references[pid]

            verify_reference_inputs(
                sd,
                item,
                protocol,
            )

            before = graph_statistics(pool)

            result = sd.generate(
                prompt=record.prompt,

                prompt_id=pid,

                config=protocol.generation,
            )

            after = graph_statistics(pool)

            validate_generation(
                result,
                record,
                sd.tokenizer.eos_token_id,
            )

            statistics = {
                name: value - before.get(name, 0)

                for name, value in after.items()
            }

            match = (
                result.generated_token_ids
                == reference["generated_token_ids"]
            )

            row = seal_record({
                "experiment_signature_sha256":
                    signature_hash,

                "execution": execution,

                "condition": condition,

                "repetition": repetition,

                "gamma": GAMMA,

                "identity": identity,

                "previously_focused":
                    pid in focused_ids,

                "optimized_execution":
                    pool is not None,

                "clean":
                    result.to_dict(),

                "reference_output_tokens":
                    reference["generated_tokens"],

                "clean_reference_match":
                    match,

                "graph_statistics":
                    statistics,

                "graph_decode_calls":
                    statistics.get(
                        "graph_decode_calls",
                        0,
                    ),
            })

            rows.append(row)

            if (
                index % 10 == 0
                or index == len(items)
                or not match
            ):

                print(json.dumps({
                    "condition": condition,
                    "repetition": repetition,
                    "progress":
                        f"{index}/{len(items)}",

                    "prompt_id": pid,

                    "latency_ms":
                        result.latency_ms_per_token,

                    "reference_match": match,

                    "graph_calls":
                        row["graph_decode_calls"],
                }), flush=True)

    return rows


def summarize(rows):

    result = {}

    for condition in CONDITIONS:

        group = [
            row for row in rows
            if row["condition"] == condition
        ]

        if not group:
            continue

        total_seconds = sum(
            row["clean"]["wall_time_seconds"]
            for row in group
        )

        total_tokens = sum(
            row["clean"]["generated_tokens"]
            for row in group
        )

        result[condition] = {
            "trials": len(group),

            "reference_matches": sum(
                row["clean_reference_match"]
                for row in group
            ),

            "pooled_ms_per_token":
                1000 * total_seconds
                / total_tokens,

            "mean_ms_per_token": (
                sum(
                    row["clean"]["latency_ms_per_token"]
                    for row in group
                )
                / len(group)
            ),

            "tokens_per_second":
                total_tokens / total_seconds,

            "emitted_tokens":
                total_tokens,

            "total_generation_seconds":
                total_seconds,

            "graph_decode_calls": sum(
                row["graph_decode_calls"]
                for row in group
            ),

            "maximum_peak_allocated_gib": max(
                row["clean"]["peak_allocated_gib"]
                for row in group
            ),

            "maximum_peak_reserved_gib": max(
                row["clean"]["peak_reserved_gib"]
                for row in group
            ),
        }

    return result


def common_correct_prompts(rows):

    groups = {}

    for row in rows:

        pid = row["identity"]["prompt_id"]

        groups.setdefault(pid, []).append(row)

    correct = []

    for pid, group in groups.items():

        assert len(group) == (
            len(CONDITIONS) * REPETITIONS
        )

        assert len({
            (
                row["condition"],
                row["repetition"],
            )

            for row in group
        }) == 12

        if all(
            row["clean_reference_match"]
            for row in group
        ):

            correct.append(pid)

    return sorted(correct)


@torch.inference_mode()
def main():

    assert not git("status", "--porcelain")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_path = (
        OUTPUT / "full_factorial.json"
    )

    assert not artifact_path.exists()

    # Avoid accidentally mixing records from
    # separate experimental invocations.

    assert not list(
        OUTPUT.glob("*_rep*.json")
    ), "Existing E20 block artifacts found."

    manifest, selection = (
        verify_frozen_implementation()
    )

    ar, protocol = load_primary_ar_generator()

    assert not protocol.generation.do_sample

    workload = load_reference_workload(
        protocol
    )

    references = load_references(
        workload,
        protocol,
    )

    assert len(workload) == 300

    focused = select_workload(
        workload,
        references,
    )

    focused_ids = {
        item["identity"]["prompt_id"]
        for item in focused
    }

    assert len(focused_ids) == 30

    required = [
        item["identity"]["input_tokens"]
        + protocol.generation.max_new_tokens

        for item in workload
    ]

    warmup_items = choose_warmup_prompts(
        workload,
        protocol,
    )

    signature = {
        "experiment_id": "E20",

        "protocol": protocol.to_dict(),

        "conditions": CONDITIONS,

        "orders": ORDERS,

        "gamma": GAMMA,

        "repetitions": REPETITIONS,

        "seed": SEED,

        "measurement_mode":
            "clean_generation_only",

        "cache_buckets":
            CACHE_BUCKETS,

        "optimization_manifest_sha256":
            OPTIMIZATION_MANIFEST_SHA,

        "draft_selection_sha256":
            DRAFT_SELECTION_SHA,

        "selected_draft_weights_sha256":
            selection["model_weights_sha256"],

        "workload": [
            item["identity"]
            for item in workload
        ],

        "focused_prompt_ids":
            sorted(focused_ids),

        "warmup_prompt_ids": [
            item["identity"]["prompt_id"]
            for item in warmup_items
        ],

        "source_sha256": {
            str(Path(__file__).relative_to(ROOT)):
                file_sha256(Path(__file__)),

            **manifest["implementation_sha256"],
        },

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                __import__("transformers").__version__,

            "cuda": torch.version.cuda,
        },
    }

    signature_hash = json_sha256(signature)

    execution = {
        "git_commit":
            git("rev-parse", "HEAD"),

        "hostname":
            socket.gethostname(),

        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),

        "gpu":
            torch.cuda.get_device_name(0),
    }

    results = []

    initialization = []

    draft = None
    sd = None
    resident = None

    print("===== E20 FULL FACTORIAL =====")

    print("Prompts:", len(workload))

    print("Signature:", signature_hash)

    print("Expected generations: 3600")

    for repetition, order in enumerate(
        ORDERS,
        1,
    ):

        items = sorted(
            workload,

            key=lambda item:
                item["identity"]["prompt_id"],
        )

        random.Random(
            SEED + repetition
        ).shuffle(items)

        # The same prompt order is used for all
        # conditions within each repetition.

        for condition in order:

            draft_name, optimized = (
                CONDITIONS[condition]
            )

            print(
                f"\n===== {condition} REP "
                f"{repetition} =====",
                flush=True,
            )

            if resident != draft_name:

                del sd
                del draft

                release_memory()

                draft = load_variant(
                    draft_name,
                    protocol,
                )

                sd = SpeculativeGenerator(
                    target_model=ar.model,

                    draft_model=draft,

                    tokenizer=ar.tokenizer,

                    device=protocol.device,

                    gamma=GAMMA,
                )

                resident = draft_name

            pool = None

            if optimized:

                pool = GraphDecoderPool(draft)

                pool.initialize(required)

            rows = run_block(
                sd=sd,

                pool=pool,

                condition=condition,

                repetition=repetition,

                items=items,

                warmup_items=warmup_items,

                references=references,

                protocol=protocol,

                focused_ids=focused_ids,

                signature_hash=signature_hash,

                execution=execution,
            )

            graph_snapshot = None

            if pool is not None:

                graph_snapshot = pool.snapshot()

                initialization.append({
                    "condition": condition,

                    "repetition": repetition,

                    "buckets": graph_snapshot,
                })

            block_path = OUTPUT / (
                f"{condition}_rep{repetition}.json"
            )

            atomic_write_json(
                block_path,
                {
                    "signature_sha256":
                        signature_hash,

                    "condition":
                        condition,

                    "repetition":
                        repetition,

                    "execution":
                        execution,

                    "trials":
                        rows,

                    "graph_initialization":
                        graph_snapshot,
                },
            )

            results.extend(rows)

            print(
                "Completed generations:",
                len(results),
                "/ 3600",
                flush=True,
            )

            del pool

            release_memory()

    assert len(results) == 3600

    summary = summarize(results)

    correct_ids = common_correct_prompts(
        results
    )

    correct_set = set(correct_ids)

    common_rows = [
        row for row in results
        if row["identity"]["prompt_id"]
        in correct_set
    ]

    additional_rows = [
        row for row in results
        if not row["previously_focused"]
    ]

    focused_rows = [
        row for row in results
        if row["previously_focused"]
    ]

    assert len(additional_rows) == 3240

    assert len(focused_rows) == 360

    domain_results = {}

    for dataset in [
        "cnn_dailymail",
        "gsm8k",
        "humaneval",
    ]:

        group = [
            row for row in results
            if row["identity"]["dataset"]
            == dataset
        ]

        assert len(group) == 1200

        domain_results[dataset] = {
            "summary": summarize(group),

            "factorial_effects":
                calculate_factorial(group),
        }

    graph_active = all(
        summary[c]["graph_decode_calls"] > 0
        for c in ["C", "D"]
    )

    assert all(
        summary[c]["graph_decode_calls"] == 0
        for c in ["A", "B"]
    )

    effects = calculate_factorial(results)

    common_effects = (
        calculate_factorial(common_rows)
        if common_rows else None
    )

    additional_effects = (
        calculate_factorial(additional_rows)
    )

    artifact = {
        "experiment_id": "E20",

        "status": (
            "completed"
            if graph_active
            else "diagnostic_failure"
        ),

        "signature":
            signature,

        "signature_sha256":
            signature_hash,

        "execution":
            execution,

        "completed_generations":
            len(results),

        "summary":
            summary,

        "factorial_effects":
            effects,

        "common_correct_prompt_ids":
            correct_ids,

        "common_correct_summary":
            summarize(common_rows),

        "common_correct_factorial_effects":
            common_effects,

        "additional_270_summary":
            summarize(additional_rows),

        "additional_270_factorial_effects":
            additional_effects,

        "focused_30_summary":
            summarize(focused_rows),

        "focused_30_factorial_effects":
            calculate_factorial(focused_rows),

        "domain_results":
            domain_results,

        "graph_initialization":
            initialization,

        "trials":
            results,
    }

    atomic_write_json(
        artifact_path,
        artifact,
    )

    print("\n===== E20 OVERALL RESULTS =====")

    print(json.dumps(
        summary,
        indent=2,
    ))

    print("\n===== FACTORIAL EFFECTS =====")

    print(json.dumps(
        effects,
        indent=2,
    ))

    print(
        "\nCommon-correct prompts:",
        len(correct_ids),
        "/ 300",
    )

    print("\n===== COMMON-CORRECT EFFECTS =====")

    print(json.dumps(
        common_effects,
        indent=2,
    ))

    print("\n===== ADDITIONAL 270 PROMPTS =====")

    print(json.dumps(
        additional_effects,
        indent=2,
    ))

    print("\n===== DOMAIN RESULTS =====")

    print(json.dumps(
        domain_results,
        indent=2,
    ))

    print("\nArtifact:", artifact_path)

    print(
        "Artifact SHA256:",
        file_sha256(artifact_path),
    )

    print("E20 status:", artifact["status"])

    if not graph_active:

        raise RuntimeError(
            "Optimized graph usage not confirmed"
        )


if __name__ == "__main__":
    main()
