"""E15: Matched original-versus-distilled draft evaluation."""

import gc
import json
import os
import socket
import subprocess

from dataclasses import replace
from datetime import datetime, timezone

import torch

from transformers import AutoModelForCausalLM

from src.config import PROJECT_ROOT

from src.model_loader import load_model

from src.primary_inference import (
    load_primary_ar_generator,
    validate_loaded_model,
)

from src.inference_protocol import (
    load_inference_protocol,
)

from src.speculative import SpeculativeGenerator

from src.reference_workload import (
    load_reference_workload,
    verify_reference_inputs,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    seal_record,
    verify_record_checksum,
)

from src.component_profiler import profile_components

from experiments.baseline.benchmark_primary import (
    load_references,
)

from experiments.baseline.multidomain_pilot import (
    validate_generation,
)

from experiments.profiling.profile_components import (
    select_workload,
    summarize,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/distillation/e15"

MERGED_MODEL = (
    ROOT / "checkpoints/distillation/student_merged_fp16"
)

MERGE_SUMMARY = (
    ROOT / "results/distillation/student_merge_summary.json"
)

HISTORICAL_PROFILE = (
    ROOT / "results/profiling/component_sweep/component_sweep.json"
)

GAMMA = 4
REPETITIONS = 3

EXPECTED_MERGE_SHA = (
    "ede55395131eaec736dafd6e972d16493"
    "253946ec12f0cc7b4b62ae371bdbf5c"
)

EXPECTED_MODEL_SHA = (
    "605c2248932857ad56f2d0cc7e6c6661"
    "b332622b74c5ef78be087ea3383dfa0b"
)

EXPECTED_HISTORICAL_SHA = (
    "a95bef3b5b8fa62958a5b00fa8069df96"
    "ec2cd2073e73734fe369b4634425121"
)


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def load_draft(condition, protocol):

    if condition == "A":

        draft = load_model(
            role="draft",
            device=protocol.device,
            attn_implementation=(
                protocol.attention_implementation
            ),
            dtype_override=protocol.dtype_for("draft"),
        )

    elif condition == "B":

        draft = AutoModelForCausalLM.from_pretrained(
            str(MERGED_MODEL),

            torch_dtype=torch.float16,

            device_map={
                "": protocol.device
            },

            attn_implementation=(
                protocol.attention_implementation
            ),

            local_files_only=True,

            trust_remote_code=False,

            use_safetensors=True,

            low_cpu_mem_usage=True,
        )

    else:

        raise ValueError(condition)

    draft.eval()

    validate_loaded_model(
        draft,
        "draft",
        protocol,
    )

    assert draft.config.vocab_size == 128256

    assert sum(
        p.numel()
        for p in draft.parameters()
    ) == 1235814400

    return draft


def collect_trial(
    sd,
    item,
    reference,
    protocol,
    condition,
    repetition,
    signature_hash,
    execution,
):

    identity = item["identity"]

    source = item["record"]

    prompt_id = identity["prompt_id"]

    verify_reference_inputs(
        sd,
        item,
        protocol,
    )

    def run_clean():

        return sd.generate(
            prompt=source.prompt,
            prompt_id=prompt_id,
            config=protocol.generation,
        )

    def run_profile():

        with profile_components(
            target_model=sd.model,
            draft_model=sd.draft_model,
            gamma=GAMMA,
            do_sample=False,
            profile_attention=False,
        ) as recorder:

            result = sd.generate(
                prompt=source.prompt,
                prompt_id=prompt_id,
                config=protocol.generation,
            )

        return result, recorder.summarize(result)

    # Match the Phase 3 clean/profile ordering.

    if (GAMMA + repetition) % 2 == 0:

        order = ["clean", "profile"]

        clean = run_clean()

        profiled, profile = run_profile()

    else:

        order = ["profile", "clean"]

        profiled, profile = run_profile()

        clean = run_clean()

    for result in (clean, profiled):

        validate_generation(
            result,
            source,
            sd.tokenizer.eos_token_id,
        )

    return seal_record({
        "experiment_signature_sha256":
            signature_hash,

        "condition": condition,

        "identity": identity,

        "gamma": GAMMA,

        "repetition": repetition,

        "execution_order": order,

        "execution": {
            **execution,

            "timestamp_utc":
                datetime.now(timezone.utc).isoformat(),
        },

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
    })


def summarize_condition(rows):

    summary = summarize(rows)

    for entry in summary:

        dataset = entry["dataset"]

        group = [
            row for row in rows

            if dataset == "overall"

            or row["identity"]["dataset"] == dataset
        ]

        total_tokens = sum(
            row["clean"]["generated_tokens"]
            for row in group
        )

        total_seconds = sum(
            row["clean"]["wall_time_seconds"]
            for row in group
        )

        entry["pooled_clean_wall_ms_per_token"] = (
            1000 * total_seconds / total_tokens
        )

        entry["pooled_clean_tokens_per_second"] = (
            total_tokens / total_seconds
        )

        entry["clean_total_emitted_tokens"] = (
            total_tokens
        )

        entry["maximum_peak_allocated_gib"] = max(
            row["clean"]["peak_allocated_gib"]
            for row in group
        )

        entry["maximum_peak_reserved_gib"] = max(
            row["clean"]["peak_reserved_gib"]
            for row in group
        )

    return summary


def compare_conditions(rows_a, rows_b):

    def key(row):

        return (
            row["identity"]["prompt_id"],
            row["repetition"],
        )

    a = {
        key(row): row
        for row in rows_a
    }

    b = {
        key(row): row
        for row in rows_b
    }

    assert set(a) == set(b)

    comparisons = []

    for trial_key in sorted(a):

        original = a[trial_key]

        distilled = b[trial_key]

        same_output = (
            original["clean"]["generated_token_ids"]
            == distilled["clean"]["generated_token_ids"]
        )

        latency_a = original["clean"][
            "latency_ms_per_token"
        ]

        latency_b = distilled["clean"][
            "latency_ms_per_token"
        ]

        comparisons.append({
            "prompt_id": trial_key[0],

            "repetition": trial_key[1],

            "dataset": original["identity"]["dataset"],

            "original_ms_per_token": latency_a,

            "distilled_ms_per_token": latency_b,

            "latency_speedup": latency_a / latency_b,

            "same_output_between_drafts": same_output,

            "both_match_target_reference": (
                original["clean_reference_match"]
                and distilled["clean_reference_match"]
            ),
        })

    return comparisons


def main():

    assert not git_output(
        "status",
        "--porcelain",
    ), "Git working tree must be clean."

    assert file_sha256(
        MERGE_SUMMARY
    ) == EXPECTED_MERGE_SHA

    assert file_sha256(
        MERGED_MODEL / "model.safetensors"
    ) == EXPECTED_MODEL_SHA

    assert file_sha256(
        HISTORICAL_PROFILE
    ) == EXPECTED_HISTORICAL_SHA

    protocol = load_inference_protocol()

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

    historical = json.loads(
        HISTORICAL_PROFILE.read_text()
    )

    historical_ids = {
        row["identity"]["prompt_id"]

        for row in historical["trials"]

        if row["gamma"] == GAMMA
    }

    selected_ids = {
        item["identity"]["prompt_id"]
        for item in selected
    }

    assert selected_ids == historical_ids

    assert len(selected) == 30

    # Alternate model order by repetition.
    # Only one draft is resident at a time.

    condition_orders = [
        ["A", "B"],
        ["B", "A"],
        ["A", "B"],
    ]

    source_files = set(
        historical["signature"]["source_sha256"]
    )

    source_files.add(
        "experiments/distillation/evaluate_distillation.py"
    )

    signature = {
        "experiment_id": "E15",

        "protocol": protocol.to_dict(),

        "gamma": GAMMA,

        "repetitions": REPETITIONS,

        "conditions": {
            "A": "original_draft",

            "B": "distilled_merged_fp16",
        },

        "condition_orders": condition_orders,

        "workload": [
            item["identity"]
            for item in selected
        ],

        "historical_profile_sha256":
            EXPECTED_HISTORICAL_SHA,

        "merge_summary_sha256":
            EXPECTED_MERGE_SHA,

        "distilled_weights_sha256":
            EXPECTED_MODEL_SHA,

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in sorted(source_files)
        },

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                __import__("transformers").__version__,

            "cuda_runtime": torch.version.cuda,
        },
    }

    signature_hash = json_sha256(signature)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    progress = OUTPUT / "progress"

    progress.mkdir(exist_ok=True)

    signature_path = OUTPUT / "signature.json"

    if signature_path.exists():

        assert json.loads(
            signature_path.read_text()
        ) == signature

    else:

        atomic_write_json(
            signature_path,
            signature,
        )

    print("===== E15 DISTILLATION EVALUATION =====")

    print("Signature:", signature_hash)

    print("Prompts:", len(selected))

    print("Gamma:", GAMMA)

    print("Repetitions:", REPETITIONS)

    print("Condition orders:", condition_orders)

    print("Expected trial pairs:", 180)

    print("Expected generation runs:", 360)

    ar, loaded_protocol = (
        load_primary_ar_generator()
    )

    assert loaded_protocol == protocol

    execution = {
        "git_commit": git_output("rev-parse", "HEAD"),

        "hostname": socket.gethostname(),

        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),

        "gpu": torch.cuda.get_device_name(0),

        "target_dtype": str(
            next(ar.model.parameters()).dtype
        ),
    }

    current_condition = None

    sd = None

    completed = []

    for repetition, order in enumerate(
        condition_orders,
        start=1,
    ):

        for condition in order:

            if current_condition != condition:

                if sd is not None:

                    del sd

                    gc.collect()

                    torch.cuda.empty_cache()

                print(
                    "\n===== LOAD CONDITION",
                    condition,
                    "=====",
                )

                draft = load_draft(
                    condition,
                    protocol,
                )

                sd = SpeculativeGenerator(
                    target_model=ar.model,

                    draft_model=draft,

                    tokenizer=ar.tokenizer,

                    device=protocol.device,

                    gamma=GAMMA,
                )

                # The generator owns the draft reference.
                del draft

                current_condition = condition

            sd.set_gamma(GAMMA)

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

                record_key = json_sha256([
                    condition,
                    prompt_id,
                    GAMMA,
                    repetition,
                ])

                path = progress / f"{record_key}.json"

                if path.exists():

                    row = json.loads(
                        path.read_text()
                    )

                    verify_record_checksum(row)

                    assert row[
                        "experiment_signature_sha256"
                    ] == signature_hash

                    assert row["condition"] == condition

                    assert row["identity"] == item["identity"]

                    assert row["gamma"] == GAMMA

                    assert row["repetition"] == repetition

                else:

                    row = collect_trial(
                        sd=sd,

                        item=item,

                        reference=references[prompt_id],

                        protocol=protocol,

                        condition=condition,

                        repetition=repetition,

                        signature_hash=signature_hash,

                        execution={
                            **execution,

                            "draft_dtype": str(
                                next(
                                    sd.draft_model.parameters()
                                ).dtype
                            ),
                        },
                    )

                    atomic_write_json(path, row)

                if not row["profile_clean_match"]:

                    raise RuntimeError(
                        "Clean and profiled output sequences differ"
                    )

                completed.append(row)

                acceptance = row["profile"][
                    "acceptance"
                ]["summary"]

                latency = row["clean"][
                    "latency_ms_per_token"
                ]

                print(
                    f"[{len(completed)}/180] "
                    f"condition={condition} "
                    f"{prompt_id} "
                    f"rep={repetition} | "
                    f"latency={latency:.3f} | "
                    f"accept={acceptance['acceptance_rate']} | "
                    f"reference_match="
                    f"{row['clean_reference_match']}",
                    flush=True,
                )

    rows_a = [
        row for row in completed
        if row["condition"] == "A"
    ]

    rows_b = [
        row for row in completed
        if row["condition"] == "B"
    ]

    assert len(rows_a) == len(rows_b) == 90

    summary_a = summarize_condition(rows_a)

    summary_b = summarize_condition(rows_b)

    comparisons = compare_conditions(
        rows_a,
        rows_b,
    )

    overall_a = next(
        row for row in summary_a
        if row["dataset"] == "overall"
    )

    overall_b = next(
        row for row in summary_b
        if row["dataset"] == "overall"
    )

    latency_a = overall_a[
        "pooled_clean_wall_ms_per_token"
    ]

    latency_b = overall_b[
        "pooled_clean_wall_ms_per_token"
    ]

    matched_pairs = [
        row for row in comparisons
        if row["both_match_target_reference"]
    ]

    matched_speedup = None

    if matched_pairs:

        matched_speedup = (
            sum(
                row["original_ms_per_token"]
                for row in matched_pairs
            )
            /
            sum(
                row["distilled_ms_per_token"]
                for row in matched_pairs
            )
        )

    effects = {
        "acceptance_change_percentage_points": (
            100 * (
                overall_b["acceptance_rate"]
                - overall_a["acceptance_rate"]
            )
        ),

        "effective_tokens_per_iteration_change": (
            overall_b["effective_tokens_per_iteration"]
            - overall_a["effective_tokens_per_iteration"]
        ),

        "verification_iteration_change": (
            overall_b["total_iterations"]
            - overall_a["total_iterations"]
        ),

        "pooled_latency_speedup_all_trials": (
            latency_a / latency_b
        ),

        "pooled_latency_reduction_percent": (
            100 * (1 - latency_b / latency_a)
        ),

        "same_output_between_drafts": sum(
            row["same_output_between_drafts"]
            for row in comparisons
        ),

        "both_match_target_reference": len(
            matched_pairs
        ),

        "matched_reference_ratio_of_mean_latencies":
            matched_speedup,

        "total_paired_trials": len(comparisons),
    }

    artifact = {
        "experiment_id": "E15",

        "status": "completed",

        "signature": signature,

        "signature_sha256": signature_hash,

        "completed_trials": len(completed),

        "completed_generations": 2 * len(completed),

        "summary": {
            "A": summary_a,
            "B": summary_b,
        },

        "effects": effects,

        "paired_comparisons": comparisons,

        "trials": completed,
    }

    path = OUTPUT / "distillation_evaluation.json"

    if path.exists():

        assert json.loads(
            path.read_text()
        ) == artifact

    else:

        atomic_write_json(
            path,
            artifact,
        )

    print("\n===== ORIGINAL DRAFT: A =====")

    print(json.dumps(overall_a, indent=2))

    print("\n===== DISTILLED DRAFT: B =====")

    print(json.dumps(overall_b, indent=2))

    print("\n===== DISTILLATION EFFECTS =====")

    print(json.dumps(effects, indent=2))

    print("Artifact:", path.relative_to(ROOT))

    print("Artifact SHA256:", file_sha256(path))

    print("E15 distillation evaluation: COMPLETE")


if __name__ == "__main__":
    main()
