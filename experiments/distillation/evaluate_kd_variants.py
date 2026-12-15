"""E15b: Matched comparison of original, hard KD and hybrid KD drafts."""

import gc
import json
import os
import socket

from dataclasses import replace

import torch

from transformers import AutoModelForCausalLM

from src.config import PROJECT_ROOT

from src.primary_inference import (
    load_primary_ar_generator,
    validate_loaded_model,
)

from src.inference_protocol import load_inference_protocol

from src.speculative import SpeculativeGenerator

from src.reference_workload import load_reference_workload

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    verify_record_checksum,
)

from experiments.baseline.benchmark_primary import (
    load_references,
)

from experiments.profiling.profile_components import (
    select_workload,
)

from experiments.distillation.evaluate_distillation import (
    git_output,
    load_draft,
    collect_trial,
    summarize_condition,
    compare_conditions,
    HISTORICAL_PROFILE,
    EXPECTED_HISTORICAL_SHA,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/distillation/e15b"

GAMMA = 4
REPETITIONS = 3

CONDITIONS = {
    "A": "original_draft",
    "B1": "hard_target_kd",
    "B2": "hybrid_ce_kl_kd",
}

ORDERS = [
    ["A", "B1", "B2"],
    ["B1", "B2", "A"],
    ["B2", "A", "B1"],
]

MODELS = {
    "B1": {
        "path":
            "checkpoints/distillation/student_merged_fp16",

        "merge_summary":
            "results/distillation/student_merge_summary.json",

        "merge_sha256":
            "ede55395131eaec736dafd6e972d16493253946ec12f0cc7b4b62ae371bdbf5c",

        "weights_sha256":
            "605c2248932857ad56f2d0cc7e6c6661b332622b74c5ef78be087ea3383dfa0b",
    },

    "B2": {
        "path":
            "checkpoints/distillation/student_hybrid_merged_fp16",

        "merge_summary":
            "results/distillation/hybrid/student_merge_summary.json",

        "merge_sha256":
            "a6c4dae2f32d07d2debcc1baa8fa376be42385f38af0dcf1aec905c3f4168b4d",

        "weights_sha256":
            "2cdbc82ba5ffebb754c45b93d61c140724d2d76e19ae9a2be782e9cdbe369cc1",
    },
}


def verify_models():

    for condition, entry in MODELS.items():

        assert file_sha256(
            ROOT / entry["merge_summary"]
        ) == entry["merge_sha256"]

        summary = json.loads(
            (ROOT / entry["merge_summary"]).read_text()
        )

        assert summary["status"] == "completed"

        assert summary["model_path"] == entry["path"]

        assert summary["inference_dtype"] == "float16"

        assert summary["merged_parameters"] == 1235814400

        assert not summary["runtime_lora_parameters"]

        assert file_sha256(
            ROOT / entry["path"] / "model.safetensors"
        ) == entry["weights_sha256"]

        print(condition, "model identity: PASS")


def load_variant(condition, protocol):

    if condition == "A":

        return load_draft("A", protocol)

    model_path = ROOT / MODELS[condition]["path"]

    draft = AutoModelForCausalLM.from_pretrained(
        str(model_path),

        torch_dtype=torch.float16,

        device_map={"": protocol.device},

        attn_implementation=(
            protocol.attention_implementation
        ),

        local_files_only=True,

        trust_remote_code=False,

        use_safetensors=True,

        low_cpu_mem_usage=True,
    )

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


def compute_effects(
    baseline,
    treatment,
    rows_baseline,
    rows_treatment,
):

    pairs = compare_conditions(
        rows_baseline,
        rows_treatment,
    )

    matched = [
        row for row in pairs
        if row["both_match_target_reference"]
    ]

    latency_a = baseline[
        "pooled_clean_wall_ms_per_token"
    ]

    latency_b = treatment[
        "pooled_clean_wall_ms_per_token"
    ]

    matched_speedup = None

    if matched:

        matched_speedup = (
            sum(
                row["original_ms_per_token"]
                for row in matched
            )
            /
            sum(
                row["distilled_ms_per_token"]
                for row in matched
            )
        )

    return {
        "acceptance_change_percentage_points":
            100 * (
                treatment["acceptance_rate"]
                - baseline["acceptance_rate"]
            ),

        "effective_tokens_per_iteration_change":
            treatment["effective_tokens_per_iteration"]
            - baseline["effective_tokens_per_iteration"],

        "verification_iteration_change":
            treatment["total_iterations"]
            - baseline["total_iterations"],

        "pooled_latency_speedup":
            latency_a / latency_b,

        "pooled_latency_reduction_percent":
            100 * (1 - latency_b / latency_a),

        "same_output_between_drafts":
            sum(
                row["same_output_between_drafts"]
                for row in pairs
            ),

        "both_match_target_reference":
            len(matched),

        "matched_reference_ratio_of_mean_latencies":
            matched_speedup,

        "total_paired_trials":
            len(pairs),

        "paired_comparisons":
            pairs,
    }


def main():

    assert not git_output(
        "status",
        "--porcelain",
    ), "Git working tree must be clean."

    print("===== E15b KD VARIANT EVALUATION =====")

    verify_models()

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

    assert historical_ids == {
        item["identity"]["prompt_id"]
        for item in selected
    }

    assert len(selected) == 30

    source_files = set(
        historical["signature"]["source_sha256"]
    )

    source_files.update([
        "experiments/distillation/evaluate_distillation.py",
        "experiments/distillation/evaluate_kd_variants.py",
    ])

    signature = {
        "experiment_id": "E15b",

        "protocol": protocol.to_dict(),

        "gamma": GAMMA,

        "repetitions": REPETITIONS,

        "conditions": CONDITIONS,

        "condition_orders": ORDERS,

        "merged_models": MODELS,

        "workload": [
            item["identity"]
            for item in selected
        ],

        "historical_profile_sha256":
            EXPECTED_HISTORICAL_SHA,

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

    print("Signature:", signature_hash)

    print("Prompts:", len(selected))

    print("Gamma:", GAMMA)

    print("Repetitions:", REPETITIONS)

    print("Condition orders:", ORDERS)

    print("Expected trials: 270")

    print("Expected generations: 540")

    ar, loaded_protocol = (
        load_primary_ar_generator()
    )

    assert loaded_protocol == protocol

    execution = {
        "git_commit":
            git_output("rev-parse", "HEAD"),

        "hostname":
            socket.gethostname(),

        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),

        "gpu":
            torch.cuda.get_device_name(0),

        "target_dtype": str(
            next(ar.model.parameters()).dtype
        ),
    }

    current_condition = None

    sd = None

    completed = []

    for repetition, order in enumerate(
        ORDERS,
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
                    flush=True,
                )

                draft = load_variant(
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

                    atomic_write_json(
                        path,
                        row,
                    )

                if not row["profile_clean_match"]:

                    raise RuntimeError(
                        "Clean and profiled outputs differ"
                    )

                completed.append(row)

                acceptance = row["profile"][
                    "acceptance"
                ]["summary"]

                latency = row["clean"][
                    "latency_ms_per_token"
                ]

                print(
                    f"[{len(completed)}/270] "
                    f"condition={condition} "
                    f"{prompt_id} "
                    f"rep={repetition} | "
                    f"latency={latency:.3f} | "
                    f"accept={acceptance['acceptance_rate']} | "
                    f"reference_match="
                    f"{row['clean_reference_match']}",
                    flush=True,
                )

    groups = {
        condition: [
            row for row in completed
            if row["condition"] == condition
        ]

        for condition in CONDITIONS
    }

    assert all(
        len(rows) == 90
        for rows in groups.values()
    )

    summaries = {
        condition:
            summarize_condition(rows)

        for condition, rows in groups.items()
    }

    overall = {
        condition: next(
            entry for entry in summary
            if entry["dataset"] == "overall"
        )

        for condition, summary in summaries.items()
    }

    effects = {}

    for a, b in [
        ("A", "B1"),
        ("A", "B2"),
        ("B1", "B2"),
    ]:

        effects[f"{a}_vs_{b}"] = compute_effects(
            overall[a],
            overall[b],
            groups[a],
            groups[b],
        )

    artifact = {
        "experiment_id": "E15b",

        "status": "completed",

        "signature": signature,

        "signature_sha256": signature_hash,

        "completed_trials": len(completed),

        "completed_generations":
            2 * len(completed),

        "summary": summaries,

        "effects": effects,

        "trials": completed,
    }

    output_path = (
        OUTPUT / "kd_variant_evaluation.json"
    )

    if output_path.exists():

        assert json.loads(
            output_path.read_text()
        ) == artifact

    else:

        atomic_write_json(
            output_path,
            artifact,
        )

    for condition, summary in overall.items():

        print(f"\n===== CONDITION {condition} =====")

        print(json.dumps(
            summary,
            indent=2,
        ))

    print("\n===== KD VARIANT EFFECTS =====")

    for name, effect in effects.items():

        print(name)

        print(json.dumps(
            {
                key: value
                for key, value in effect.items()
                if key != "paired_comparisons"
            },
            indent=2,
        ))

    print(
        "Artifact:",
        output_path.relative_to(ROOT),
    )

    print(
        "Artifact SHA256:",
        file_sha256(output_path),
    )

    print("E15b KD variant evaluation: COMPLETE")


if __name__ == "__main__":
    main()
