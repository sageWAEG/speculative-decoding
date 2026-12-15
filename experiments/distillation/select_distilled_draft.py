"""E15c: Development-based selection of the final distilled draft."""

import gc
import json
import os
import socket
import subprocess

from dataclasses import replace

import torch

from src.config import PROJECT_ROOT

from src.primary_inference import load_primary_ar_generator

from src.speculative import SpeculativeGenerator

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    seal_record,
    verify_record_checksum,
)

from experiments.distillation.evaluate_kd_variants import (
    load_variant,
    verify_models,
    MODELS,
)


ROOT = PROJECT_ROOT

OUTPUT = (
    ROOT / "results/distillation/development_selection"
)

VALIDATION = (
    ROOT
    / "data/train/teacher/reduced_5250"
    / "validation_responses.jsonl"
)

EXPECTED_VALIDATION_SHA = (
    "60718513636643b65d2236446da6d93ca"
    "60d57777ed5dc9d8534318597928ee7"
)

GAMMA = 4

CONDITIONS = ["B1", "B2"]


def load_prompts():

    assert (
        file_sha256(VALIDATION)
        == EXPECTED_VALIDATION_SHA
    )

    records = []

    with VALIDATION.open() as file:

        for line in file:

            row = json.loads(line)

            verify_record_checksum(row)

            records.append(row)

    assert len(records) == 250

    assert len({
        row["prompt_id"]
        for row in records
    }) == 250

    return records


def summarize(rows):

    total_tokens = sum(
        row["generation"]["generated_tokens"]
        for row in rows
    )

    total_seconds = sum(
        row["generation"]["wall_time_seconds"]
        for row in rows
    )

    mean_latency = sum(
        row["generation"]["latency_ms_per_token"]
        for row in rows
    ) / len(rows)

    return {
        "prompts": len(rows),

        "reference_matches": sum(
            row["reference_match"]
            for row in rows
        ),

        "total_emitted_tokens": total_tokens,

        "total_generation_seconds": total_seconds,

        "pooled_latency_ms_per_token":
            1000 * total_seconds / total_tokens,

        "mean_latency_ms_per_token":
            mean_latency,

        "pooled_tokens_per_second":
            total_tokens / total_seconds,

        "maximum_peak_allocated_gib": max(
            row["generation"]["peak_allocated_gib"]
            for row in rows
        ),
    }


def main():

    assert not subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        text=True,
    ).strip()

    verify_models()

    prompts = load_prompts()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    progress = OUTPUT / "progress"

    progress.mkdir(exist_ok=True)

    ar, protocol = load_primary_ar_generator()

    assert protocol.generation.max_new_tokens == 64

    assert not protocol.generation.do_sample

    signature = {
        "experiment_id": "E15c",

        "protocol": protocol.to_dict(),

        "validation_sha256":
            EXPECTED_VALIDATION_SHA,

        "models": MODELS,

        "gamma": GAMMA,

        "prompts": len(prompts),

        "repetitions": 1,

        "condition_orders": [
            ["B1", "B2"],
            ["B2", "B1"],
        ],

        "selection_rule": (
            "Require all 250 reference matches; "
            "then minimize pooled latency."
        ),

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in [
                "experiments/distillation/select_distilled_draft.py",
                "experiments/distillation/evaluate_kd_variants.py",
                "experiments/distillation/evaluate_distillation.py",
                "src/model_loader.py",
                "src/primary_inference.py",
                "src/speculative.py",
                "src/autoregressive.py",
                "src/generation.py",
                "src/inference_protocol.py",
                "src/metrics.py",
            ]
        },

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                __import__("transformers").__version__,

            "cuda_runtime": torch.version.cuda,
        },
    }

    signature_hash = json_sha256(signature)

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

    execution = {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),

        "hostname": socket.gethostname(),

        "slurm_job_id":
            os.environ.get("SLURM_JOB_ID"),

        "gpu": torch.cuda.get_device_name(0),
    }

    print("===== E15c DEVELOPMENT SELECTION =====")

    print("Signature:", signature_hash)

    print("Prompts:", len(prompts))

    print("Expected generations: 750")

    def generate_record(
        generator,
        prompt,
        condition,
        reference=None,
    ):

        prompt_id = prompt["prompt_id"]

        key = json_sha256([
            condition,
            prompt_id,
        ])

        path = progress / f"{key}.json"

        if path.exists():

            row = json.loads(path.read_text())

            verify_record_checksum(row)

            assert (
                row["signature_sha256"]
                == signature_hash
            )

            assert row["condition"] == condition

            assert row["prompt_id"] == prompt_id

            if reference is not None:

                assert (
                    row["reference_match"]
                    == (
                        row["generation"]["generated_token_ids"]
                        == reference["generation"]["generated_token_ids"]
                    )
                )

            return row

        inputs = generator.prepare_inputs(
            prompt["prompt"]
        )

        assert (
            inputs["input_ids"][0].tolist()
            == prompt["input_token_ids"]
        )

        del inputs

        result = generator.generate(
            prompt=prompt["prompt"],
            prompt_id=prompt_id,
            config=protocol.generation,
        ).to_dict()

        reference_match = (
            True
            if reference is None
            else (
                result["generated_token_ids"]
                == reference["generation"]["generated_token_ids"]
            )
        )

        row = seal_record({
            "signature_sha256": signature_hash,

            "condition": condition,

            "prompt_id": prompt_id,

            "execution": execution,

            "generation": result,

            "reference_match": reference_match,
        })

        atomic_write_json(path, row)

        return row

    print("\n===== GENERATE TARGET REFERENCES =====")

    ar.warmup(
        "The future of artificial intelligence is",
        config=replace(
            protocol.generation,
            max_new_tokens=8,
        ),
        iterations=2,
    )

    references = {}

    completed = 0

    for prompt in prompts:

        row = generate_record(
            ar,
            prompt,
            "AR",
        )

        references[prompt["prompt_id"]] = row

        completed += 1

        print(
            f"[{completed}/750] "
            f"AR {prompt['prompt_id']}",
            flush=True,
        )

    # Counterbalance draft order across two blocks.
    # Alternate prompt indices to construct the blocks.

    blocks = [
        prompts[::2],
        prompts[1::2],
    ]

    orders = [
        ["B1", "B2"],
        ["B2", "B1"],
    ]

    groups = {
        "B1": [],
        "B2": [],
    }

    sd = None

    resident = None

    for block, order in zip(blocks, orders):

        for condition in order:

            if resident != condition:

                if sd is not None:

                    del sd

                    gc.collect()

                    torch.cuda.empty_cache()

                print(
                    "\n===== LOAD",
                    condition,
                    "=====",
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

                resident = condition

            sd.set_gamma(GAMMA)

            sd.warmup(
                "The future of artificial intelligence is",
                config=replace(
                    protocol.generation,
                    max_new_tokens=8,
                ),
                iterations=2,
            )

            for prompt in block:

                row = generate_record(
                    sd,

                    prompt,

                    condition,

                    references[prompt["prompt_id"]],
                )

                groups[condition].append(row)

                completed += 1

                print(
                    f"[{completed}/750] "
                    f"{condition} "
                    f"{prompt['prompt_id']} | "
                    f"latency="
                    f"{row['generation']['latency_ms_per_token']:.3f} | "
                    f"match={row['reference_match']}",
                    flush=True,
                )

    assert completed == 750

    assert all(
        len(rows) == 250
        for rows in groups.values()
    )

    summaries = {
        condition: summarize(rows)

        for condition, rows in groups.items()
    }

    eligible = [
        condition

        for condition in CONDITIONS

        if summaries[condition]["reference_matches"]
        == len(prompts)
    ]

    selected = None

    if eligible:

        selected = min(
            eligible,

            key=lambda condition:
                summaries[condition][
                    "pooled_latency_ms_per_token"
                ],
        )

    artifact = {
        "experiment_id": "E15c",

        "status": "completed",

        "signature": signature,

        "signature_sha256": signature_hash,

        "completed_generations": completed,

        "summary": summaries,

        "eligible_models": eligible,

        "selected_model": selected,

        "selected_model_path": (
            MODELS[selected]["path"]
            if selected else None
        ),

        "selected_model_sha256": (
            MODELS[selected]["weights_sha256"]
            if selected else None
        ),

        "references": list(references.values()),

        "trials": groups,

        "frozen_evaluation_benchmark_used": False,
    }

    path = OUTPUT / "development_selection.json"

    if path.exists():

        assert json.loads(
            path.read_text()
        ) == artifact

    else:

        atomic_write_json(path, artifact)

    print("\n===== DEVELOPMENT RESULTS =====")

    print(json.dumps(
        summaries,
        indent=2,
    ))

    print("Eligible models:", eligible)

    print("Selected model:", selected)

    print(
        "Selected model path:",
        artifact["selected_model_path"],
    )

    print(
        "Selected weights SHA256:",
        artifact["selected_model_sha256"],
    )

    print("Artifact SHA256:", file_sha256(path))

    print("E15c development evaluation: COMPLETE")


if __name__ == "__main__":
    main()
