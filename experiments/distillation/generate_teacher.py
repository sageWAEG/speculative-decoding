"""E13: Resumable teacher response generation for draft distillation."""

import argparse
import fcntl
import json
import os
import socket
import statistics
import subprocess
import time

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from src.config import (
    PROJECT_ROOT,
    load_model_config,
)

from src.inference_protocol import load_inference_protocol

from src.primary_inference import load_primary_ar_generator

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    seal_record,
    verify_record_checksum,
)


ROOT = PROJECT_ROOT

DATA = ROOT / "data/train"

OUTPUT = DATA / "teacher"

PROGRESS = OUTPUT / "progress"

MANIFEST = DATA / "distillation_prompt_manifest.json"

RUNNER = "experiments/distillation/generate_teacher.py"

EXPECTED_MANIFEST_SHA = (
    "fdeb269442dcaa1adae4ce09bc58aea1377"
    "dbea36169931fff9a1970332a9036"
)

MAX_NEW_TOKENS = 128


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def load_prompts():

    assert file_sha256(MANIFEST) == EXPECTED_MANIFEST_SHA

    manifest = json.loads(MANIFEST.read_text())

    subsets = {}

    for name in ["pilot", "train", "validation"]:

        entry = manifest["files"][name]

        path = ROOT / entry["path"]

        assert file_sha256(path) == entry["sha256"]

        with path.open(encoding="utf-8") as file:

            rows = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        assert len(rows) == entry["records"]

        assert len({
            row["prompt_id"]
            for row in rows
        }) == len(rows)

        for row in rows:

            ids = row["input_token_ids"]

            assert len(ids) == row["input_tokens"]

            assert json_sha256(ids) == (
                row["input_token_ids_sha256"]
            )

            assert 8 <= len(ids) <= 512

        subsets[name] = rows

    assert subsets["pilot"] == subsets["train"][:100]

    train_ids = {
        row["prompt_id"]
        for row in subsets["train"]
    }

    validation_ids = {
        row["prompt_id"]
        for row in subsets["validation"]
    }

    assert not train_ids & validation_ids

    return subsets


def checkpoint_path(prompt_id):

    return PROGRESS / (
        json_sha256(prompt_id) + ".json"
    )


def load_checkpoint(prompt, signature_hash):

    path = checkpoint_path(
        prompt["prompt_id"]
    )

    if not path.exists():

        return None

    row = json.loads(path.read_text())

    verify_record_checksum(row)

    assert row["experiment_signature_sha256"] == (
        signature_hash
    )

    for field in [
        "prompt_id",
        "prompt_sha256",
        "input_tokens",
        "input_token_ids",
        "input_token_ids_sha256",
    ]:

        assert row[field] == prompt[field]

    assert len(row["teacher_token_ids"]) == (
        row["teacher_output_tokens"]
    )

    assert 1 <= row["teacher_output_tokens"] <= 128

    assert json_sha256(
        row["teacher_token_ids"]
    ) == row["teacher_token_ids_sha256"]

    return row


def generate_record(
    generator,
    prompt,
    config,
    signature_hash,
    execution,
):

    encoded = generator.prepare_inputs(
        prompt["prompt"]
    )

    ids = (
        encoded["input_ids"][0]
        .detach()
        .cpu()
        .tolist()
    )

    assert ids == prompt["input_token_ids"]

    result = generator.generate(
        prompt=prompt["prompt"],
        prompt_id=prompt["prompt_id"],
        config=config,
    )

    output_ids = result.generated_token_ids

    assert result.input_tokens == prompt["input_tokens"]

    assert result.generated_tokens == len(output_ids)

    assert 1 <= len(output_ids) <= MAX_NEW_TOKENS

    assert all(
        0 <= token < len(generator.tokenizer)
        for token in output_ids
    )

    eos = generator.tokenizer.eos_token_id

    ended_with_eos = output_ids[-1] == eos

    reached_token_cap = (
        len(output_ids) == MAX_NEW_TOKENS
    )

    assert ended_with_eos or reached_token_cap

    return seal_record({
        "experiment_signature_sha256":
            signature_hash,

        "prompt_id": prompt["prompt_id"],

        "source_index": prompt["source_index"],

        "dataset_revision":
            prompt["dataset_revision"],

        "prompt": prompt["prompt"],

        "prompt_sha256":
            prompt["prompt_sha256"],

        "input_tokens":
            prompt["input_tokens"],

        "input_token_ids":
            prompt["input_token_ids"],

        "input_token_ids_sha256":
            prompt["input_token_ids_sha256"],

        "teacher_token_ids": output_ids,

        "teacher_token_ids_sha256":
            json_sha256(output_ids),

        "teacher_output_tokens":
            len(output_ids),

        "teacher_text":
            result.generated_text,

        "ended_with_eos":
            ended_with_eos,

        "reached_token_cap":
            reached_token_cap,

        "empty_decoded_text":
            not result.generated_text.strip(),

        "wall_time_seconds":
            result.wall_time_seconds,

        "cuda_event_seconds":
            result.cuda_event_seconds,

        "latency_ms_per_token":
            result.latency_ms_per_token,

        "peak_allocated_gib":
            result.peak_allocated_gib,

        "peak_reserved_gib":
            result.peak_reserved_gib,

        "execution": execution,
    })


def summarize(rows):

    output_tokens = sum(
        row["teacher_output_tokens"]
        for row in rows
    )

    input_tokens = sum(
        row["input_tokens"]
        for row in rows
    )

    seconds = sum(
        row["wall_time_seconds"]
        for row in rows
    )

    lengths = [
        row["teacher_output_tokens"]
        for row in rows
    ]

    return {
        "prompts": len(rows),

        "total_input_tokens": input_tokens,

        "total_teacher_output_tokens":
            output_tokens,

        "total_training_sequence_tokens":
            input_tokens + output_tokens,

        "minimum_output_tokens": min(lengths),

        "maximum_output_tokens": max(lengths),

        "mean_output_tokens":
            statistics.mean(lengths),

        "median_output_tokens":
            statistics.median(lengths),

        "ended_with_eos": sum(
            row["ended_with_eos"]
            for row in rows
        ),

        "reached_token_cap": sum(
            row["reached_token_cap"]
            for row in rows
        ),

        "empty_decoded_responses": sum(
            row["empty_decoded_text"]
            for row in rows
        ),

        "total_generation_wall_seconds":
            seconds,

        "pooled_output_tokens_per_second":
            output_tokens / seconds,

        "pooled_latency_ms_per_token":
            1000 * seconds / output_tokens,

        "mean_latency_ms_per_token":
            statistics.mean([
                row["latency_ms_per_token"]
                for row in rows
            ]),

        "maximum_peak_allocated_gib": max(
            row["peak_allocated_gib"]
            for row in rows
        ),

        "maximum_peak_reserved_gib": max(
            row["peak_reserved_gib"]
            for row in rows
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subset",
        choices=[
            "pilot",
            "train",
            "validation",
        ],
        default="pilot",
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    args = parser.parse_args()

    subsets = load_prompts()

    prompts = subsets[args.subset]

    protocol = load_inference_protocol()

    config = replace(
        protocol.generation,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    signature = {
        "experiment_id":
            "E13_teacher_response_generation",

        "prompt_manifest_sha256":
            EXPECTED_MANIFEST_SHA,

        "model_configuration":
            load_model_config(),

        "protocol_sha256":
            protocol.source_sha256,

        "generation_config":
            config.to_dict(),

        "target_dtype":
            "float16",

        "attention_implementation":
            "sdpa",

        "batch_size": 1,

        "draft_resident": False,

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                transformers.__version__,

            "cuda_runtime":
                torch.version.cuda,
        },

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in [
                RUNNER,
                "src/primary_inference.py",
                "src/model_loader.py",
                "src/autoregressive.py",
                "src/generation.py",
                "src/metrics.py",
                "src/inference_protocol.py",
                "src/reference_store.py",
            ]
        },
    }

    signature_hash = json_sha256(signature)

    print("Experiment signature:", signature_hash)

    print("Subset:", args.subset)

    print("Prompts:", len(prompts))

    print("Maximum response tokens:", MAX_NEW_TOKENS)

    if args.preflight_only:

        print("Teacher generation CPU preflight: PASS")

        return

    assert not git_output("status", "--porcelain")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    PROGRESS.mkdir(exist_ok=True)

    with (OUTPUT / ".writer.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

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

        completed = {}

        for prompt in prompts:

            row = load_checkpoint(
                prompt,
                signature_hash,
            )

            if row is not None:

                completed[prompt["prompt_id"]] = row

        print(
            "Existing responses:",
            len(completed),
        )

        start = time.perf_counter()

        if len(completed) < len(prompts):

            generator, loaded_protocol = (
                load_primary_ar_generator()
            )

            assert loaded_protocol == protocol

            generator.warmup(
                prompt="The future of artificial intelligence is",
                config=replace(
                    config,
                    max_new_tokens=8,
                ),
                iterations=2,
            )

            execution = {
                "git_commit":
                    git_output("rev-parse", "HEAD"),

                "hostname":
                    socket.gethostname(),

                "slurm_job_id":
                    os.environ.get("SLURM_JOB_ID"),

                "gpu":
                    torch.cuda.get_device_name(0),

                "target_dtype":
                    str(next(
                        generator.model.parameters()
                    ).dtype),
            }

            for prompt in prompts:

                prompt_id = prompt["prompt_id"]

                if prompt_id in completed:

                    continue

                row = generate_record(
                    generator,
                    prompt,
                    config,
                    signature_hash,
                    {
                        **execution,

                        "timestamp_utc":
                            datetime.now(
                                timezone.utc
                            ).isoformat(),
                    },
                )

                atomic_write_json(
                    checkpoint_path(prompt_id),
                    row,
                )

                completed[prompt_id] = row

                print(
                    f"[{len(completed)}/{len(prompts)}] "
                    f"{prompt_id} | "
                    f"input={row['input_tokens']} | "
                    f"output={row['teacher_output_tokens']} | "
                    f"latency={row['latency_ms_per_token']:.3f} | "
                    f"EOS={row['ended_with_eos']}",
                    flush=True,
                )

        rows = [
            completed[prompt["prompt_id"]]
            for prompt in prompts
        ]

        summary = summarize(rows)

        output_path = OUTPUT / (
            f"{args.subset}_responses.jsonl"
        )

        if not output_path.exists():

            temporary = output_path.with_suffix(
                ".jsonl.tmp"
            )

            with temporary.open(
                "w",
                encoding="utf-8",
            ) as file:

                for row in rows:

                    file.write(
                        json.dumps(
                            row,
                            ensure_ascii=False,
                            allow_nan=False,
                            sort_keys=True,
                        ) + "\n"
                    )

                file.flush()
                os.fsync(file.fileno())

            os.link(temporary, output_path)

            temporary.unlink()

        else:

            with output_path.open() as file:

                published = [
                    json.loads(line)
                    for line in file
                ]

            assert published == rows

        metadata = {
            "experiment_id": (
                "E13a"
                if args.subset == "pilot"
                else "E13b"
            ),

            "status": "completed",

            "subset": args.subset,

            "experiment_signature":
                signature,

            "experiment_signature_sha256":
                signature_hash,

            "summary": summary,

            "response_file": {
                "path": str(
                    output_path.relative_to(ROOT)
                ),

                "records": len(rows),

                "sha256": file_sha256(
                    output_path
                ),
            },

            "execution_git_commits": sorted({
                row["execution"]["git_commit"]
                for row in rows
            }),

            "primary_performance_measurement":
                False,
        }

        metadata_path = OUTPUT / (
            f"{args.subset}_metadata.json"
        )

        if metadata_path.exists():

            assert json.loads(
                metadata_path.read_text()
            ) == metadata

        else:

            atomic_write_json(
                metadata_path,
                metadata,
            )

        print("\n===== TEACHER GENERATION SUMMARY =====")

        print(json.dumps(summary, indent=2))

        if args.subset == "pilot":

            mean_tokens = (
                summary["mean_output_tokens"]
            )

            mean_seconds = (
                summary["total_generation_wall_seconds"]
                / len(rows)
            )

            remaining = (
                len(subsets["train"])
                + len(subsets["validation"])
                - len(rows)
            )

            print("\n===== MAIN GENERATION ESTIMATE =====")

            print(
                "Estimated total training and validation "
                "response tokens:",
                mean_tokens * 10500,
            )

            print(
                "Estimated remaining batch-1 "
                "generation-only GPU hours:",
                mean_seconds * remaining / 3600,
            )

        print(
            "Current invocation elapsed seconds:",
            time.perf_counter() - start,
        )

        print(
            "Metadata:",
            metadata_path.relative_to(ROOT),
        )

        print(
            "Metadata SHA256:",
            file_sha256(metadata_path),
        )

        print("Teacher response generation: COMPLETE")


if __name__ == "__main__":

    main()
