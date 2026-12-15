"""E05a: Generate and freeze target-only FP16 AR references."""

import argparse
import json
import os
import socket
import subprocess

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.config import PROJECT_ROOT
from src.inference_protocol import load_inference_protocol
from src.primary_inference import load_primary_ar_generator

from src.reference_store import (
    ReferenceStore,
    atomic_write_json,
    canonical_json,
    file_sha256,
)

from src.reference_workload import (
    load_reference_workload,
    load_e25_references,
    build_experiment_signature,
    verify_reference_inputs,
    create_reference_record,
    summarize_reference_progress,
)

ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/references"

RUNNER = (
    "experiments/baseline/generate_references.py"
)


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def publish_jsonl(path, records):

    content = "".join(
        canonical_json(record) + "\n"
        for record in records
    ).encode("utf-8")

    if path.exists():

        if path.read_bytes() != content:

            raise ValueError(
                f"Conflicting frozen output: {path}"
            )

        return

    temporary = path.with_suffix(".jsonl.tmp")

    try:

        with temporary.open("wb") as file:

            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        os.link(temporary, path)

    finally:

        temporary.unlink(missing_ok=True)


def check_diagnostic_matches(records):

    for record in records:

        comparison = record["historical_comparison"]

        if comparison["diagnostic_prompt"]:

            if not (
                comparison["exact_historical_token_match"]
                and comparison["exact_historical_text_match"]
            ):

                raise RuntimeError(
                    "Historical diagnostic mismatch: "
                    + record["prompt_id"]
                )


def finalize(store, identities):

    records = store.completed_records(identities)

    summary = summarize_reference_progress(records)

    print(json.dumps(summary, indent=2))

    if not summary["complete"]:

        raise RuntimeError(
            "Cannot freeze incomplete reference workload"
        )

    check_diagnostic_matches(records)

    assert summary["completed_diagnostic_prompts"] == 9

    assert summary["historical_token_matches"] == 9

    grouped = defaultdict(list)

    for record in records:

        grouped[record["dataset"]].append(record)

    files = {}

    for dataset, rows in grouped.items():

        assert len(rows) == 100

        path = OUTPUT / f"{dataset}_greedy.jsonl"

        publish_jsonl(path, rows)

        files[dataset] = {
            "path": str(path.relative_to(ROOT)),
            "records": len(rows),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }

    metadata = {
        "experiment_id": "E05a",

        "status": "completed",

        "experiment_signature":
            store.experiment_signature,

        "experiment_signature_sha256":
            store.signature_sha256,

        "summary": summary,

        "reference_files": files,

        "execution_git_commits": sorted({
            row["execution"]["git_commit"]
            for row in records
        }),

        "primary_performance_measurement": False,
    }

    path = OUTPUT / (
        "reference_generation_metadata.json"
    )

    if path.exists():

        assert json.loads(path.read_text()) == metadata

    else:

        atomic_write_json(path, metadata)

    print("\n===== E05a FINAL RESULT =====")

    print("Frozen references: 300/300")

    print("Historical diagnostic matches: 9/9")

    print("Dataset reference files: 3")

    print("Metadata:", path.relative_to(ROOT))

    print("Metadata SHA256:", file_sha256(path))

    print("E05a reference generation: PASS")


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument(
        "--preflight-only",
        action="store_true",
    )

    modes.add_argument(
        "--status-only",
        action="store_true",
    )

    modes.add_argument(
        "--finalize-only",
        action="store_true",
    )

    parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.max_prompts is not None:

        if args.max_prompts < 1:

            parser.error(
                "--max-prompts must be positive"
            )

    protocol = load_inference_protocol()

    workload = load_reference_workload(protocol)

    diagnostic = load_e25_references()

    identities = [
        item["identity"]
        for item in workload
    ]

    assert len(identities) == 300

    assert set(diagnostic) <= {
        row["prompt_id"]
        for row in identities
    }

    signature = build_experiment_signature(
        protocol,
        workload,
        additional_source_files=(RUNNER,),
    )

    store = ReferenceStore(
        OUTPUT,
        signature,
    )

    print(
        "Experiment signature:",
        store.signature_sha256,
        flush=True,
    )

    if args.preflight_only:

        print("Frozen workload: 300/300")

        print("Historical diagnostic references: 9/9")

        print("E05a preflight: PASS")

        return

    if args.status_only and not store.signature_path.exists():

        print("Completed references: 0/300")

        return

    if args.finalize_only and not store.signature_path.exists():

        raise RuntimeError(
            "Reference experiment has not been initialized"
        )

    if not args.status_only and git_output(
        "status", "--porcelain"
    ):

        raise RuntimeError(
            "Commit the reference implementation first"
        )

    with store.exclusive_writer():

        store.initialize()

        completed = store.completed_records(
            identities
        )

        summary = summarize_reference_progress(
            completed
        )

        print(
            json.dumps(summary, indent=2),
            flush=True,
        )

        if args.status_only:

            return

        check_diagnostic_matches(completed)

        if args.finalize_only or summary["complete"]:

            finalize(store, identities)

            return

        completed_ids = {
            record["prompt_id"]
            for record in completed
        }

        pending = [
            item for item in workload
            if item["identity"]["prompt_id"]
            not in completed_ids
        ]

        # Reproduce the nine known diagnostic prompts
        # first, then generate the remaining workload.
        pending.sort(
            key=lambda item: (
                item["identity"]["prompt_id"]
                not in diagnostic
            )
        )

        if args.max_prompts is not None:

            pending = pending[:args.max_prompts]

        print(
            f"Generating {len(pending)} missing references",
            flush=True,
        )

        ar, loaded_protocol = (
            load_primary_ar_generator()
        )

        assert loaded_protocol == protocol

        ar.warmup(
            "The future of artificial intelligence is",
            config=replace(
                protocol.generation,
                max_new_tokens=8,
            ),
            iterations=2,
        )

        execution = {
            "git_commit": git_output(
                "rev-parse", "HEAD"
            ),

            "hostname": socket.gethostname(),

            "slurm_job_id":
                os.environ.get("SLURM_JOB_ID"),

            "gpu": torch.cuda.get_device_name(0),

            "gpu_count": torch.cuda.device_count(),

            "actual_dtype": str(
                next(ar.model.parameters()).dtype
            ),

            "actual_attention":
                ar.model.config._attn_implementation,

            "draft_resident": False,
        }

        count = len(completed)

        for item in pending:

            identity = item["identity"]

            source = item["record"]

            verify_reference_inputs(
                ar,
                item,
                protocol,
            )

            result = ar.generate(
                prompt=source.prompt,
                prompt_id=source.prompt_id,
                config=protocol.generation,
            )

            record = create_reference_record(
                item=item,
                result=result,
                store=store,
                execution={
                    **execution,

                    "timestamp_utc": (
                        datetime.now(timezone.utc)
                        .isoformat()
                    ),
                },
                diagnostic_references=diagnostic,
            )

            store.save(record, identity)

            count += 1

            print(
                f"[{count}/300] "
                f"{source.prompt_id} | "
                f"output={result.generated_tokens} | "
                f"{result.latency_ms_per_token:.3f} ms/token",
                flush=True,
            )

            # Preserve a mismatch before stopping.
            check_diagnostic_matches([record])

        completed = store.completed_records(
            identities
        )

        if len(completed) == 300:

            finalize(store, identities)

        else:

            print(
                f"Saved references: {len(completed)}/300"
            )

            print(
                "Resume using the same command"
            )


if __name__ == "__main__":
    main()
