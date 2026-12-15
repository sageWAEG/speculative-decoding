"""E04c/E05b: Full-benchmark paired FP16 latency and correctness."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import socket
import statistics
import subprocess

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.config import PROJECT_ROOT
from src.inference_protocol import load_inference_protocol
from src.primary_inference import load_primary_paired_generators

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    seal_record,
    verify_record_checksum,
)

from src.reference_workload import (
    load_reference_workload,
    load_e25_references,
    build_experiment_signature,
    verify_reference_inputs,
)

from experiments.baseline.multidomain_pilot import (
    validate_generation,
)

ROOT = PROJECT_ROOT

REFERENCE_ROOT = ROOT / "results/references"

OUTPUT = ROOT / "results/baseline/primary_gamma4"

METADATA = (
    REFERENCE_ROOT
    / "reference_generation_metadata.json"
)

EXPECTED_REFERENCE_SHA256 = (
    "2d35616f34e037f700cd6b238dc0567a"
    "30202ddb3c2b91d8c75e222e91a48ec5"
)

RUNNER = "experiments/baseline/benchmark_primary.py"


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def load_references(workload, protocol):

    assert file_sha256(METADATA) == EXPECTED_REFERENCE_SHA256

    metadata = json.loads(METADATA.read_text())

    assert metadata["status"] == "completed"

    assert metadata["summary"]["completed_prompts"] == 300

    assert metadata["experiment_signature"][
        "protocol_sha256"
    ] == protocol.source_sha256

    references = {}

    identities = {
        item["identity"]["prompt_id"]: item["identity"]
        for item in workload
    }

    for dataset, entry in metadata["reference_files"].items():

        path = ROOT / entry["path"]

        assert file_sha256(path) == entry["sha256"]

        rows = [
            json.loads(line)
            for line in path.read_text().splitlines()
        ]

        assert len(rows) == entry["records"] == 100

        for row in rows:

            verify_record_checksum(row)

            prompt_id = row["prompt_id"]

            assert prompt_id not in references

            assert row["dataset"] == dataset

            assert row["experiment_signature_sha256"] == (
                metadata["experiment_signature_sha256"]
            )

            for field, value in identities[prompt_id].items():

                assert row[field] == value

            references[prompt_id] = row

    assert set(references) == set(identities)

    return references


def first_mismatch(a, b):

    for i, (x, y) in enumerate(zip(a, b)):

        if x != y:
            return i

    if len(a) != len(b):
        return min(len(a), len(b))

    return None


def compare(result, reference):

    ids = result.generated_token_ids

    expected = reference["generated_token_ids"]

    return {
        "exact_token_match": ids == expected,

        "exact_text_match": (
            result.generated_text
            == reference["generated_text"]
        ),

        "same_output_length": len(ids) == len(expected),

        "first_mismatch": first_mismatch(
            expected,
            ids,
        ),
    }


def checkpoint_path(prompt_id, repetition):

    digest = hashlib.sha256(
        prompt_id.encode("utf-8")
    ).hexdigest()

    return (
        OUTPUT / "progress"
        / f"{digest}_r{repetition}.json"
    )


def load_completed(expected, signature_hash):

    completed = {}

    directory = OUTPUT / "progress"

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in directory.glob("*.json"):

        row = json.loads(path.read_text())

        verify_record_checksum(row)

        assert row["experiment_signature_sha256"] == (
            signature_hash
        )

        key = (
            row["prompt_id"],
            row["repetition"],
        )

        assert key in expected

        assert key not in completed

        assert path == checkpoint_path(*key)

        assert row["identity"] == expected[key]

        assert "autoregressive" in row

        assert "speculative" in row

        completed[key] = row

    return completed


def summarize(rows, diagnostic_ids):

    # Keep all raw timings. Report correctness-preserving
    # speedup separately from unconditional speedup.

    groups = {
        "overall": rows,

        "diagnostic_9": [
            row for row in rows
            if row["prompt_id"] in diagnostic_ids
        ],

        "remaining_291": [
            row for row in rows
            if row["prompt_id"] not in diagnostic_ids
        ],
    }

    for dataset in (
        "humaneval",
        "gsm8k",
        "cnn_dailymail",
    ):

        groups[dataset] = [
            row for row in rows
            if row["identity"]["dataset"] == dataset
        ]

    summary = {}

    for name, group in groups.items():

        if not group:
            continue

        matched = [
            row for row in group
            if row["comparison"]["correctness_preserving"]
        ]

        ar_latencies = [
            row["autoregressive"][
                "latency_ms_per_token"
            ]
            for row in group
        ]

        sd_latencies = [
            row["speculative"][
                "latency_ms_per_token"
            ]
            for row in group
        ]

        by_prompt = defaultdict(list)

        for row in group:

            by_prompt[row["prompt_id"]].append(row)

        # Average repetitions within each prompt first,
        # so prompts, rather than repeated runs, are
        # the independent workload units.

        prompt_ar = []

        prompt_sd = []

        prompt_speedups = []

        fully_matching_prompts = 0

        for prompt_rows in by_prompt.values():

            a = statistics.mean(
                row["autoregressive"][
                    "latency_ms_per_token"
                ]
                for row in prompt_rows
            )

            s = statistics.mean(
                row["speculative"][
                    "latency_ms_per_token"
                ]
                for row in prompt_rows
            )

            prompt_ar.append(a)

            prompt_sd.append(s)

            if all(
                row["comparison"]["correctness_preserving"]
                for row in prompt_rows
            ):

                fully_matching_prompts += 1

                prompt_speedups.append(a / s)

        ar_mean = statistics.mean(prompt_ar)

        sd_mean = statistics.mean(prompt_sd)

        summary[name] = {
            "prompts": len(by_prompt),

            "paired_trials": len(group),

            "ar_reference_matches": sum(
                row["ar_reference_comparison"][
                    "exact_token_match"
                ]
                for row in group
            ),

            "sd_reference_matches": sum(
                row["sd_reference_comparison"][
                    "exact_token_match"
                ]
                for row in group
            ),

            "direct_ar_sd_matches": sum(
                row["comparison"]["same_generated_tokens"]
                for row in group
            ),

            "correctness_preserving_pairs":
                len(matched),

            "fully_matching_prompts":
                fully_matching_prompts,

            "ar_mean_ms_per_token": ar_mean,

            "sd_mean_ms_per_token": sd_mean,

            "unconditional_ratio_of_mean_latencies":
                ar_mean / sd_mean,

            "median_pair_ar_ms_per_token":
                statistics.median(ar_latencies),

            "median_pair_sd_ms_per_token":
                statistics.median(sd_latencies),

            "mean_correctness_preserving_prompt_speedup": (
                statistics.mean(prompt_speedups)
                if prompt_speedups
                else None
            ),

            "maximum_peak_allocated_gib": max(
                row[method]["peak_allocated_gib"]
                for row in group
                for method in (
                    "autoregressive",
                    "speculative",
                )
            ),
        }

    return summary


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    parser.add_argument(
        "--status-only",
        action="store_true",
    )

    args = parser.parse_args()

    protocol = load_inference_protocol()

    workload = load_reference_workload(protocol)

    references = load_references(
        workload,
        protocol,
    )

    diagnostic_ids = set(
        load_e25_references()
    )

    repetitions = protocol.timing_repetitions

    gamma = protocol.primary_gamma

    assert repetitions == 3

    assert gamma == 4

    signature = build_experiment_signature(
        protocol,
        workload,
        additional_source_files=(
            RUNNER,
            "experiments/baseline/multidomain_pilot.py",
        ),
    )

    signature.update({
        "experiment_id": "E04c/E05b",

        "method": "paired_ar_sd",

        "draft_resident": True,

        "gamma": gamma,

        "timing_repetitions": repetitions,

        "reference_metadata_sha256":
            EXPECTED_REFERENCE_SHA256,

        "primary_performance_measurement": True,
    })

    signature_hash = json_sha256(signature)

    # Deterministic workload ordering, interleaving domains
    # rather than benchmarking entire domains consecutively.

    ordered = list(workload)

    random.Random(42).shuffle(ordered)

    expected = {
        (
            item["identity"]["prompt_id"],
            repetition,
        ): item["identity"]

        for item in ordered

        for repetition in range(1, repetitions + 1)
    }

    total = len(expected)

    assert total == 900

    print("Experiment signature:", signature_hash)

    print("Frozen references:", len(references))

    print("Paired trials:", total)

    print("Measured generations:", total * 2)

    if args.preflight_only:

        print("E04c/E05b CPU preflight: PASS")

        return

    if not args.status_only and git_output(
        "status", "--porcelain"
    ):

        raise RuntimeError(
            "Benchmark requires a clean committed working tree"
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (OUTPUT / ".writer.lock").open("a+") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        signature_path = OUTPUT / "experiment_signature.json"

        signature_record = {
            "signature": signature,

            "signature_sha256": signature_hash,
        }

        if signature_path.exists():

            assert json.loads(
                signature_path.read_text()
            ) == signature_record

        else:

            atomic_write_json(
                signature_path,
                signature_record,
            )

        completed = load_completed(
            expected,
            signature_hash,
        )

        print(
            f"Completed pairs: {len(completed)}/{total}",
            flush=True,
        )

        if args.status_only:

            return

        if len(completed) < total:

            ar, sd, loaded_protocol = (
                load_primary_paired_generators()
            )

            assert loaded_protocol == protocol

            assert ar.model is sd.model

            assert ar.tokenizer is sd.tokenizer

            warmup = replace(
                protocol.generation,
                max_new_tokens=8,
            )

            for generator in (ar, sd):

                generator.warmup(
                    "The future of artificial intelligence is",
                    config=warmup,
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

                "target_dtype": str(
                    next(ar.model.parameters()).dtype
                ),

                "draft_dtype": str(
                    next(sd.draft_model.parameters()).dtype
                ),

                "target_attention":
                    ar.model.config._attn_implementation,

                "draft_attention":
                    sd.draft_model.config._attn_implementation,
            }

            for prompt_index, item in enumerate(ordered):

                identity = item["identity"]

                source = item["record"]

                prompt_id = identity["prompt_id"]

                reference = references[prompt_id]

                verify_reference_inputs(
                    ar,
                    item,
                    protocol,
                )

                for repetition in range(
                    1,
                    repetitions + 1,
                ):

                    key = (prompt_id, repetition)

                    if key in completed:
                        continue

                    methods = [
                        ("autoregressive", ar),
                        ("speculative", sd),
                    ]

                    if (prompt_index + repetition) % 2 == 0:

                        methods.reverse()

                    row = {
                        "prompt_id": prompt_id,

                        "identity": identity,

                        "repetition": repetition,

                        "gamma": gamma,

                        "experiment_signature_sha256":
                            signature_hash,

                        "execution_order": [
                            name
                            for name, _ in methods
                        ],

                        "execution": {
                            **execution,

                            "timestamp_utc": (
                                datetime.now(timezone.utc)
                                .isoformat()
                            ),
                        },
                    }

                    results = {}

                    for name, generator in methods:

                        result = generator.generate(
                            prompt=source.prompt,

                            prompt_id=prompt_id,

                            config=protocol.generation,
                        )

                        validate_generation(
                            result,
                            source,
                            generator.tokenizer.eos_token_id,
                        )

                        results[name] = result

                        row[name] = result.to_dict()

                    a = results["autoregressive"]

                    s = results["speculative"]

                    ar_cmp = compare(a, reference)

                    sd_cmp = compare(s, reference)

                    direct_match = (
                        a.generated_token_ids
                        == s.generated_token_ids
                    )

                    row["ar_reference_comparison"] = ar_cmp

                    row["sd_reference_comparison"] = sd_cmp

                    row["comparison"] = {
                        "same_generated_tokens":
                            direct_match,

                        "first_ar_sd_mismatch":
                            first_mismatch(
                                a.generated_token_ids,
                                s.generated_token_ids,
                            ),

                        "correctness_preserving": (
                            ar_cmp["exact_token_match"]
                            and sd_cmp["exact_token_match"]
                            and direct_match
                        ),

                        "speedup": (
                            a.latency_ms_per_token
                            / s.latency_ms_per_token
                        ),

                        "wall_time_speedup": (
                            a.wall_time_seconds
                            / s.wall_time_seconds
                        ),
                    }

                    row = seal_record(row)

                    atomic_write_json(
                        checkpoint_path(*key),
                        row,
                    )

                    completed[key] = row

                    print(
                        f"[{len(completed)}/{total}] "
                        f"{prompt_id} r={repetition} | "
                        f"AR={a.latency_ms_per_token:.3f} | "
                        f"SD={s.latency_ms_per_token:.3f} | "
                        f"speedup={row['comparison']['speedup']:.3f}x | "
                        f"exact={row['comparison']['correctness_preserving']}",
                        flush=True,
                    )

        assert len(completed) == total

        rows = [
            completed[key]
            for key in expected
        ]

        summary = summarize(
            rows,
            diagnostic_ids,
        )

        artifact = {
            "experiment_id": "E04c/E05b",

            "status": "completed",

            "experiment_signature": signature,

            "experiment_signature_sha256":
                signature_hash,

            "completed_pairs": len(rows),

            "completed_generations": len(rows) * 2,

            "summary": summary,

            "paired_trials": rows,
        }

        path = OUTPUT / "benchmark_gamma4.json"

        if path.exists():

            assert json.loads(
                path.read_text()
            ) == artifact

        else:

            atomic_write_json(
                path,
                artifact,
            )

        print("\n===== FINAL BENCHMARK SUMMARY =====")

        print(json.dumps(summary, indent=2))

        print("Completed pairs:", len(rows))

        print("Completed generations:", len(rows) * 2)

        print("Artifact:", path.relative_to(ROOT))

        print("Artifact SHA256:", file_sha256(path))

        print("E04c/E05b execution: COMPLETE")

        if summary["overall"][
            "correctness_preserving_pairs"
        ] != total:

            print(
                "Correctness mismatches detected and preserved."
            )


if __name__ == "__main__":
    main()
