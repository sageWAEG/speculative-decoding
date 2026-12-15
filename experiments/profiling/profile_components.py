"""Multi-domain component profiling across speculation lengths.

E07/E08/E09/E11:
Candidate generation, target verification,
post-forward processing and acceptance statistics.

Clean and instrumented generation runs are separate.
"""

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

from src.inference_protocol import (
    load_inference_protocol,
)

from src.primary_inference import (
    load_primary_paired_generators,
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
    verify_record_checksum,
)

from src.component_profiler import (
    profile_components,
)

from experiments.baseline.benchmark_primary import (
    load_references,
)

from experiments.baseline.multidomain_pilot import (
    validate_generation,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/profiling/component_sweep"

RUNNER = "experiments/profiling/profile_components.py"

DATASETS = [
    "humaneval",
    "gsm8k",
    "cnn_dailymail",
]

REPETITIONS = 3

SEED = 42


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def select_workload(workload, references):

    selected = []

    for dataset in DATASETS:

        rows = [
            item for item in workload
            if item["identity"]["dataset"] == dataset
        ]

        rows.sort(
            key=lambda item: (
                item["identity"]["input_tokens"],
                item["identity"]["source_index"],
            )
        )

        # Five input-length strata, twenty prompts each.
        # Within each stratum choose a short-output
        # and long-output representative.

        assert len(rows) == 100

        for stratum in range(5):

            group = rows[
                stratum * 20:
                (stratum + 1) * 20
            ]

            group.sort(
                key=lambda item: (
                    references[
                        item["identity"]["prompt_id"]
                    ]["generated_tokens"],

                    item["identity"]["source_index"],
                )
            )

            for role, item in (
                ("short_output", group[0]),
                ("long_output", group[-1]),
            ):

                selected.append({
                    **item,

                    "input_length_stratum":
                        stratum + 1,

                    "selection_role": role,
                })

    assert len(selected) == 30

    assert len({
        item["identity"]["prompt_id"]
        for item in selected
    }) == 30

    random.Random(SEED).shuffle(selected)

    return selected


def summarize(rows):

    groups = defaultdict(list)

    for row in rows:

        groups[(
            row["identity"]["dataset"],
            row["gamma"],
        )].append(row)

        groups[(
            "overall",
            row["gamma"],
        )].append(row)

    output = []

    for (dataset, gamma), trials in sorted(
        groups.items()
    ):

        clean = [
            row["clean"]
            for row in trials
        ]

        profiles = [
            row["profile"]
            for row in trials
        ]

        emitted = sum(
            row["generated_tokens"]
            for row in profiles
        )

        proposed = sum(
            row["acceptance"]["summary"][
                "total_proposed_tokens"
            ]
            for row in profiles
        )

        accepted = sum(
            row["acceptance"]["summary"][
                "total_accepted_tokens"
            ]
            for row in profiles
        )

        iterations = sum(
            row["iterations"]
            for row in profiles
        )

        component_totals = defaultdict(float)

        for profile in profiles:

            for name, data in profile[
                "components"
            ].items():

                component_totals[name] += (
                    data["cuda_stream_ms"]
                )

        stage_names = [
            "candidate",
            "target_preparation",
            "target_forward",
            "post_forward",
        ]

        stage_sum = sum(
            component_totals[name]
            for name in stage_names
        )

        clean_latency = statistics.mean(
            row["latency_ms_per_token"]
            for row in clean
        )

        profile_latency = statistics.mean(
            row["instrumented_wall_ms"]
            / row["generated_tokens"]
            for row in profiles
        )

        output.append({
            "dataset": dataset,

            "gamma": gamma,

            "profiled_generations": len(trials),

            "clean_mean_ms_per_token":
                clean_latency,

            "instrumented_mean_ms_per_token":
                profile_latency,

            "instrumentation_overhead_ratio":
                profile_latency / clean_latency,

            "acceptance_rate": (
                accepted / proposed
                if proposed else None
            ),

            "effective_tokens_per_iteration":
                emitted / iterations,

            "total_iterations": iterations,

            "total_proposed_tokens": proposed,

            "total_accepted_tokens": accepted,

            "total_emitted_tokens": emitted,

            "component_cuda_ms_per_token": {
                name: value / emitted
                for name, value
                in component_totals.items()
            },

            "stage_cuda_fraction": {
                name: component_totals[name] / stage_sum
                for name in stage_names
            },

            "clean_reference_matches": sum(
                row["clean_reference_match"]
                for row in trials
            ),

            "profile_reference_matches": sum(
                row["profile_reference_match"]
                for row in trials
            ),

            "profile_clean_matches": sum(
                row["profile_clean_match"]
                for row in trials
            ),
        })

    return output


def main():

    protocol = load_inference_protocol()

    workload = load_reference_workload(protocol)

    references = load_references(
        workload,
        protocol,
    )

    selected = select_workload(
        workload,
        references,
    )

    gammas = list(
        protocol.sensitivity_gammas
    )

    identities = [
        {
            **item["identity"],

            "input_length_stratum":
                item["input_length_stratum"],

            "selection_role":
                item["selection_role"],

            "reference_output_tokens":
                references[
                    item["identity"]["prompt_id"]
                ]["generated_tokens"],
        }

        for item in selected
    ]

    print("===== PROFILING WORKLOAD =====")

    for item in identities:

        print(
            item["dataset"],

            item["prompt_id"],

            "| input:",
            item["input_tokens"],

            "| output:",
            item["reference_output_tokens"],

            "| stratum:",
            item["input_length_stratum"],
        )

    if "--preflight-only" in os.sys.argv:

        print("Prompts:", len(selected))

        print("Gamma values:", gammas)

        print(
            "Profiled generations:",
            len(selected) * len(gammas) * REPETITIONS
        )

        print("CPU preflight: PASS")

        return

    assert not git_output(
        "status",
        "--porcelain",
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    signature = {
        "experiment_id": "E07/E08/E09/E11",

        "protocol": protocol.to_dict(),

        "workload": identities,

        "workload_sha256":
            json_sha256(identities),

        "gammas": gammas,

        "repetitions": REPETITIONS,

        "profile_attention": False,

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in (
                RUNNER,
                "src/component_profiler.py",
                "src/instrumentation.py",
                "src/primary_inference.py",
                "src/model_loader.py",
                "src/autoregressive.py",
                "src/speculative.py",
                "src/generation.py",
                "src/metrics.py",
                "src/reference_workload.py",
                "experiments/baseline/benchmark_primary.py",
            )
        },

        "reference_metadata_sha256":
            file_sha256(
                ROOT / (
                    "results/references/"
                    "reference_generation_metadata.json"
                )
            ),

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

    # Build a deterministic schedule.
    schedule = []

    for repetition in range(1, REPETITIONS + 1):

        for index, item in enumerate(selected):

            offset = (
                index + repetition - 1
            ) % len(gammas)

            order = (
                gammas[offset:]
                + gammas[:offset]
            )

            for gamma in order:

                schedule.append((
                    item,
                    gamma,
                    repetition,
                ))

    total = len(schedule)

    assert total == 450

    progress = OUTPUT / "progress"

    progress.mkdir(exist_ok=True)

    ar, sd, loaded_protocol = (
        load_primary_paired_generators()
    )

    assert loaded_protocol == protocol

    warmup = replace(
        protocol.generation,
        max_new_tokens=8,
    )

    for gamma in gammas:

        sd.set_gamma(gamma)

        sd.warmup(
            "The future of artificial intelligence is",
            config=warmup,
            iterations=2,
        )

    execution = {
        "git_commit":
            git_output("rev-parse", "HEAD"),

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
    }

    completed = []

    for item, gamma, repetition in schedule:

        identity = item["identity"]

        source = item["record"]

        prompt_id = identity["prompt_id"]

        reference = references[prompt_id]

        key = json_sha256([
            prompt_id,
            gamma,
            repetition,
        ])

        path = progress / f"{key}.json"

        if path.exists():

            row = json.loads(path.read_text())

            verify_record_checksum(row)

            assert row[
                "experiment_signature_sha256"
            ] == signature_hash

            assert row["identity"] == identity

            assert row["gamma"] == gamma

            assert row["repetition"] == repetition

            completed.append(row)

            continue

        sd.set_gamma(gamma)

        verify_reference_inputs(
            sd,
            item,
            protocol,
        )

        # Clean generation: no instrumentation.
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
                gamma=gamma,
                do_sample=False,
                profile_attention=False,
            ) as recorder:

                result = sd.generate(
                    prompt=source.prompt,
                    prompt_id=prompt_id,
                    config=protocol.generation,
                )

            profile = recorder.summarize(result)

            return result, profile

        # Alternate measurement order to reduce
        # systematic clean/profile ordering effects.

        if (gamma + repetition) % 2 == 0:

            execution_order = [
                "clean",
                "profile",
            ]

            clean = run_clean()

            profiled, profile = run_profile()

        else:

            execution_order = [
                "profile",
                "clean",
            ]

            profiled, profile = run_profile()

            clean = run_clean()

        for result in (clean, profiled):

            validate_generation(
                result,
                source,
                sd.tokenizer.eos_token_id,
            )

        clean_match = (
            clean.generated_token_ids
            == reference["generated_token_ids"]
        )

        profile_match = (
            profiled.generated_token_ids
            == reference["generated_token_ids"]
        )

        profile_clean_match = (
            profiled.generated_token_ids
            == clean.generated_token_ids
        )

        row = seal_record({
            "experiment_signature_sha256":
                signature_hash,

            "identity": identity,

            "gamma": gamma,

            "repetition": repetition,

            "execution_order": execution_order,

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

            "clean_reference_match": clean_match,

            "profile_reference_match":
                profile_match,

            "profile_clean_match":
                profile_clean_match,
        })

        atomic_write_json(path, row)

        completed.append(row)

        components = profile[
            "component_cuda_ms_per_token"
        ]

        acceptance = profile[
            "acceptance"
        ]["summary"]

        print(
            f"[{len(completed)}/{total}] "
            f"{prompt_id} "
            f"gamma={gamma} rep={repetition} | "
            f"clean={clean.latency_ms_per_token:.3f} | "
            f"draft={components['candidate']:.3f} | "
            f"verify={components['target_forward']:.3f} | "
            f"post={components['post_forward']:.3f} | "
            f"accept={acceptance['acceptance_rate']} | "
            f"profile_match={profile_clean_match}",
            flush=True,
        )

        # An instrumentation-induced output change
        # would invalidate the clean/profile comparison.
        # Preserve the trial before stopping.

        if not profile_clean_match:

            raise RuntimeError(
                "Instrumented and clean sequences differ"
            )

    summary = summarize(completed)

    artifact = {
        "experiment_id": "E07/E08/E09/E11",

        "status": "completed",

        "signature": signature,

        "signature_sha256": signature_hash,

        "completed_profiled_generations":
            len(completed),

        "completed_clean_generations":
            len(completed),

        "summary": summary,

        "trials": completed,
    }

    path = OUTPUT / "component_sweep.json"

    if path.exists():

        assert json.loads(
            path.read_text()
        ) == artifact

    else:

        atomic_write_json(path, artifact)

    print("\n===== COMPONENT PROFILING SUMMARY =====")

    print(json.dumps(summary, indent=2))

    print("Completed profiling trials:", len(completed))

    print("Artifact:", path.relative_to(ROOT))

    print("Artifact SHA256:", file_sha256(path))

    print("Component profiling: COMPLETE")


if __name__ == "__main__":
    main()
