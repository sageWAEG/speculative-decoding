"""E08b/E10/E12: Focused attention and execution profiling."""

import json
import os
import socket
import subprocess

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch

from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function,
)

import transformers.generation.utils as generation_utils

from src.config import PROJECT_ROOT

from src.inference_protocol import load_inference_protocol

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
)

from src.component_profiler import profile_components

from experiments.baseline.benchmark_primary import (
    load_references,
)

from experiments.baseline.multidomain_pilot import (
    validate_generation,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/profiling/execution_analysis"

RUNNER = "experiments/profiling/profile_execution.py"

PROMPT_IDS = [
    "humaneval:HumanEval/86",
    "humaneval:HumanEval/160",
    "gsm8k:864",
    "gsm8k:1301",
    "cnn_dailymail:d8aee1ae4b1130afbf0572a49afc2f5366b181c9",
    "cnn_dailymail:588ca87bfc1312c18331d72da7d31e4442c4e685",
]

GAMMAS = [1, 4, 8]

REPETITIONS = 2


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


@contextmanager
def annotate_execution(sd):
    """Add named regions to the PyTorch profiler trace."""

    def wrap(original, label):

        @wraps(original)
        def measured(*args, **kwargs):

            with record_function(label):

                return original(*args, **kwargs)

        return measured

    original_factory = sd.model._get_candidate_generator

    @wraps(original_factory)
    def annotated_factory(*args, **kwargs):

        generator = original_factory(*args, **kwargs)

        generator.get_candidates = wrap(
            generator.get_candidates,
            "SD::candidate_generation",
        )

        generator.update_candidate_strategy = wrap(
            generator.update_candidate_strategy,
            "SD::strategy_update",
        )

        return generator

    with ExitStack() as stack:

        stack.enter_context(
            patch.object(
                sd.model,
                "_get_candidate_generator",
                new=annotated_factory,
            )
        )

        stack.enter_context(
            patch.object(
                sd.model,
                "forward",
                new=wrap(
                    sd.model.forward,
                    "SD::target_forward",
                ),
            )
        )

        stack.enter_context(
            patch.object(
                sd.draft_model,
                "forward",
                new=wrap(
                    sd.draft_model.forward,
                    "SD::draft_forward",
                ),
            )
        )

        stack.enter_context(
            patch.object(
                generation_utils,
                "_speculative_sampling",
                new=wrap(
                    generation_utils._speculative_sampling,
                    "SD::speculative_sampling",
                ),
            )
        )

        yield


def run_attention(sd, item, reference, protocol, gamma):

    sd.set_gamma(gamma)

    source = item["record"]

    with profile_components(
        target_model=sd.model,
        draft_model=sd.draft_model,
        gamma=gamma,
        do_sample=False,
        profile_attention=True,
    ) as recorder:

        result = sd.generate(
            prompt=source.prompt,
            prompt_id=source.prompt_id,
            config=protocol.generation,
        )

    measurements = recorder.summarize(result)

    validate_generation(
        result,
        source,
        sd.tokenizer.eos_token_id,
    )

    components = measurements["components"]

    target_ms = components[
        "target_forward"
    ]["cuda_stream_ms"]

    attention_ms = components[
        "target_attention"
    ]["cuda_stream_ms"]

    return {
        "identity": item["identity"],

        "gamma": gamma,

        "generation": result.to_dict(),

        "profile": measurements,

        "target_forward_ms": target_ms,

        "target_attention_ms": attention_ms,

        "target_nonattention_residual_ms":
            target_ms - attention_ms,

        "attention_fraction":
            attention_ms / target_ms,

        "reference_match": (
            result.generated_token_ids
            == reference["generated_token_ids"]
        ),
    }


def run_trace(sd, item, config, reference, mode, index):

    source = item["record"]

    sd.set_gamma(4)

    trace_path = OUTPUT / (
        f"trace_{index:02d}_{mode}.json"
    )

    table_path = OUTPUT / (
        f"operators_{index:02d}_{mode}.txt"
    )

    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as profiler:

        with annotate_execution(sd):

            result = sd.generate(
                prompt=source.prompt,
                prompt_id=source.prompt_id,
                config=config,
            )

    validate_generation(
        result,
        source,
        sd.tokenizer.eos_token_id,
    )

    profiler.export_chrome_trace(
        str(trace_path)
    )

    averages = profiler.key_averages()

    table = averages.table(
        sort_by="self_cuda_time_total",
        row_limit=40,
    )

    table_path.write_text(table + "\n")

    regions = []

    for event in averages:

        if event.key.startswith("SD::"):

            regions.append({
                "name": event.key,

                "calls": event.count,

                "cpu_total_us":
                    float(event.cpu_time_total),

                "self_cpu_total_us":
                    float(event.self_cpu_time_total),

                "device_total_us":
                    float(event.device_time_total),

                "self_device_total_us":
                    float(event.self_device_time_total),
            })

    return {
        "identity": item["identity"],

        "gamma": 4,

        "mode": mode,

        "generation_config": config.to_dict(),

        "generation": result.to_dict(),

        "reference_match": (
            result.generated_token_ids
            == reference["generated_token_ids"]
            if mode == "greedy"
            else None
        ),

        "regions": regions,

        "trace_path": str(
            trace_path.relative_to(ROOT)
        ),

        "trace_sha256": file_sha256(trace_path),

        "operator_table_path": str(
            table_path.relative_to(ROOT)
        ),

        "primary_performance_measurement": False,
    }


def main():

    assert not git_output(
        "status", "--porcelain"
    )

    protocol = load_inference_protocol()

    workload = load_reference_workload(protocol)

    references = load_references(
        workload,
        protocol,
    )

    inventory = {
        item["identity"]["prompt_id"]: item
        for item in workload
    }

    selected = [
        inventory[prompt_id]
        for prompt_id in PROMPT_IDS
    ]

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Keep a failed or completed run separate.
    # Do not overwrite existing trace evidence.

    artifact_path = OUTPUT / "execution_analysis.json"

    if artifact_path.exists():

        raise RuntimeError(
            "Execution analysis artifact already exists"
        )

    if list(OUTPUT.glob("trace_*.json")):

        raise RuntimeError(
            "Existing traces found; preserve them before rerunning"
        )

    ar, sd, loaded_protocol = (
        load_primary_paired_generators()
    )

    assert loaded_protocol == protocol

    greedy = protocol.generation

    stochastic = replace(
        greedy,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    for gamma in GAMMAS:

        sd.set_gamma(gamma)

        sd.warmup(
            "The future of artificial intelligence is",
            config=replace(
                greedy,
                max_new_tokens=8,
            ),
            iterations=2,
        )

    sd.set_gamma(4)

    sd.warmup(
        "The future of artificial intelligence is",
        config=replace(
            stochastic,
            max_new_tokens=8,
        ),
        iterations=2,
    )

    artifact = {
        "experiment_id": "E08b/E10/E12",

        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "git_commit": git_output(
            "rev-parse", "HEAD"
        ),

        "hardware": {
            "hostname": socket.gethostname(),

            "slurm_job_id":
                os.environ.get("SLURM_JOB_ID"),

            "gpu":
                torch.cuda.get_device_name(0),
        },

        "software": {
            "torch": str(torch.__version__),

            "transformers":
                __import__("transformers").__version__,
        },

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in (
                RUNNER,
                "src/component_profiler.py",
                "src/instrumentation.py",
                "src/speculative.py",
                "src/primary_inference.py",
                "src/generation.py",
            )
        },

        "protocol": protocol.to_dict(),

        "prompt_ids": PROMPT_IDS,

        "attention_trials": [],

        "traces": [],

        "primary_performance_measurement": False,

        "status": "running",
    }

    try:

        print("===== ATTENTION BREAKDOWN =====")

        for gamma in GAMMAS:

            for item in selected:

                prompt_id = item["identity"]["prompt_id"]

                verify_reference_inputs(
                    sd,
                    item,
                    protocol,
                )

                for repetition in range(
                    1, REPETITIONS + 1
                ):

                    row = run_attention(
                        sd,
                        item,
                        references[prompt_id],
                        protocol,
                        gamma,
                    )

                    row["repetition"] = repetition

                    artifact["attention_trials"].append(row)

                    print(
                        f"gamma={gamma} "
                        f"{prompt_id} "
                        f"rep={repetition} | "
                        f"attention fraction="
                        f"{row['attention_fraction']:.4f}",
                        flush=True,
                    )

        print("\n===== REPRESENTATIVE TRACES =====")

        for index, item in enumerate(selected, start=1):

            prompt_id = item["identity"]["prompt_id"]

            for mode, config in (
                ("greedy", greedy),
                ("stochastic", stochastic),
            ):

                row = run_trace(
                    sd,
                    item,
                    config,
                    references[prompt_id],
                    mode,
                    index,
                )

                artifact["traces"].append(row)

                print(
                    f"Trace {index} | {mode} | "
                    f"{prompt_id}",
                    flush=True,
                )

                for region in row["regions"]:

                    print(json.dumps(region))

        artifact["status"] = "completed"

    except Exception as error:

        artifact["status"] = "failed"

        artifact["error"] = repr(error)

        raise

    finally:

        atomic_write_json(
            artifact_path,
            artifact,
        )

    print("\n===== ATTENTION SUMMARY =====")

    for gamma in GAMMAS:

        rows = [
            row for row in artifact["attention_trials"]
            if row["gamma"] == gamma
        ]

        target = sum(
            row["target_forward_ms"]
            for row in rows
        )

        attention = sum(
            row["target_attention_ms"]
            for row in rows
        )

        print(json.dumps({
            "gamma": gamma,

            "trials": len(rows),

            "target_forward_ms": target,

            "target_attention_ms": attention,

            "attention_fraction":
                attention / target,

            "nonattention_residual_ms":
                target - attention,
        }, indent=2))

    print("\n===== FINAL RESULT =====")

    print(
        "Attention trials:",
        len(artifact["attention_trials"]),
    )

    print(
        "Trace files:",
        len(artifact["traces"]),
    )

    print("Artifact:", artifact_path.relative_to(ROOT))

    print("Artifact SHA256:", file_sha256(artifact_path))

    print("Focused execution profiling: COMPLETE")


if __name__ == "__main__":
    main()
