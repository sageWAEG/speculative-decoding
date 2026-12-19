"""E21b: Supplemental clean-run speculation-length sweep.

Extends E21 for optimized conditions C and D.
Gamma 8 is repeated as a within-allocation control.
"""

import json
import os
import random
import socket
from pathlib import Path
from unittest.mock import patch

import torch
import transformers

from experiments.factorial import evaluate_full_factorial as e20
from experiments.factorial import evaluate_gamma_sweep as e21

from src.config import PROJECT_ROOT
from src.primary_inference import load_primary_ar_generator
from src.reference_workload import load_reference_workload
from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
    verify_record_checksum,
)
from src.speculative import SpeculativeGenerator
from src.graph_candidate_generator import GraphDecoderPool, CACHE_BUCKETS

from experiments.baseline.benchmark_primary import load_references
from experiments.distillation.evaluate_kd_variants import load_variant


ROOT = PROJECT_ROOT
OUTPUT = ROOT / "results/factorial/e21b"
BLOCKS = OUTPUT / "blocks"

ORIGINAL = ROOT / "results/factorial/e21/gamma_sweep.json"

ORIGINAL_SHA256 = (
    "bdb582b3db7769208a663db5485feefe"
    "29462a5ccd8a3dcee02c318da2f68796"
)

GAMMAS = [8, 10, 12, 16]

CONDITIONS = {
    "C": "A",
    "D": "B1",
}

ORDERS = [
    ["C", "D"],
    ["D", "C"],
    ["C", "D"],
]

REPETITIONS = 3
SEED = 42
EXPECTED_TRIALS = 2160


def gamma_order(repetition):
    values = list(GAMMAS)
    random.Random(SEED + repetition).shuffle(values)
    return values


def summarize(rows):
    result = {}

    for condition in CONDITIONS:
        result[condition] = {}

        for gamma in GAMMAS:
            group = [
                row for row in rows
                if row["condition"] == condition
                and row["gamma"] == gamma
            ]

            assert len(group) == 270

            seconds = sum(
                r["clean"]["wall_time_seconds"]
                for r in group
            )

            tokens = sum(
                r["clean"]["generated_tokens"]
                for r in group
            )

            mean_latency = sum(
                r["clean"]["latency_ms_per_token"]
                for r in group
            ) / len(group)

            result[condition][str(gamma)] = {
                "trials": len(group),
                "generated_tokens": tokens,
                "total_generation_seconds": seconds,
                "pooled_ms_per_token": 1000 * seconds / tokens,
                "mean_ms_per_token": mean_latency,
                "pooled_tokens_per_second": tokens / seconds,
                "reference_matches": sum(
                    r["clean_reference_match"] for r in group
                ),
                "graph_decode_calls": sum(
                    r["graph_decode_calls"] for r in group
                ),
            }

    for condition in CONDITIONS:
        anchor = result[condition]["8"]["pooled_ms_per_token"]

        for gamma in GAMMAS:
            entry = result[condition][str(gamma)]

            entry["speedup_vs_gamma8"] = (
                anchor / entry["pooled_ms_per_token"]
            )

    return result


@torch.inference_mode()
def main():

    assert torch.cuda.is_available()

    assert not e20.git(
        "status",
        "--porcelain",
        "--untracked-files=no"
    ), "Commit tracked changes before execution."

    assert file_sha256(ORIGINAL) == ORIGINAL_SHA256

    original = json.loads(ORIGINAL.read_text())
    assert original["status"] == "completed"
    assert json_sha256(original["signature"]) == original["signature_sha256"]

    manifest, selection = e20.verify_frozen_implementation()

    for name, expected_hash in original["signature"]["source_sha256"].items():
        assert file_sha256(ROOT / name) == expected_hash, name

    OUTPUT.mkdir(parents=True, exist_ok=True)
    BLOCKS.mkdir(parents=True, exist_ok=True)

    artifact_path = OUTPUT / "extended_gamma_sweep.json"

    assert not artifact_path.exists(), "Experiment already completed."

    ar, protocol = load_primary_ar_generator()

    assert not protocol.generation.do_sample
    assert protocol.generation.max_new_tokens == 64

    assert (
        json_sha256(protocol.to_dict())
        == json_sha256(original["signature"]["protocol"])
    ), "Protocol differs from E21."

    workload = load_reference_workload(protocol)
    references = load_references(workload, protocol)

    selected = e21.select_gamma_workload(workload, references)

    workload_identity = [
        {
            **item["identity"],
            "input_length_stratum": item["input_length_stratum"],
            "previously_focused": item["previously_focused"],
        }
        for item in selected
    ]

    assert len(selected) == 90

    assert (
        workload_identity == original["signature"]["workload"]
    ), "Workload differs from original E21."

    focused_ids = {
        item["identity"]["prompt_id"]
        for item in selected
        if item["previously_focused"]
    }

    expected_ids = {
        item["identity"]["prompt_id"]
        for item in selected
    }

    required = [
        item["identity"]["input_tokens"]
        + protocol.generation.max_new_tokens
        for item in workload
    ]

    warmup_items = e20.choose_warmup_prompts(
        workload,
        protocol
    )

    execution = {
        "git_commit": e20.git("rev-parse", "HEAD"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(0),
    }

    signature = {
        "experiment_id": "E21b",
        "original_e21_sha256": ORIGINAL_SHA256,
        "protocol": protocol.to_dict(),
        "workload": workload_identity,
        "conditions": CONDITIONS,
        "gammas": GAMMAS,
        "condition_orders": ORDERS,
        "gamma_orders": [
            gamma_order(r)
            for r in range(1, REPETITIONS + 1)
        ],
        "repetitions": REPETITIONS,
        "seed": SEED,
        "measurement_mode": "clean_generation_only",
        "warmup_method": "one representative per cache bucket",
        "cache_buckets": CACHE_BUCKETS,
        "draft_weights_sha256": selection["model_weights_sha256"],
        "source_sha256": {
            **original["signature"]["source_sha256"],
            str(Path(__file__).resolve().relative_to(ROOT)):
                file_sha256(Path(__file__)),
        },
        "software": {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "execution": execution,
    }

    signature_hash = json_sha256(signature)
    signature_path = OUTPUT / "signature.json"

    if signature_path.exists():
        existing = json.loads(signature_path.read_text())

        assert json_sha256(existing) == signature_hash, (
            "Cannot resume with a different experiment signature "
            "or GPU allocation."
        )
    else:
        atomic_write_json(signature_path, signature)

    results = []

    print("===== E21b EXTENDED GAMMA SWEEP =====")
    print("Prompts:", len(selected))
    print("Gammas:", GAMMAS)
    print("Expected generations:", EXPECTED_TRIALS)

    for repetition, order in enumerate(ORDERS, 1):

        items = (
            list(reversed(selected))
            if repetition == 2
            else selected
        )

        for condition in order:

            missing = [
                gamma for gamma in gamma_order(repetition)
                if not (
                    BLOCKS / f"{condition}_g{gamma}_r{repetition}.json"
                ).exists()
            ]

            draft = sd = pool = None

            if missing:
                draft = load_variant(
                    CONDITIONS[condition], protocol
                )

                sd = SpeculativeGenerator(
                    target_model=ar.model,
                    draft_model=draft,
                    tokenizer=ar.tokenizer,
                    device=protocol.device,
                    gamma=8,
                )

                pool = GraphDecoderPool(draft)
                pool.initialize(required)

            for gamma in gamma_order(repetition):

                path = BLOCKS / (
                    f"{condition}_g{gamma}_r{repetition}.json"
                )

                print(
                    f"\n===== {condition} GAMMA {gamma} "
                    f"REP {repetition} =====",
                    flush=True
                )

                if path.exists():

                    block = json.loads(path.read_text())

                    assert block["signature_sha256"] == signature_hash
                    assert block["condition"] == condition
                    assert block["gamma"] == gamma
                    assert block["repetition"] == repetition

                    rows = block["trials"]

                else:

                    sd.set_gamma(gamma)
                    assert sd.gamma == gamma

                    with patch.object(e20, "GAMMA", gamma):

                        rows = e20.run_block(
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

                    block = {
                        "signature_sha256": signature_hash,
                        "condition": condition,
                        "gamma": gamma,
                        "repetition": repetition,
                        "graph_pool": pool.snapshot(),
                        "trials": rows,
                    }

                assert len(rows) == 90

                assert {
                    row["identity"]["prompt_id"]
                    for row in rows
                } == expected_ids

                for row in rows:
                    verify_record_checksum(row)

                    assert row["gamma"] == gamma
                    assert row["clean"]["gamma"] == gamma
                    assert row["condition"] == condition
                    assert row["repetition"] == repetition
                    assert row["optimized_execution"]

                assert sum(
                    row["graph_decode_calls"] for row in rows
                ) > 0

                if not path.exists():
                    atomic_write_json(path, block)

                results.extend(rows)

                print(
                    "Completed:",
                    len(results),
                    "/",
                    EXPECTED_TRIALS,
                    flush=True
                )

            del pool, sd, draft
            e20.release_memory()

    assert len(results) == EXPECTED_TRIALS

    assert len({
        (
            r["identity"]["prompt_id"],
            r["condition"],
            r["gamma"],
            r["repetition"],
        )
        for r in results
    }) == EXPECTED_TRIALS

    summary = summarize(results)

    best = {
        condition: {
            "best_tested_pooled_gamma": min(
                GAMMAS,
                key=lambda g:
                    summary[condition][str(g)]["pooled_ms_per_token"]
            ),
            "best_tested_mean_gamma": min(
                GAMMAS,
                key=lambda g:
                    summary[condition][str(g)]["mean_ms_per_token"]
            ),
        }
        for condition in CONDITIONS
    }

    artifact = {
        "experiment_id": "E21b",
        "status": "completed",
        "signature": signature,
        "signature_sha256": signature_hash,
        "execution": execution,
        "completed_generations": len(results),
        "summary": summary,
        "best_tested_gamma": best,
        "trials": results,
    }

    atomic_write_json(artifact_path, artifact)

    print("\n===== EXTENDED GAMMA RESULTS =====")
    print(json.dumps(summary, indent=2))

    print("\n===== BEST TESTED GAMMA =====")
    print(json.dumps(best, indent=2))

    print("Artifact:", artifact_path)
    print("Artifact SHA256:", file_sha256(artifact_path))
    print("E21b: COMPLETE")


if __name__ == "__main__":
    main()
