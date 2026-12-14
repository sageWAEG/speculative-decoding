"""Inspect target scores at the first AR/SD divergence.

Diagnostic only: collected scores and logits may change
memory consumption and runtime. Do not use these runs
as primary performance measurements.
"""

import hashlib
import json
import os
import socket
import subprocess

from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from src.autoregressive import AutoregressiveGenerator
from src.speculative import SpeculativeGenerator
from src.generation import GenerationConfig
from src.evaluation_loader import load_frozen_evaluation_dataset
from src.evaluation_data import sha256_file


ORIGINAL = Path(
    "results/baseline/"
    "multidomain_pilot_20261214_195744_185862.json"
)

REPEAT = Path(
    "results/baseline/"
    "multidomain_pilot_20261214_215402_752768.json"
)

DEVICE = "cuda:0"

CONFIG = GenerationConfig(
    max_new_tokens=64,
    do_sample=False,
    seed=42,
)

CASES = [
    ("humaneval:HumanEval/129", "failing"),
    ("humaneval:HumanEval/146", "passing_control"),
]


def load_references():

    assert sha256_file(ORIGINAL) == (
        "7e2ab95e8abf42163633934e4dec1b81d"
        "481003063e5b1fd3a8a5d1c72a2978d"
    )

    assert sha256_file(REPEAT) == (
        "5ace55a9ae1e38196ca088ee702dff99c"
        "b46906aeaf25009a7da1dad55e4cbac"
    )

    original = json.loads(ORIGINAL.read_text())
    repeat = json.loads(REPEAT.read_text())

    first = {
        pair["prompt_id"]: pair
        for pair in original["paired_trials"]
    }

    second = {
        pair["prompt_id"]: pair
        for pair in repeat["paired_trials"]
    }

    for prompt_id in first:

        for method in ["autoregressive", "speculative"]:

            assert first[prompt_id][method][
                "generated_token_ids"
            ] == second[prompt_id][method][
                "generated_token_ids"
            ]

    return first


def token_hash(ids):

    return hashlib.sha256(
        json.dumps(
            ids,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def collect_scores(generator, record, reference):

    inputs = generator.prepare_inputs(record.prompt)

    input_ids = inputs["input_ids"][0].cpu().tolist()

    assert len(input_ids) == record.input_tokens

    kwargs = generator.generation_kwargs(CONFIG)

    kwargs.update({
        "return_dict_in_generate": True,
        "output_scores": True,
        "output_logits": True,
    })

    generator.set_seed(CONFIG.seed)

    with torch.inference_mode():

        output = generator.model.generate(
            **inputs,
            **kwargs,
        )

    torch.cuda.synchronize()

    sequence = output.sequences[0].cpu().tolist()

    assert sequence[:len(input_ids)] == input_ids

    generated = sequence[len(input_ids):]

    assert len(output.scores) == len(generated)
    assert len(output.logits) == len(generated)

    result = {
        "generated_token_ids": generated,

        "historical_output_match": (
            generated == reference["generated_token_ids"]
        ),

        "input_tokens": len(input_ids),

        "input_token_ids_sha256":
            token_hash(input_ids),

        "scores": [
            value[0].detach().float().cpu()
            for value in output.scores
        ],

        "logits": [
            value[0].detach().float().cpu()
            for value in output.logits
        ],
    }

    del output
    del inputs

    return result


def describe_scores(values, tokenizer, competing):

    top_values, top_ids = torch.topk(values, 5)

    candidates = []

    for token, score in zip(
        top_ids.tolist(),
        top_values.tolist(),
    ):

        candidates.append({
            "token_id": token,
            "token": tokenizer.decode(
                [token],
                skip_special_tokens=False,
            ),
            "score": score,
        })

    return {
        "argmax_token_id": int(values.argmax().item()),

        "top_two_margin": float(
            top_values[0] - top_values[1]
        ),

        "top_five": candidates,

        "competing_token_scores": {
            str(token): float(values[token].item())
            for token in competing
        },
    }


def compare_vectors(ar, sd):

    finite = torch.isfinite(ar) & torch.isfinite(sd)

    assert finite.any()

    difference = (
        ar[finite] - sd[finite]
    ).abs()

    return {
        "max_absolute_difference":
            float(difference.max().item()),

        "mean_absolute_difference":
            float(difference.mean().item()),

        "compared_finite_entries":
            int(finite.sum().item()),

        "finite_mask_match":
            bool(torch.equal(
                torch.isfinite(ar),
                torch.isfinite(sd),
            )),

        "argmax_match": (
            int(ar.argmax().item())
            == int(sd.argmax().item())
        ),
    }


def compare_position(ar, sd, position, tokenizer):

    ar_token = ar["generated_token_ids"][position]

    sd_token = sd["generated_token_ids"][position]

    assert ar["generated_token_ids"][:position] == (
        sd["generated_token_ids"][:position]
    )

    competing = sorted({ar_token, sd_token})

    result = {
        "position": position,

        "common_generated_prefix":
            ar["generated_token_ids"][:position],

        "ar_emitted_token": ar_token,
        "sd_emitted_token": sd_token,
    }

    for field in ["logits", "scores"]:

        a = ar[field][position]
        s = sd[field][position]

        result[field] = {
            "autoregressive": describe_scores(
                a, tokenizer, competing
            ),

            "speculative": describe_scores(
                s, tokenizer, competing
            ),

            "difference": compare_vectors(a, s),
        }

    result["ar_emitted_matches_processed_argmax"] = (
        ar_token
        == result["scores"]["autoregressive"][
            "argmax_token_id"
        ]
    )

    result["sd_emitted_matches_processed_argmax"] = (
        sd_token
        == result["scores"]["speculative"][
            "argmax_token_id"
        ]
    )

    return result


def main():

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()
    assert transformers.__version__ == "4.51.3"

    references = load_references()

    records = {
        record.prompt_id: record
        for record in load_frozen_evaluation_dataset(
            "humaneval"
        )
    }

    print("===== MODEL LOADING =====")

    sd = SpeculativeGenerator.from_pretrained(
        device=DEVICE,
        attn_implementation="sdpa",
        gamma=4,
    )

    ar = AutoregressiveGenerator(
        model=sd.model,
        tokenizer=sd.tokenizer,
        device=DEVICE,
    )

    assert next(
        sd.model.parameters()
    ).dtype == torch.bfloat16

    assert next(
        sd.draft_model.parameters()
    ).dtype == torch.bfloat16

    warmup = GenerationConfig(
        max_new_tokens=8,
        do_sample=False,
        seed=42,
    )

    for generator in [ar, sd]:

        generator.warmup(
            prompt="The future of artificial intelligence is",
            config=warmup,
            iterations=2,
        )

    artifact = {
        "experiment_id": "E24c",

        "experiment_type":
            "first_divergence_target_score_diagnostic",

        "timestamp_utc":
            datetime.now(timezone.utc).isoformat(),

        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),

        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
        ).strip(),

        "runner_sha256": sha256_file(Path(__file__)),

        "hardware": {
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name(0),
        },

        "precision": "bfloat16",
        "attention_implementation": "sdpa",
        "gamma": 4,
        "generation_config": CONFIG.to_dict(),

        "original_artifact_sha256": sha256_file(ORIGINAL),
        "repeat_artifact_sha256": sha256_file(REPEAT),

        "results": [],
    }

    for prompt_id, label in CASES:

        print(f"\n===== {prompt_id} | {label} =====")

        record = records[prompt_id]
        reference = references[prompt_id]

        a = collect_scores(
            ar,
            record,
            reference["autoregressive"],
        )

        s = collect_scores(
            sd,
            record,
            reference["speculative"],
        )

        assert a["input_token_ids_sha256"] == (
            s["input_token_ids_sha256"]
        )

        assert a["input_token_ids_sha256"] == (
            reference["input_token_ids_sha256"]
        )

        print(
            "AR historical output match:",
            a["historical_output_match"],
        )

        print(
            "SD historical output match:",
            s["historical_output_match"],
        )

        row = {
            "prompt_id": prompt_id,
            "case": label,
            "input_tokens": record.input_tokens,

            "ar_generated_token_ids":
                a["generated_token_ids"],

            "sd_generated_token_ids":
                s["generated_token_ids"],

            "ar_historical_output_match":
                a["historical_output_match"],

            "sd_historical_output_match":
                s["historical_output_match"],

            "positions": [],
        }

        valid = (
            a["historical_output_match"]
            and s["historical_output_match"]
        )

        if valid:

            mismatch = reference[
                "comparison"
            ]["first_mismatch"]

            positions = (
                list(range(mismatch + 1))
                if mismatch is not None
                else [0, 1]
            )

            for position in positions:

                comparison = compare_position(
                    a, s, position, sd.tokenizer
                )

                row["positions"].append(comparison)

                print(json.dumps(
                    comparison,
                    indent=2,
                    ensure_ascii=False,
                ))

        else:

            print(
                "WARNING: diagnostic generation changed "
                "historical output. Score comparisons skipped."
            )

        artifact["results"].append(row)

    directory = Path("results/diagnostics")
    directory.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = directory / (
        f"first_divergence_{stamp}.json"
    )

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            artifact,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")

    print("\n===== FINAL RESULT =====")
    print("Diagnostic prompts:", len(artifact["results"]))
    print("Artifact:", path)
    print("Artifact SHA256:", sha256_file(path))
    print("Primary performance measurement: NO")


if __name__ == "__main__":
    main()
