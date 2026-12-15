"""Merge the selected E14b hybrid LoRA adapter into a standalone FP16 draft."""

import json
import subprocess
import time

from pathlib import Path

import torch

from peft import PeftModel

from src.config import (
    PROJECT_ROOT,
    load_model_config,
)

from src.model_loader import (
    load_model,
    load_tokenizer,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
)


ROOT = PROJECT_ROOT

TRAINING_DIR = (
    ROOT / "checkpoints/distillation/student_hybrid_5k"
)

TRAINING_SUMMARY = (
    ROOT / "results/distillation/hybrid/student_training_summary.json"
)

OUTPUT = (
    ROOT / "checkpoints/distillation/student_hybrid_merged_fp16"
)

RESULT = (
    ROOT / "results/distillation/hybrid/student_merge_summary.json"
)

EXPECTED_TRAINING_SUMMARY_SHA = (
    "568b4eeda8c1fe1da9b5ec8235d3642088c494b2dd68537fe04815ebae689fd4"
)

EXPECTED_PARAMETERS = 1235814400


def main():

    start = time.perf_counter()

    assert (
        file_sha256(TRAINING_SUMMARY)
        == EXPECTED_TRAINING_SUMMARY_SHA
    )

    training = json.loads(
        TRAINING_SUMMARY.read_text()
    )

    assert training["status"] == "completed"

    assert training["global_step"] == 312

    assert not OUTPUT.exists(), (
        f"Output already exists: {OUTPUT}"
    )

    assert not RESULT.exists()

    checkpoint = Path(
        training["best_checkpoint"]
    )

    assert checkpoint.name == "checkpoint-150"

    adapter = ROOT / training["best_adapter_path"]

    checkpoint_weights = (
        checkpoint / "adapter_model.safetensors"
    )

    exported_weights = (
        adapter / "adapter_model.safetensors"
    )

    assert checkpoint_weights.exists()

    assert exported_weights.exists()

    checkpoint_sha = file_sha256(
        checkpoint_weights
    )

    exported_sha = file_sha256(
        exported_weights
    )

    print("===== E14b HYBRID MODEL MERGE =====")

    print("Selected checkpoint:", checkpoint)

    print("Best adapter:", adapter)

    print(
        "Adapter file checksums match:",
        checkpoint_sha == exported_sha,
    )

    # Use the explicitly selected checkpoint as the
    # authoritative adapter source.
    # This avoids ambiguity in the final exported adapter.

    model_config = load_model_config()

    assert (
        model_config["draft"]
        == training["signature"]["student"]
    )

    tokenizer = load_tokenizer()

    print("\n===== LOAD ORIGINAL STUDENT =====")

    model = load_model(
        role="draft",
        device="cpu",
        attn_implementation="sdpa",
        dtype_override="float32",
    )

    original_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    assert original_parameters == EXPECTED_PARAMETERS

    assert model.config.vocab_size == len(tokenizer)

    print("Original parameters:", original_parameters)

    print("Merge precision:", next(model.parameters()).dtype)

    print("\n===== LOAD SELECTED LORA ADAPTER =====")

    model = PeftModel.from_pretrained(
        model,
        str(checkpoint),
        is_trainable=False,
        local_files_only=True,
    )

    model.eval()

    print("\n===== MERGE AND UNLOAD =====")

    with torch.no_grad():

        merged = model.merge_and_unload(
            safe_merge=True,
        )

        merged = merged.to(
            dtype=torch.float16
        )

    merged.eval()

    merged.config.use_cache = True

    merged.config.torch_dtype = torch.float16

    merged_parameters = sum(
        p.numel()
        for p in merged.parameters()
    )

    assert merged_parameters == original_parameters

    assert not isinstance(
        merged,
        PeftModel,
    )

    assert not any(
        "lora_" in name
        for name, _ in merged.named_parameters()
    )

    assert all(
        p.dtype == torch.float16
        for p in merged.parameters()
    )

    print("Merged parameters:", merged_parameters)

    print("Inference dtype:", next(merged.parameters()).dtype)

    print("Runtime LoRA parameters: NONE")

    print("\n===== EXPORT STANDALONE MODEL =====")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    merged.save_pretrained(
        str(OUTPUT),
        safe_serialization=True,
        max_shard_size="4GB",
    )

    tokenizer.save_pretrained(
        str(OUTPUT)
    )

    exported_files = {}

    for path in sorted(OUTPUT.iterdir()):

        if path.is_file():

            exported_files[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }

    weight_bytes = sum(
        entry["bytes"]
        for name, entry in exported_files.items()
        if name.endswith(".safetensors")
    )

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()

    summary = {
        "experiment_id": "E14b_merge",

        "status": "completed",

        "training_summary_sha256":
            file_sha256(TRAINING_SUMMARY),

        "training_signature_sha256":
            training["signature_sha256"],

        "student_base_model":
            model_config["draft"],

        "selected_checkpoint":
            str(checkpoint.relative_to(ROOT)),

        "selected_adapter_sha256":
            checkpoint_sha,

        "exported_best_adapter_sha256":
            exported_sha,

        "adapter_file_checksums_match":
            checkpoint_sha == exported_sha,

        "best_recorded_validation_loss":
            training["best_validation_loss"],

        "final_reported_validation_loss":
            training["final_validation_metrics"]["eval_loss"],

        "original_parameters":
            original_parameters,

        "merged_parameters":
            merged_parameters,

        "merge_dtype": "float32",

        "inference_dtype": "float16",

        "merge_method": "peft_merge_and_unload",

        "safe_merge": True,

        "runtime_lora_parameters": False,

        "use_cache": True,

        "model_path":
            str(OUTPUT.relative_to(ROOT)),

        "weight_size_gib":
            weight_bytes / 1024**3,

        "files": exported_files,

        "gpu_execution": False,

        "git_commit": git_commit,

        "runner_sha256":
            file_sha256(Path(__file__)),

        "elapsed_seconds":
            time.perf_counter() - start,
    }

    atomic_write_json(
        RESULT,
        summary,
    )

    print("\n===== MERGE SUMMARY =====")

    print(json.dumps(
        summary,
        indent=2,
    ))

    print("Summary SHA256:", file_sha256(RESULT))

    print("Hybrid distilled draft model export: COMPLETE")


if __name__ == "__main__":
    main()
