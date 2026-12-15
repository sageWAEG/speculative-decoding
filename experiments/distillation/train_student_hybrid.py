"""E14b: Hybrid hard-target and soft-logit distillation."""

import argparse
import json
import os
import socket
import subprocess
import time

from pathlib import Path

import torch
import transformers
import peft

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)

from transformers import (
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed,
)

from transformers.trainer_utils import get_last_checkpoint

from src.config import (
    PROJECT_ROOT,
    load_model_config,
)

from src.model_loader import (
    load_model,
    load_tokenizer,
)

from src.distillation_dataset import (
    DistillationDataset,
    DistillationCollator,
)

from src.hybrid_distillation import (
    HybridDistillationTrainer,
)

from src.reference_store import (
    atomic_write_json,
    file_sha256,
    json_sha256,
)


ROOT = PROJECT_ROOT

OUTPUT = (
    ROOT / "checkpoints/distillation/student_hybrid_5k"
)

RESULTS = ROOT / "results/distillation/hybrid"

SEED = 42

TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 8

EPOCHS = 2

LEARNING_RATE = 2e-4

HARD_WEIGHT = 0.5
TEMPERATURE = 1.0
TOKEN_CHUNK_SIZE = 32

LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


class EpochEndCheckpoint(TrainerCallback):

    """Also evaluate and save at the end of each epoch."""

    def on_epoch_end(
        self,
        args,
        state,
        control,
        **kwargs,
    ):

        control.should_evaluate = True
        control.should_save = True

        return control


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    assert not git_output(
        "status",
        "--porcelain",
    ), "Git working tree must be clean."

    assert torch.cuda.is_available()

    assert torch.cuda.device_count() == 1

    gpu = torch.cuda.get_device_properties(0)

    assert "A100" in gpu.name

    assert torch.cuda.is_bf16_supported()

    set_seed(SEED)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = time.perf_counter()

    print("===== E14b HYBRID STUDENT DISTILLATION =====")

    print("GPU:", gpu.name)

    print("GPU memory GiB:",
          gpu.total_memory / 1024**3)

    print("PyTorch:", torch.__version__)

    print("Transformers:", transformers.__version__)

    print("PEFT:", peft.__version__)

    train_dataset = DistillationDataset("train")

    validation_dataset = DistillationDataset(
        "validation"
    )

    assert not (
        train_dataset.prompt_ids
        & validation_dataset.prompt_ids
    )

    print("\n===== TRAIN DATASET =====")

    print(json.dumps(
        train_dataset.summary(),
        indent=2,
    ))

    print("\n===== VALIDATION DATASET =====")

    print(json.dumps(
        validation_dataset.summary(),
        indent=2,
    ))

    model_config = load_model_config()

    tokenizer = load_tokenizer()

    collator = DistillationCollator(
        pad_token_id=tokenizer.pad_token_id,
        pad_to_multiple_of=8,
    )

    signature = {
        "experiment_id": "E14b",

        "student": model_config["draft"],

        "teacher": model_config["target"],

        "training_dtype": "bfloat16",

        "attention_implementation": "sdpa",

        "teacher_dtype": "bfloat16",

        "distillation_objective": {
            "type": "hybrid_ce_forward_kl",
            "hard_weight": HARD_WEIGHT,
            "soft_weight": 1.0 - HARD_WEIGHT,
            "temperature": TEMPERATURE,
            "token_chunk_size": TOKEN_CHUNK_SIZE,
            "full_vocabulary": True,
            "teacher_frozen": True,
            "response_only": True,
            "teacher_logits_cached": False,
        },

        "train_response_sha256":
            file_sha256(
                train_dataset.response_path
            ),

        "validation_response_sha256":
            file_sha256(
                validation_dataset.response_path
            ),

        "train_examples": len(train_dataset),

        "validation_examples":
            len(validation_dataset),

        "training_configuration": {
            "epochs": EPOCHS,
            "seed": SEED,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eval_batch_size": EVAL_BATCH_SIZE,

            "gradient_accumulation_steps":
                GRADIENT_ACCUMULATION,

            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.01,
            "warmup_ratio": 0.03,
            "lr_scheduler_type": "cosine",
            "max_grad_norm": 1.0,
            "optim": "adamw_torch",
            "group_by_length": True,
            "gradient_checkpointing": True,
            "eval_steps": 50,
            "save_steps": 50,
            "logging_steps": 5,
            "label_ignore_index": -100,
        },

        "lora_configuration": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "bias": "none",
            "target_modules": LORA_TARGETS,
        },

        "software": {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },

        "source_sha256": {
            name: file_sha256(ROOT / name)

            for name in [
                "experiments/distillation/train_student_hybrid.py",
                "src/hybrid_distillation.py",
                "src/distillation_dataset.py",
                "src/model_loader.py",
                "src/config.py",
            ]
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

    print("Training signature:", signature_hash)

    checkpoint = get_last_checkpoint(
        str(OUTPUT)
    )

    if checkpoint and not args.resume:

        raise RuntimeError(
            "Existing training checkpoint found. "
            "Use --resume to continue."
        )

    if args.resume and checkpoint is None:

        raise RuntimeError(
            "No existing training checkpoint found."
        )

    if (RESULTS / "student_training_summary.json").exists():

        raise RuntimeError(
            "Completed training summary already exists."
        )

    print("\n===== LOAD STUDENT =====")

    model = load_model(
        role="draft",
        device="cuda:0",
        attn_implementation="sdpa",
        dtype_override="bfloat16",
    )

    model.config.use_cache = False

    assert model.config.vocab_size == len(tokenizer)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=LORA_TARGETS,
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.train()

    model.print_trainable_parameters()

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert trainable_parameters > 0

    assert trainable_parameters < total_parameters

    print("Trainable parameters:",
          trainable_parameters)

    print("Total parameters:",
          total_parameters)

    training_args = TrainingArguments(

        output_dir=str(OUTPUT),

        num_train_epochs=EPOCHS,

        per_device_train_batch_size=
            TRAIN_BATCH_SIZE,

        per_device_eval_batch_size=
            EVAL_BATCH_SIZE,

        gradient_accumulation_steps=
            GRADIENT_ACCUMULATION,

        learning_rate=LEARNING_RATE,

        weight_decay=0.01,

        optim="adamw_torch",

        lr_scheduler_type="cosine",

        warmup_ratio=0.03,

        max_grad_norm=1.0,

        bf16=True,

        fp16=False,

        tf32=True,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False,
        },

        group_by_length=True,

        eval_strategy="steps",

        eval_steps=50,

        save_strategy="steps",

        save_steps=50,

        save_total_limit=3,

        logging_strategy="steps",

        logging_steps=5,

        logging_first_step=True,

        logging_nan_inf_filter=False,

        load_best_model_at_end=True,

        metric_for_best_model="eval_loss",

        greater_is_better=False,

        prediction_loss_only=True,

        label_names=["labels"],

        remove_unused_columns=False,

        dataloader_num_workers=0,

        dataloader_pin_memory=True,

        dataloader_drop_last=False,

        seed=SEED,

        data_seed=SEED,

        report_to="none",

        save_safetensors=True,
    )

    print("\\n===== LOAD FROZEN TEACHER =====")

    teacher = load_model(
        role="target",
        device="cuda:0",
        attn_implementation="sdpa",
        dtype_override="bfloat16",
    )

    teacher.eval()

    teacher.requires_grad_(False)

    teacher.config.use_cache = False

    assert teacher.config.vocab_size == len(tokenizer)

    assert not any(
        p.requires_grad
        for p in teacher.parameters()
    )

    print(
        "Teacher parameters:",
        sum(p.numel() for p in teacher.parameters()),
    )

    print("Teacher gradients: DISABLED")

    trainer = HybridDistillationTrainer(
        teacher=teacher,
        hard_weight=HARD_WEIGHT,
        temperature=TEMPERATURE,
        token_chunk_size=TOKEN_CHUNK_SIZE,

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        data_collator=collator,

        processing_class=tokenizer,

        callbacks=[EpochEndCheckpoint()],
    )

    print("\n===== BEGIN TRAINING =====")

    print("Resume checkpoint:", checkpoint)

    torch.cuda.reset_peak_memory_stats()

    train_start = time.perf_counter()

    train_result = trainer.train(
        resume_from_checkpoint=(
            checkpoint if args.resume else None
        )
    )

    torch.cuda.synchronize()

    train_seconds = (
        time.perf_counter() - train_start
    )

    print("\n===== BEST CHECKPOINT =====")

    print(
        trainer.state.best_model_checkpoint
    )

    print(
        "Best validation loss:",
        trainer.state.best_metric,
    )

    assert (
        trainer.state.best_model_checkpoint
        is not None
    )

    best_adapter = OUTPUT / "best_adapter"

    trainer.save_model(
        str(best_adapter)
    )

    tokenizer.save_pretrained(
        str(best_adapter)
    )

    trainer.save_state()

    final_eval = trainer.evaluate()

    history_path = (
        RESULTS / "student_training_history.json"
    )

    atomic_write_json(
        history_path,
        trainer.state.log_history,
    )

    metadata = {
        "experiment_id": "E14b",

        "status": "completed",

        "signature": signature,

        "signature_sha256": signature_hash,

        "execution": {
            "git_commit":
                git_output("rev-parse", "HEAD"),

            "hostname": socket.gethostname(),

            "slurm_job_id":
                os.environ.get("SLURM_JOB_ID"),

            "gpu": gpu.name,
        },

        "trainable_parameters":
            trainable_parameters,

        "total_parameters":
            total_parameters,

        "trainable_fraction":
            trainable_parameters / total_parameters,

        "global_step":
            trainer.state.global_step,

        "completed_epochs":
            trainer.state.epoch,

        "best_checkpoint":
            trainer.state.best_model_checkpoint,

        "best_validation_loss":
            trainer.state.best_metric,

        "final_validation_metrics":
            final_eval,

        "train_metrics":
            train_result.metrics,

        "training_invocation_seconds":
            train_seconds,

        "total_invocation_seconds":
            time.perf_counter() - start,

        "peak_allocated_gib":
            torch.cuda.max_memory_allocated()
            / 1024**3,

        "peak_reserved_gib":
            torch.cuda.max_memory_reserved()
            / 1024**3,

        "best_adapter_path":
            str(best_adapter.relative_to(ROOT)),

        "training_history_sha256":
            file_sha256(history_path),

        "teacher_model_loaded": True,

        "teacher_parameters_trainable": False,

        "validation_loss_type": "hybrid_ce_forward_kl",

        "frozen_evaluation_benchmark_used":
            False,
    }

    summary_path = (
        RESULTS / "student_training_summary.json"
    )

    atomic_write_json(
        summary_path,
        metadata,
    )

    print("\n===== FINAL TRAINING SUMMARY =====")

    print(json.dumps(
        metadata,
        indent=2,
    ))

    print(
        "Summary SHA256:",
        file_sha256(summary_path),
    )

    print("Hybrid LoRA distillation: COMPLETE")


if __name__ == "__main__":
    main()
