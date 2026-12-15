"""Reusable model loading utilities for speculative decoding."""

from typing import Any

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.config import load_model_config


DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(dtype: str) -> torch.dtype:
    """Convert a configuration string to a PyTorch dtype."""

    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype}")

    return DTYPE_MAP[dtype]


def get_model_kwargs(
    role: str,
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
    dtype_override: str | None = None,
) -> dict[str, Any]:
    """Build reproducible model-loading arguments."""

    if role not in ("target", "draft"):
        raise ValueError(f"Unknown model role: {role}")

    config = load_model_config()
    entry = config[role]
    loading = config["loading"]

    return {
        "revision": entry["revision"],
        "torch_dtype": resolve_dtype(
            entry["dtype"]
            if dtype_override is None
            else dtype_override
        ),
        "device_map": {"": device},
        "local_files_only": True,
        "trust_remote_code": loading["trust_remote_code"],
        "use_safetensors": loading["use_safetensors"],
        "low_cpu_mem_usage": loading["low_cpu_mem_usage"],
        "attn_implementation": attn_implementation,
    }


def load_tokenizer():
    """Load the shared tokenizer from the target checkpoint."""

    config = load_model_config()

    role = config["tokenizer"]["source"]
    entry = config[role]

    tokenizer = AutoTokenizer.from_pretrained(
        entry["model_id"],
        revision=entry["revision"],
        use_fast=config["tokenizer"]["use_fast"],
        local_files_only=True,
        trust_remote_code=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    return tokenizer


def load_model(
    role: str,
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
    dtype_override: str | None = None,
):
    """Load a pinned causal language model for inference."""

    kwargs = get_model_kwargs(
        role=role,
        device=device,
        attn_implementation=attn_implementation,
        dtype_override=dtype_override,
    )

    config = load_model_config()
    entry = config[role]

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. "
                "An active GPU allocation is required."
            )

    model = AutoModelForCausalLM.from_pretrained(
        entry["model_id"],
        **kwargs,
    )

    model.eval()

    return model


def load_model_pair(
    device: str = "cuda:0",
    attn_implementation: str = "sdpa",
    target_dtype_override: str | None = None,
    draft_dtype_override: str | None = None,
):
    """Load target, draft, and shared tokenizer."""

    tokenizer = load_tokenizer()

    target = load_model(
        role="target",
        device=device,
        attn_implementation=attn_implementation,
        dtype_override=target_dtype_override,
    )

    draft = load_model(
        role="draft",
        device=device,
        attn_implementation=attn_implementation,
        dtype_override=draft_dtype_override,
    )

    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError(
            "Target and draft vocabulary sizes differ."
        )

    if len(tokenizer) != target.config.vocab_size:
        raise ValueError(
            "Tokenizer and model vocabulary sizes differ."
        )

    return target, draft, tokenizer
