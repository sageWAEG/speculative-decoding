"""Protocol-aware factories for primary FP16 inference.

These factories preserve the historical BF16 defaults
in the original model-loading and generation APIs.

Primary inference explicitly consumes protocol version 2.
"""

from pathlib import Path

import torch

from src.autoregressive import AutoregressiveGenerator
from src.speculative import SpeculativeGenerator

from src.inference_protocol import (
    InferenceProtocol,
    load_inference_protocol,
)

from src.model_loader import (
    load_model,
    load_model_pair,
    load_tokenizer,
    resolve_dtype,
)


def validate_loaded_model(
    model,
    role: str,
    protocol: InferenceProtocol,
) -> None:
    """Verify actual model placement and numerical configuration."""

    expected_dtype = resolve_dtype(
        protocol.dtype_for(role)
    )

    expected_device = torch.device(
        protocol.device
    )

    parameters = list(model.parameters())

    if not parameters:

        raise ValueError(
            f"{role} model has no parameters"
        )

    actual_dtypes = {
        parameter.dtype
        for parameter in parameters
    }

    if actual_dtypes != {expected_dtype}:

        raise ValueError(
            f"{role} parameter dtype mismatch: "
            f"expected {expected_dtype}, "
            f"found {actual_dtypes}"
        )

    actual_devices = {
        parameter.device
        for parameter in parameters
    }

    if actual_devices != {expected_device}:

        raise ValueError(
            f"{role} parameter device mismatch: "
            f"expected {expected_device}, "
            f"found {actual_devices}"
        )

    actual_attention = getattr(
        model.config,
        "_attn_implementation",
        None,
    )

    if actual_attention != (
        protocol.attention_implementation
    ):

        raise ValueError(
            f"{role} attention implementation mismatch: "
            f"expected {protocol.attention_implementation}, "
            f"found {actual_attention}"
        )

    if model.training:

        raise ValueError(
            f"{role} model must be in evaluation mode"
        )


def validate_primary_tokenizer(
    tokenizer,
    target_model,
) -> None:
    """Verify the shared pinned tokenizer contract."""

    if len(tokenizer) != target_model.config.vocab_size:

        raise ValueError(
            "Tokenizer and target vocabulary sizes differ"
        )

    if tokenizer.vocab_size != 128000:

        raise ValueError(
            "Unexpected tokenizer base vocabulary size"
        )

    if len(tokenizer) != 128256:

        raise ValueError(
            "Unexpected complete tokenizer vocabulary size"
        )

    expected_special_tokens = {
        "bos_token_id": 128000,
        "eos_token_id": 128001,
        "pad_token_id": 128001,
    }

    for field, expected in expected_special_tokens.items():

        actual = getattr(tokenizer, field, None)

        if actual != expected:

            raise ValueError(
                f"Tokenizer {field} mismatch: "
                f"expected {expected}, found {actual}"
            )

    if tokenizer.padding_side != "left":

        raise ValueError(
            "Primary tokenizer requires left padding"
        )


def require_primary_cuda(
    protocol: InferenceProtocol,
) -> None:
    """Fail before model loading when CUDA is unavailable."""

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable. "
            "Primary inference requires an active GPU allocation."
        )

    if torch.cuda.device_count() != 1:

        raise RuntimeError(
            "Primary inference requires exactly one visible GPU"
        )

    properties = torch.cuda.get_device_properties(
        torch.device(protocol.device)
    )

    capacity_gib = (
        properties.total_memory / 1024**3
    )

    if (
        "A100" not in properties.name
        or not 38 <= capacity_gib <= 42
    ):

        raise RuntimeError(
            "Primary protocol requires an A100 40GB GPU; "
            f"found {properties.name}, "
            f"{capacity_gib:.2f} GiB"
        )


def load_primary_ar_generator(
    protocol_path: str | Path | None = None,
) -> tuple[
    AutoregressiveGenerator,
    InferenceProtocol,
]:
    """Load only the target model under the primary protocol."""

    protocol = load_inference_protocol(
        protocol_path
    )

    require_primary_cuda(protocol)

    tokenizer = load_tokenizer()

    target = load_model(
        role="target",
        device=protocol.device,
        attn_implementation=(
            protocol.attention_implementation
        ),
        dtype_override=protocol.dtype_for("target"),
    )

    validate_loaded_model(
        target,
        "target",
        protocol,
    )

    validate_primary_tokenizer(
        tokenizer,
        target,
    )

    ar = AutoregressiveGenerator(
        model=target,
        tokenizer=tokenizer,
        device=protocol.device,
    )

    return ar, protocol


def load_primary_paired_generators(
    protocol_path: str | Path | None = None,
    gamma: int | None = None,
) -> tuple[
    AutoregressiveGenerator,
    SpeculativeGenerator,
    InferenceProtocol,
]:
    """Load paired generators sharing one target model."""

    protocol = load_inference_protocol(
        protocol_path
    )

    selected_gamma = (
        protocol.primary_gamma
        if gamma is None
        else gamma
    )

    if (
        type(selected_gamma) is not int
        or selected_gamma not in protocol.sensitivity_gammas
    ):

        raise ValueError(
            f"Unsupported primary experiment gamma: "
            f"{selected_gamma}"
        )

    require_primary_cuda(protocol)

    target, draft, tokenizer = load_model_pair(
        device=protocol.device,
        attn_implementation=(
            protocol.attention_implementation
        ),
        target_dtype_override=(
            protocol.dtype_for("target")
        ),
        draft_dtype_override=(
            protocol.dtype_for("draft")
        ),
    )

    validate_loaded_model(
        target,
        "target",
        protocol,
    )

    validate_loaded_model(
        draft,
        "draft",
        protocol,
    )

    validate_primary_tokenizer(
        tokenizer,
        target,
    )

    if target is draft:

        raise ValueError(
            "Target and draft must be distinct models"
        )

    ar = AutoregressiveGenerator(
        model=target,
        tokenizer=tokenizer,
        device=protocol.device,
    )

    sd = SpeculativeGenerator(
        target_model=target,
        draft_model=draft,
        tokenizer=tokenizer,
        device=protocol.device,
        gamma=selected_gamma,
    )

    if ar.model is not sd.model:

        raise RuntimeError(
            "Paired generators must share one target model"
        )

    if ar.tokenizer is not sd.tokenizer:

        raise RuntimeError(
            "Paired generators must share one tokenizer"
        )

    return ar, sd, protocol
