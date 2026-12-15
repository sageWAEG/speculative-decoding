"""CPU-only validation of the primary inference protocol."""

import json

import pytest
import torch
import yaml

from src.inference_protocol import (
    PROTOCOL_PATH,
    load_inference_protocol,
)

from src.model_loader import get_model_kwargs


@pytest.fixture
def protocol():
    return load_inference_protocol()


def test_primary_protocol_identity(protocol):

    assert protocol.version == 2

    assert protocol.name == "primary_fp16_inference"


def test_primary_model_precision(protocol):

    assert protocol.target_dtype == "float16"

    assert protocol.draft_dtype == "float16"


def test_primary_execution_configuration(protocol):

    assert protocol.device == "cuda:0"

    assert protocol.batch_size == 1

    assert protocol.attention_implementation == "sdpa"

    assert protocol.timing_repetitions == 3

    assert protocol.both_models_resident_during_paired_timing


def test_primary_generation_configuration(protocol):

    config = protocol.generation

    assert config.max_new_tokens == 64

    assert config.do_sample is False

    assert config.temperature == 1.0

    assert config.top_p == 1.0

    assert config.use_cache is True

    assert config.seed == 42


def test_primary_gamma_configuration(protocol):

    assert protocol.primary_gamma == 4

    assert protocol.sensitivity_gammas == (
        1, 2, 4, 6, 8
    )


def test_primary_workload_configuration(protocol):

    assert protocol.total_prompts == 300

    assert protocol.diagnostic_prompts == 9

    assert protocol.previously_unused_prompts == 291

    assert (
        protocol.diagnostic_prompts
        + protocol.previously_unused_prompts
        == protocol.total_prompts
    )


def test_protocol_serialization(protocol):

    result = protocol.to_dict()

    decoded = json.loads(
        json.dumps(result)
    )

    assert decoded == result

    assert result["source_sha256"] == (
        "d4f4a01ec9e8281343073f2053f39a280"
        "142e90c98b6d99efc871b086b8afa76"
    )


@pytest.mark.parametrize(
    "role",
    ["target", "draft"],
)
def test_dtype_for_role(protocol, role):

    assert protocol.dtype_for(role) == "float16"


def test_invalid_protocol_role(protocol):

    with pytest.raises(
        ValueError,
        match="Unknown model role",
    ):

        protocol.dtype_for("unknown")


@pytest.mark.parametrize(
    "role",
    ["target", "draft"],
)
def test_historical_dtype_preserved(role):

    assert (
        get_model_kwargs(role)["torch_dtype"]
        == torch.bfloat16
    )


@pytest.mark.parametrize(
    "role",
    ["target", "draft"],
)
def test_explicit_fp16_override(role, protocol):

    historical = get_model_kwargs(role)

    primary = get_model_kwargs(
        role=role,
        device=protocol.device,
        attn_implementation=(
            protocol.attention_implementation
        ),
        dtype_override=protocol.dtype_for(role),
    )

    assert primary["torch_dtype"] == torch.float16

    assert historical["torch_dtype"] == torch.bfloat16

    assert {
        key
        for key in historical
        if historical[key] != primary[key]
    } == {"torch_dtype"}


def test_none_dtype_override_preserves_default():

    assert (
        get_model_kwargs("target")
        == get_model_kwargs(
            "target",
            dtype_override=None,
        )
    )


def test_invalid_dtype_override():

    with pytest.raises(
        ValueError,
        match="Unsupported dtype",
    ):

        get_model_kwargs(
            "target",
            dtype_override="invalid",
        )


@pytest.mark.parametrize(
    "keys,value",
    [
        (("protocol_version",), 1),

        (("protocol_version",), True),

        (("protocol_name",), "unknown"),

        (
            ("models", "target", "inference_dtype"),
            "bfloat16",
        ),

        (
            ("models", "draft", "inference_dtype"),
            "bfloat16",
        ),

        (
            ("models", "preserve_checkpoint_revisions"),
            False,
        ),

        (
            ("models", "preserve_tokenizer_configuration"),
            False,
        ),

        (("execution", "batch_size"), 2),

        (("execution", "batch_size"), True),

        (("execution", "device"), "cpu"),

        (
            ("execution", "attention_implementation"),
            "eager",
        ),

        (("execution", "timing_repetitions"), 1),

        (("speculative", "primary_gamma"), 8),

        (
            ("speculative", "sensitivity_gammas"),
            [1, 4, 8],
        ),

        (
            ("speculative", "candidate_schedule"),
            "heuristic",
        ),

        (
            ("speculative", "assistant_confidence_threshold"),
            0.3,
        ),

        (("generation", "do_sample"), True),

        (("generation", "max_new_tokens"), 128),

        (("generation", "use_cache"), False),

        (("generation", "seed"), 123),

        (
            ("correctness", "primary_reference_precision"),
            "bfloat16",
        ),

        (
            ("correctness", "benchmark_resampling_allowed"),
            True,
        ),

        (
            (
                "correctness",
                "exclude_mismatches_from_raw_reporting",
            ),
            True,
        ),

        (("evaluation", "total_prompts"), 299),

        (
            ("evaluation", "diagnostic_subset", "count"),
            10,
        ),

        (
            ("evaluation", "previously_unused_subset", "count"),
            290,
        ),

        (
            ("evaluation", "dataset_manifest_sha256"),
            "0" * 64,
        ),
    ],
)
def test_invalid_protocol_settings(
    tmp_path,
    keys,
    value,
):

    config = yaml.safe_load(
        PROTOCOL_PATH.read_text()
    )

    current = config

    for key in keys[:-1]:

        current = current[key]

    current[keys[-1]] = value

    path = tmp_path / "invalid_protocol.yaml"

    path.write_text(
        yaml.safe_dump(config)
    )

    with pytest.raises(ValueError):

        load_inference_protocol(path)


def test_missing_protocol_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_inference_protocol(
            tmp_path / "missing.yaml"
        )


def test_unexpected_generation_field(tmp_path):

    config = yaml.safe_load(
        PROTOCOL_PATH.read_text()
    )

    config["generation"]["unknown_field"] = True

    path = tmp_path / "invalid_protocol.yaml"

    path.write_text(
        yaml.safe_dump(config)
    )

    with pytest.raises(
        ValueError,
        match="Unexpected generation",
    ):

        load_inference_protocol(path)
