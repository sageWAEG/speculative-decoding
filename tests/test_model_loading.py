"""CPU-only tests for model configuration and loading utilities."""

import pytest
import torch

from src.config import (
    PROJECT_ROOT,
    load_yaml,
    load_model_config,
    load_environment_config,
)

from src.model_loader import (
    resolve_dtype,
    get_model_kwargs,
    load_tokenizer,
    load_model,
)


@pytest.fixture(scope="module")
def model_config():
    return load_model_config()


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


# ----------------------------------------
# Configuration tests
# ----------------------------------------

def test_project_root():
    assert PROJECT_ROOT.is_dir()
    assert (PROJECT_ROOT / "configs").is_dir()


def test_model_config_exists():
    assert (PROJECT_ROOT / "configs/models.yaml").is_file()


def test_environment_config_exists():
    assert (PROJECT_ROOT / "configs/environment.yaml").is_file()


def test_missing_config_file():
    with pytest.raises(FileNotFoundError):
        load_yaml("configs/nonexistent.yaml")


def test_target_model_config(model_config):
    target = model_config["target"]

    assert target["model_id"] == "meta-llama/Llama-3.1-8B"
    assert len(target["revision"]) == 40
    assert target["dtype"] == "bfloat16"


def test_draft_model_config(model_config):
    draft = model_config["draft"]

    assert draft["model_id"] == "meta-llama/Llama-3.2-1B"
    assert len(draft["revision"]) == 40
    assert draft["dtype"] == "bfloat16"


def test_configuration_consistency(model_config):
    environment = load_environment_config()

    assert (
        model_config["target"]["model_id"]
        == environment["research"]["target_model"]
    )

    assert (
        model_config["draft"]["model_id"]
        == environment["research"]["draft_model"]
    )


def test_experimental_config():
    research = load_environment_config()["research"]

    assert research["gpu_hour_budget"] == 200
    assert research["inference_batch_size"] == 1
    assert research["primary_gamma"] == 4
    assert research["gamma_sweep"] == [1, 2, 4, 6, 8]


# ----------------------------------------
# Precision tests
# ----------------------------------------

@pytest.mark.parametrize(
    "name,expected",
    [
        ("float32", torch.float32),
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_resolve_dtype(name, expected):
    assert resolve_dtype(name) == expected


def test_invalid_dtype():
    with pytest.raises(ValueError):
        resolve_dtype("invalid_dtype")


# ----------------------------------------
# Model-loading argument tests
# ----------------------------------------

@pytest.mark.parametrize("role", ["target", "draft"])
def test_model_loading_kwargs(role, model_config):
    kwargs = get_model_kwargs(role)

    assert kwargs["revision"] == model_config[role]["revision"]
    assert kwargs["torch_dtype"] == torch.bfloat16
    assert kwargs["device_map"] == {"": "cuda:0"}
    assert kwargs["local_files_only"] is True
    assert kwargs["trust_remote_code"] is False
    assert kwargs["use_safetensors"] is True
    assert kwargs["low_cpu_mem_usage"] is True
    assert kwargs["attn_implementation"] == "sdpa"


def test_invalid_model_role():
    with pytest.raises(ValueError):
        get_model_kwargs("unknown")


def test_custom_device():
    kwargs = get_model_kwargs("target", device="cpu")

    assert kwargs["device_map"] == {"": "cpu"}


def test_custom_attention_backend():
    kwargs = get_model_kwargs(
        "target",
        attn_implementation="eager",
    )

    assert kwargs["attn_implementation"] == "eager"


def test_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        load_model("target", device="cuda:0")


# ----------------------------------------
# Tokenizer tests
# ----------------------------------------

def test_tokenizer_vocabulary(tokenizer):
    assert tokenizer.vocab_size == 128000
    assert len(tokenizer) == 128256


def test_tokenizer_special_tokens(tokenizer):
    assert tokenizer.bos_token_id == 128000
    assert tokenizer.eos_token_id == 128001
    assert tokenizer.pad_token_id == 128001


def test_tokenizer_padding_side(tokenizer):
    assert tokenizer.padding_side == "left"


def test_tokenization(tokenizer):
    prompt = "The future of artificial intelligence is"

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
    )

    assert encoded["input_ids"].shape == (1, 7)

    assert encoded["input_ids"].tolist() == [
        [128000, 791, 3938, 315, 21075, 11478, 374]
    ]

    assert encoded["attention_mask"].shape == (1, 7)


def test_tokenizer_round_trip(tokenizer):
    prompt = "The future of artificial intelligence is"

    ids = tokenizer.encode(prompt)

    decoded = tokenizer.decode(
        ids,
        skip_special_tokens=True,
    )

    assert decoded == prompt
