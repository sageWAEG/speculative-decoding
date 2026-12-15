"""CPU-only tests for protocol-aware generator construction.

No real model weights are loaded.
No CUDA tensors are allocated.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import src.model_loader as model_loader
import src.primary_inference as primary

from src.inference_protocol import (
    load_inference_protocol,
)


class FakeModel:

    def __init__(
        self,
        dtype=torch.float16,
        device="cuda:0",
        attention="sdpa",
        vocab_size=128256,
        training=False,
    ):

        self._parameters = [
            SimpleNamespace(
                dtype=dtype,
                device=torch.device(device),
            )
        ]

        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            _attn_implementation=attention,
        )

        self.generation_config = SimpleNamespace()

        self.training = training

    def parameters(self):

        return iter(self._parameters)

    def eval(self):

        self.training = False

        return self


class FakeTokenizer:

    vocab_size = 128000

    bos_token_id = 128000

    eos_token_id = 128001

    pad_token_id = 128001

    padding_side = "left"

    def __len__(self):

        return 128256


@pytest.fixture
def protocol():

    return load_inference_protocol()


@pytest.fixture
def mocked_gpu(monkeypatch):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: True,
    )

    monkeypatch.setattr(
        torch.cuda,
        "device_count",
        lambda: 1,
    )

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            name="NVIDIA A100-SXM4-40GB",
            total_memory=40 * 1024**3,
        ),
    )


def test_model_validation_passes(protocol):

    primary.validate_loaded_model(
        FakeModel(),
        "target",
        protocol,
    )


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (
            {"dtype": torch.bfloat16},
            "dtype mismatch",
        ),

        (
            {"device": "cpu"},
            "device mismatch",
        ),

        (
            {"attention": "eager"},
            "attention implementation mismatch",
        ),

        (
            {"training": True},
            "evaluation mode",
        ),
    ],
)
def test_model_validation_rejects_invalid_state(
    protocol,
    kwargs,
    match,
):

    with pytest.raises(
        ValueError,
        match=match,
    ):

        primary.validate_loaded_model(
            FakeModel(**kwargs),
            "target",
            protocol,
        )


def test_empty_model_rejected(protocol):

    model = FakeModel()

    model._parameters = []

    with pytest.raises(
        ValueError,
        match="no parameters",
    ):

        primary.validate_loaded_model(
            model,
            "target",
            protocol,
        )


def test_mixed_parameter_precision_rejected(protocol):

    model = FakeModel()

    model._parameters.append(
        SimpleNamespace(
            dtype=torch.float32,
            device=torch.device("cuda:0"),
        )
    )

    with pytest.raises(
        ValueError,
        match="dtype mismatch",
    ):

        primary.validate_loaded_model(
            model,
            "target",
            protocol,
        )


def test_tokenizer_validation_passes():

    primary.validate_primary_tokenizer(
        FakeTokenizer(),
        FakeModel(),
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("vocab_size", 32000),

        ("bos_token_id", 1),

        ("eos_token_id", 2),

        ("pad_token_id", 0),

        ("padding_side", "right"),
    ],
)
def test_invalid_tokenizer_rejected(
    field,
    value,
):

    tokenizer = FakeTokenizer()

    setattr(tokenizer, field, value)

    with pytest.raises(ValueError):

        primary.validate_primary_tokenizer(
            tokenizer,
            FakeModel(),
        )


def test_tokenizer_model_vocab_mismatch():

    with pytest.raises(
        ValueError,
        match="vocabulary sizes differ",
    ):

        primary.validate_primary_tokenizer(
            FakeTokenizer(),
            FakeModel(vocab_size=32000),
        )


def test_cuda_unavailable_rejected(
    monkeypatch,
    protocol,
):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(
        RuntimeError,
        match="CUDA is unavailable",
    ):

        primary.require_primary_cuda(
            protocol
        )


def test_multiple_visible_gpus_rejected(
    monkeypatch,
    mocked_gpu,
    protocol,
):

    monkeypatch.setattr(
        torch.cuda,
        "device_count",
        lambda: 2,
    )

    with pytest.raises(
        RuntimeError,
        match="exactly one visible GPU",
    ):

        primary.require_primary_cuda(
            protocol
        )


@pytest.mark.parametrize(
    "name,memory_gib",
    [
        ("NVIDIA H100", 80),

        ("NVIDIA A100-SXM4-80GB", 80),

        ("NVIDIA A10", 24),
    ],
)
def test_wrong_hardware_rejected(
    monkeypatch,
    mocked_gpu,
    protocol,
    name,
    memory_gib,
):

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            name=name,
            total_memory=memory_gib * 1024**3,
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="A100 40GB",
    ):

        primary.require_primary_cuda(
            protocol
        )


def test_target_only_factory(
    monkeypatch,
    mocked_gpu,
):

    target = FakeModel()

    tokenizer = FakeTokenizer()

    model_mock = Mock(
        return_value=target
    )

    tokenizer_mock = Mock(
        return_value=tokenizer
    )

    pair_mock = Mock(
        side_effect=AssertionError(
            "Target-only factory must not load draft"
        )
    )

    monkeypatch.setattr(
        primary,
        "load_model",
        model_mock,
    )

    monkeypatch.setattr(
        primary,
        "load_tokenizer",
        tokenizer_mock,
    )

    monkeypatch.setattr(
        primary,
        "load_model_pair",
        pair_mock,
    )

    ar, protocol = (
        primary.load_primary_ar_generator()
    )

    assert ar.model is target

    assert ar.tokenizer is tokenizer

    assert ar.method == "autoregressive"

    assert ar.gamma is None

    assert protocol.target_dtype == "float16"

    model_mock.assert_called_once_with(
        role="target",
        device="cuda:0",
        attn_implementation="sdpa",
        dtype_override="float16",
    )

    tokenizer_mock.assert_called_once_with()

    pair_mock.assert_not_called()


@pytest.mark.parametrize(
    "gamma",
    [None, 1, 2, 4, 6, 8],
)
def test_paired_factory(
    monkeypatch,
    mocked_gpu,
    gamma,
):

    target = FakeModel()

    draft = FakeModel()

    tokenizer = FakeTokenizer()

    pair_mock = Mock(
        return_value=(
            target,
            draft,
            tokenizer,
        )
    )

    monkeypatch.setattr(
        primary,
        "load_model_pair",
        pair_mock,
    )

    ar, sd, protocol = (
        primary.load_primary_paired_generators(
            gamma=gamma
        )
    )

    expected_gamma = (
        protocol.primary_gamma
        if gamma is None
        else gamma
    )

    assert ar.model is target

    assert sd.model is target

    assert ar.model is sd.model

    assert sd.draft_model is draft

    assert ar.tokenizer is sd.tokenizer

    assert ar.tokenizer is tokenizer

    assert ar.gamma is None

    assert sd.gamma == expected_gamma

    assert (
        draft.generation_config.num_assistant_tokens
        == expected_gamma
    )

    assert (
        draft.generation_config.num_assistant_tokens_schedule
        == "constant"
    )

    assert (
        draft.generation_config.assistant_confidence_threshold
        == 0.0
    )

    pair_mock.assert_called_once_with(
        device="cuda:0",
        attn_implementation="sdpa",
        target_dtype_override="float16",
        draft_dtype_override="float16",
    )


@pytest.mark.parametrize(
    "gamma",
    [0, -1, 3, 5, 9, True, 4.0, "4"],
)
def test_invalid_gamma_rejected_before_loading(
    monkeypatch,
    gamma,
):

    pair_mock = Mock()

    monkeypatch.setattr(
        primary,
        "load_model_pair",
        pair_mock,
    )

    with pytest.raises(
        ValueError,
        match="Unsupported primary experiment gamma",
    ):

        primary.load_primary_paired_generators(
            gamma=gamma
        )

    pair_mock.assert_not_called()


def test_same_target_and_draft_rejected(
    monkeypatch,
    mocked_gpu,
):

    target = FakeModel()

    monkeypatch.setattr(
        primary,
        "load_model_pair",
        lambda **kwargs: (
            target,
            target,
            FakeTokenizer(),
        ),
    )

    with pytest.raises(
        ValueError,
        match="distinct models",
    ):

        primary.load_primary_paired_generators()


def test_factory_fails_before_loading_without_cuda(
    monkeypatch,
):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    model_mock = Mock()

    tokenizer_mock = Mock()

    monkeypatch.setattr(
        primary,
        "load_model",
        model_mock,
    )

    monkeypatch.setattr(
        primary,
        "load_tokenizer",
        tokenizer_mock,
    )

    with pytest.raises(
        RuntimeError,
        match="CUDA is unavailable",
    ):

        primary.load_primary_ar_generator()

    model_mock.assert_not_called()

    tokenizer_mock.assert_not_called()


@pytest.mark.parametrize(
    "role,dtype_override,expected_dtype",
    [
        ("target", None, torch.bfloat16),

        ("target", "float16", torch.float16),

        ("draft", None, torch.bfloat16),

        ("draft", "float16", torch.float16),
    ],
)
def test_model_loading_forwards_dtype(
    monkeypatch,
    role,
    dtype_override,
    expected_dtype,
):

    model = FakeModel(
        dtype=expected_dtype,
        device="cpu",
    )

    pretrained_mock = Mock(
        return_value=model
    )

    monkeypatch.setattr(
        model_loader.AutoModelForCausalLM,
        "from_pretrained",
        pretrained_mock,
    )

    result = model_loader.load_model(
        role=role,
        device="cpu",
        dtype_override=dtype_override,
    )

    assert result is model

    assert result.training is False

    kwargs = pretrained_mock.call_args.kwargs

    assert kwargs["torch_dtype"] == expected_dtype

    assert kwargs["local_files_only"] is True

    assert kwargs["device_map"] == {"": "cpu"}


def test_model_pair_forwards_both_precision_overrides(
    monkeypatch,
):

    target = FakeModel()

    draft = FakeModel()

    tokenizer = FakeTokenizer()

    model_mock = Mock(
        side_effect=[target, draft]
    )

    monkeypatch.setattr(
        model_loader,
        "load_model",
        model_mock,
    )

    monkeypatch.setattr(
        model_loader,
        "load_tokenizer",
        lambda: tokenizer,
    )

    result = model_loader.load_model_pair(
        target_dtype_override="float16",
        draft_dtype_override="float16",
    )

    assert result == (
        target,
        draft,
        tokenizer,
    )

    calls = model_mock.call_args_list

    assert len(calls) == 2

    assert calls[0].kwargs["role"] == "target"

    assert calls[1].kwargs["role"] == "draft"

    assert calls[0].kwargs["dtype_override"] == "float16"

    assert calls[1].kwargs["dtype_override"] == "float16"
