"""Tests for shared generation interfaces."""

import json

from dataclasses import replace

import pytest

from src.generation import (
    GenerationConfig,
    GenerationResult,
)


@pytest.fixture
def ar_result():
    return GenerationResult(
        method="autoregressive",
        prompt_id="test_0001",
        prompt="Test prompt",
        input_tokens=3,
        generated_tokens=4,
        generated_token_ids=[100, 200, 300, 400],
        generated_text="Test output",
        wall_time_seconds=0.2,
        cuda_event_seconds=0.19,
        peak_allocated_gib=15.0,
        peak_reserved_gib=15.1,
    )


# Configuration tests

def test_default_configuration():
    config = GenerationConfig()

    assert config.max_new_tokens == 64
    assert config.do_sample is False
    assert config.temperature == 1.0
    assert config.top_p == 1.0
    assert config.use_cache is True
    assert config.seed == 42


def test_sampling_configuration():
    config = GenerationConfig(
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    assert config.do_sample is True
    assert config.temperature == 0.7
    assert config.top_p == 0.9


def test_generate_kwargs():
    config = GenerationConfig(max_new_tokens=32)

    kwargs = config.to_generate_kwargs()

    assert kwargs == {
        "max_new_tokens": 32,
        "do_sample": False,
        "temperature": 1.0,
        "top_p": 1.0,
        "use_cache": True,
    }

    assert "seed" not in kwargs


def test_configuration_serialization():
    config = GenerationConfig()

    restored = json.loads(
        json.dumps(config.to_dict())
    )

    assert restored == config.to_dict()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": 0},
        {"max_new_tokens": -1},
        {"temperature": 0},
        {"temperature": -0.5},
        {"top_p": 0},
        {"top_p": 1.1},
        {"seed": -1},
        {"use_cache": False},
        {"temperature": 0.7},
        {"top_p": 0.9},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        GenerationConfig(**kwargs)


# Generation result tests

def test_latency_calculation(ar_result):
    assert ar_result.latency_ms_per_token == pytest.approx(
        50.0
    )


def test_throughput_calculation(ar_result):
    assert ar_result.throughput_tokens_per_second == (
        pytest.approx(20.0)
    )


def test_result_serialization(ar_result):
    result = json.loads(
        json.dumps(ar_result.to_dict())
    )

    assert result["generated_tokens"] == 4

    assert result["generated_token_ids"] == [
        100, 200, 300, 400
    ]

    assert result["latency_ms_per_token"] == (
        pytest.approx(50.0)
    )

    assert result["throughput_tokens_per_second"] == (
        pytest.approx(20.0)
    )


def test_speculative_result(ar_result):
    sd_result = replace(
        ar_result,
        method="speculative",
        gamma=4,
    )

    assert sd_result.method == "speculative"
    assert sd_result.gamma == 4


def test_cpu_result(ar_result):
    result = replace(
        ar_result,
        cuda_event_seconds=None,
        peak_allocated_gib=None,
        peak_reserved_gib=None,
    )

    assert result.cuda_event_seconds is None
    assert result.peak_allocated_gib is None
    assert result.peak_reserved_gib is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unknown"},
        {"input_tokens": 0},
        {"generated_tokens": 0},
        {"generated_tokens": 3},
        {"wall_time_seconds": 0},
        {"wall_time_seconds": -1},
        {"cuda_event_seconds": -0.1},
        {"gamma": 4},
        {"method": "speculative", "gamma": None},
        {"method": "speculative", "gamma": 0},
    ],
)
def test_invalid_result(ar_result, kwargs):
    with pytest.raises(ValueError):
        replace(ar_result, **kwargs)
