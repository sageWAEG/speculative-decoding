"""Tests for timing and performance measurement utilities."""

import json
import time

from dataclasses import replace

import pytest
import torch

from src.generation import GenerationResult

from src.metrics import (
    TimingResult,
    MemoryStats,
    measure_call,
    get_gpu_memory,
    reset_gpu_peak_memory,
    compare_generation_results,
)


@pytest.fixture
def paired_results():
    ar = GenerationResult(
        method="autoregressive",
        prompt_id="test_0001",
        prompt="Test prompt",
        input_tokens=3,
        generated_tokens=4,
        generated_token_ids=[10, 20, 30, 40],
        generated_text="Test output",
        wall_time_seconds=0.4,
    )

    sd = replace(
        ar,
        method="speculative",
        gamma=4,
        wall_time_seconds=0.2,
    )

    return ar, sd


# Timing tests

def test_cpu_callable_execution():
    output, timing = measure_call(
        lambda: sum(range(100)),
        device="cpu",
    )

    assert output == 4950
    assert timing.wall_time_seconds > 0
    assert timing.cuda_event_seconds is None


def test_cpu_wall_clock_timing():

    def workload():
        time.sleep(0.02)
        return 42

    output, timing = measure_call(
        workload,
        device="cpu",
    )

    assert output == 42
    assert timing.wall_time_seconds >= 0.018


def test_timing_serialization():
    timing = TimingResult(
        wall_time_seconds=0.2,
        cuda_event_seconds=0.19,
    )

    result = json.loads(
        json.dumps(timing.to_dict())
    )

    assert result["wall_time_seconds"] == 0.2
    assert result["cuda_event_seconds"] == 0.19


def test_unsupported_timing_device():
    with pytest.raises(ValueError):
        measure_call(
            lambda: 1,
            device="meta",
        )


def test_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError):
        measure_call(
            lambda: 1,
            device="cuda:0",
        )


# Memory tests

def test_memory_serialization():
    memory = MemoryStats(
        total_gib=40.0,
        free_gib=20.0,
        allocated_gib=18.0,
        reserved_gib=19.0,
        peak_allocated_gib=18.5,
        peak_reserved_gib=19.5,
    )

    result = json.loads(
        json.dumps(memory.to_dict())
    )

    assert result["total_gib"] == 40.0
    assert result["peak_allocated_gib"] == 18.5


@pytest.mark.parametrize(
    "function",
    [
        get_gpu_memory,
        reset_gpu_peak_memory,
    ],
)
def test_cpu_rejected_for_gpu_memory(function):
    with pytest.raises(ValueError):
        function(device="cpu")


@pytest.mark.parametrize(
    "function",
    [
        get_gpu_memory,
        reset_gpu_peak_memory,
    ],
)
def test_unavailable_gpu_memory(
    function,
    monkeypatch,
):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError):
        function(device="cuda:0")


# Comparison tests

def test_performance_comparison(paired_results):
    ar, sd = paired_results

    comparison = compare_generation_results(ar, sd)

    assert comparison["ar_latency_ms_per_token"] == (
        pytest.approx(100.0)
    )

    assert comparison["sd_latency_ms_per_token"] == (
        pytest.approx(50.0)
    )

    assert comparison["speedup"] == pytest.approx(2.0)

    assert comparison["latency_reduction_percent"] == (
        pytest.approx(50.0)
    )


def test_exact_token_equivalence(paired_results):
    ar, sd = paired_results

    comparison = compare_generation_results(ar, sd)

    assert comparison["same_generated_tokens"] is True
    assert comparison["same_generated_text"] is True
    assert comparison["same_output_length"] is True
    assert comparison["first_mismatch"] is None


def test_token_mismatch(paired_results):
    ar, sd = paired_results

    sd = replace(
        sd,
        generated_token_ids=[10, 20, 99, 40],
    )

    comparison = compare_generation_results(ar, sd)

    assert comparison["same_generated_tokens"] is False
    assert comparison["first_mismatch"] == 2


def test_output_length_mismatch(paired_results):
    ar, sd = paired_results

    sd = replace(
        sd,
        generated_tokens=3,
        generated_token_ids=[10, 20, 30],
    )

    comparison = compare_generation_results(ar, sd)

    assert comparison["same_output_length"] is False
    assert comparison["same_generated_tokens"] is False
    assert comparison["first_mismatch"] == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prompt_id": "different_id"},
        {"prompt": "Different prompt"},
        {"input_tokens": 5},
    ],
)
def test_unpaired_results(paired_results, kwargs):
    ar, sd = paired_results

    sd = replace(sd, **kwargs)

    with pytest.raises(ValueError):
        compare_generation_results(ar, sd)


def test_invalid_method_order(paired_results):
    ar, sd = paired_results

    with pytest.raises(ValueError):
        compare_generation_results(sd, ar)


def test_speculative_slowdown(paired_results):
    ar, sd = paired_results

    sd = replace(sd, wall_time_seconds=0.8)

    comparison = compare_generation_results(ar, sd)

    assert comparison["speedup"] == pytest.approx(0.5)

    assert comparison["latency_reduction_percent"] == (
        pytest.approx(-100.0)
    )
