"""Reusable timing and memory utilities for generation experiments."""

import time

from dataclasses import asdict, dataclass
from typing import Callable, TypeVar

import torch

from src.generation import GenerationResult


GIB = 1024 ** 3

T = TypeVar("T")


@dataclass(frozen=True)
class TimingResult:
    """Synchronized timing measurements."""

    wall_time_seconds: float
    cuda_event_seconds: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MemoryStats:
    """GPU memory statistics in GiB."""

    total_gib: float
    free_gib: float

    allocated_gib: float
    reserved_gib: float

    peak_allocated_gib: float
    peak_reserved_gib: float

    def to_dict(self) -> dict:
        return asdict(self)


def measure_call(
    fn: Callable[[], T],
    device: str | torch.device = "cuda:0",
) -> tuple[T, TimingResult]:
    """Execute a callable and measure its elapsed time."""

    device = torch.device(device)

    if device.type == "cpu":

        start = time.perf_counter()

        output = fn()

        elapsed = time.perf_counter() - start

        return output, TimingResult(
            wall_time_seconds=elapsed,
            cuda_event_seconds=None,
        )

    if device.type != "cuda":
        raise ValueError(
            f"Unsupported timing device: {device}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable"
        )

    with torch.cuda.device(device):

        start_event = torch.cuda.Event(
            enable_timing=True
        )

        end_event = torch.cuda.Event(
            enable_timing=True
        )

        # Initialize CUDA events outside the timed region.
        start_event.record()
        end_event.record()

        torch.cuda.synchronize(device)

        start_wall = time.perf_counter()

        start_event.record()

        output = fn()

        end_event.record()

        torch.cuda.synchronize(device)

        wall_time = (
            time.perf_counter() - start_wall
        )

        cuda_time = (
            start_event.elapsed_time(end_event)
            / 1000
        )

    return output, TimingResult(
        wall_time_seconds=wall_time,
        cuda_event_seconds=cuda_time,
    )


def reset_gpu_peak_memory(
    device: str | torch.device = "cuda:0",
) -> None:
    """Reset GPU peak allocation and reservation counters."""

    device = torch.device(device)

    if device.type != "cuda":
        raise ValueError("A CUDA device is required")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)


def get_gpu_memory(
    device: str | torch.device = "cuda:0",
) -> MemoryStats:
    """Return synchronized GPU memory measurements."""

    device = torch.device(device)

    if device.type != "cuda":
        raise ValueError("A CUDA device is required")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    torch.cuda.synchronize(device)

    free, total = torch.cuda.mem_get_info(device)

    return MemoryStats(
        total_gib=total / GIB,
        free_gib=free / GIB,

        allocated_gib=(
            torch.cuda.memory_allocated(device) / GIB
        ),

        reserved_gib=(
            torch.cuda.memory_reserved(device) / GIB
        ),

        peak_allocated_gib=(
            torch.cuda.max_memory_allocated(device) / GIB
        ),

        peak_reserved_gib=(
            torch.cuda.max_memory_reserved(device) / GIB
        ),
    )


def compare_generation_results(
    ar: GenerationResult,
    sd: GenerationResult,
) -> dict:
    """Compare paired AR and SD generation results."""

    if ar.method != "autoregressive":
        raise ValueError(
            "First result must be autoregressive"
        )

    if sd.method != "speculative":
        raise ValueError(
            "Second result must be speculative"
        )

    if ar.prompt_id != sd.prompt_id:
        raise ValueError(
            "Results must use the same prompt ID"
        )

    if ar.prompt != sd.prompt:
        raise ValueError(
            "Results must use the same prompt"
        )

    if ar.input_tokens != sd.input_tokens:
        raise ValueError(
            "Input token counts must match"
        )

    ar_latency = ar.latency_ms_per_token
    sd_latency = sd.latency_ms_per_token

    same_tokens = (
        ar.generated_token_ids
        == sd.generated_token_ids
    )

    comparison = {
        "prompt_id": ar.prompt_id,
        "gamma": sd.gamma,

        "ar_generated_tokens": ar.generated_tokens,
        "sd_generated_tokens": sd.generated_tokens,

        "ar_latency_ms_per_token": ar_latency,
        "sd_latency_ms_per_token": sd_latency,

        "ar_throughput_tokens_per_second": (
            ar.throughput_tokens_per_second
        ),

        "sd_throughput_tokens_per_second": (
            sd.throughput_tokens_per_second
        ),

        "speedup": ar_latency / sd_latency,

        "latency_reduction_percent": (
            1 - sd_latency / ar_latency
        ) * 100,

        "same_output_length": (
            ar.generated_tokens == sd.generated_tokens
        ),

        "same_generated_tokens": same_tokens,

        "same_generated_text": (
            ar.generated_text == sd.generated_text
        ),

        "first_mismatch": None,
    }

    if not same_tokens:

        ar_ids = ar.generated_token_ids
        sd_ids = sd.generated_token_ids

        comparison["first_mismatch"] = next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(ar_ids, sd_ids)
                )
                if a != b
            ),
            min(len(ar_ids), len(sd_ids)),
        )

    return comparison
