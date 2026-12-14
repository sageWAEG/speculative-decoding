"""Common generation interfaces for baseline experiments."""

from dataclasses import asdict, dataclass
from typing import Literal


GenerationMethod = Literal[
    "autoregressive",
    "speculative",
]


@dataclass(frozen=True)
class GenerationConfig:
    """Shared generation settings for controlled experiments."""

    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    use_cache: bool = True
    seed: int = 42

    def __post_init__(self):

        if self.max_new_tokens < 1:
            raise ValueError(
                "max_new_tokens must be positive"
            )

        if self.temperature <= 0:
            raise ValueError(
                "temperature must be positive"
            )

        if not 0 < self.top_p <= 1:
            raise ValueError(
                "top_p must be in (0, 1]"
            )

        if self.seed < 0:
            raise ValueError(
                "seed must be non-negative"
            )

        if not self.use_cache:
            raise ValueError(
                "Baseline generation requires KV caching"
            )

        if not self.do_sample:
            if self.temperature != 1.0:
                raise ValueError(
                    "Greedy decoding requires temperature=1.0"
                )

            if self.top_p != 1.0:
                raise ValueError(
                    "Greedy decoding requires top_p=1.0"
                )

    def to_dict(self) -> dict:
        """Convert configuration to a serializable dictionary."""

        return asdict(self)

    def to_generate_kwargs(self) -> dict:
        """Return arguments shared by Transformers generation."""

        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "use_cache": self.use_cache,
        }


@dataclass
class GenerationResult:
    """Standardized output from a generation experiment."""

    method: GenerationMethod

    prompt_id: str
    prompt: str

    input_tokens: int
    generated_tokens: int

    generated_token_ids: list[int]
    generated_text: str

    wall_time_seconds: float
    cuda_event_seconds: float | None = None

    peak_allocated_gib: float | None = None
    peak_reserved_gib: float | None = None

    gamma: int | None = None

    def __post_init__(self):

        if self.method not in (
            "autoregressive",
            "speculative",
        ):
            raise ValueError(
                f"Unknown generation method: {self.method}"
            )

        if self.input_tokens < 1:
            raise ValueError(
                "input_tokens must be positive"
            )

        if self.generated_tokens < 1:
            raise ValueError(
                "generated_tokens must be positive"
            )

        if self.generated_tokens != len(
            self.generated_token_ids
        ):
            raise ValueError(
                "Generated token count does not match token IDs"
            )

        if self.wall_time_seconds <= 0:
            raise ValueError(
                "wall_time_seconds must be positive"
            )

        if (
            self.cuda_event_seconds is not None
            and self.cuda_event_seconds < 0
        ):
            raise ValueError(
                "CUDA event time cannot be negative"
            )

        if self.method == "autoregressive":
            if self.gamma is not None:
                raise ValueError(
                    "Autoregressive generation cannot specify gamma"
                )

        if self.method == "speculative":
            if self.gamma is None or self.gamma < 1:
                raise ValueError(
                    "Speculative generation requires positive gamma"
                )

    @property
    def latency_ms_per_token(self) -> float:
        """Mean end-to-end latency per generated token."""

        return (
            self.wall_time_seconds
            / self.generated_tokens
            * 1000
        )

    @property
    def throughput_tokens_per_second(self) -> float:
        """Number of generated tokens per second."""

        return (
            self.generated_tokens
            / self.wall_time_seconds
        )

    def to_dict(self) -> dict:
        """Return a serializable result including derived metrics."""

        result = asdict(self)

        result["latency_ms_per_token"] = (
            self.latency_ms_per_token
        )

        result["throughput_tokens_per_second"] = (
            self.throughput_tokens_per_second
        )

        return result
