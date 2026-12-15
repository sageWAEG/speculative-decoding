"""Runtime configuration for the primary inference protocol.

Historical model-loading defaults remain unchanged.

Primary experiments explicitly load and validate
configs/inference_protocol.yaml.
"""

import hashlib

from dataclasses import dataclass
from pathlib import Path

from src.config import PROJECT_ROOT, load_yaml
from src.generation import GenerationConfig


PROTOCOL_PATH = (
    PROJECT_ROOT / "configs/inference_protocol.yaml"
)

SUPPORTED_PROTOCOL_VERSION = 2

EXPECTED_BENCHMARK_SHA256 = (
    "edbfbe53847840d672824fbea211c56c"
    "0881461a5a5dad505c516ed87cd5ce9d"
)


@dataclass(frozen=True)
class InferenceProtocol:
    """Validated primary inference settings."""

    version: int
    name: str

    source_path: Path
    source_sha256: str

    target_dtype: str
    draft_dtype: str

    attention_implementation: str

    device: str
    batch_size: int

    primary_gamma: int
    sensitivity_gammas: tuple[int, ...]

    timing_repetitions: int

    both_models_resident_during_paired_timing: bool

    generation: GenerationConfig

    benchmark_manifest_path: Path
    benchmark_manifest_sha256: str

    total_prompts: int
    diagnostic_prompts: int
    previously_unused_prompts: int

    def dtype_for(self, role: str) -> str:
        """Return the protocol precision for a model role."""

        if role == "target":
            return self.target_dtype

        if role == "draft":
            return self.draft_dtype

        raise ValueError(
            f"Unknown model role: {role}"
        )

    def to_dict(self) -> dict:
        """Return JSON-serializable runtime provenance."""

        return {
            "version": self.version,
            "name": self.name,

            "source_path": str(
                self.source_path.relative_to(PROJECT_ROOT)
            ),

            "source_sha256": self.source_sha256,

            "target_dtype": self.target_dtype,
            "draft_dtype": self.draft_dtype,

            "attention_implementation":
                self.attention_implementation,

            "device": self.device,
            "batch_size": self.batch_size,

            "primary_gamma": self.primary_gamma,

            "sensitivity_gammas": list(
                self.sensitivity_gammas
            ),

            "timing_repetitions":
                self.timing_repetitions,

            "both_models_resident_during_paired_timing":
                self.both_models_resident_during_paired_timing,

            "generation":
                self.generation.to_dict(),

            "benchmark_manifest_path": str(
                self.benchmark_manifest_path.relative_to(
                    PROJECT_ROOT
                )
            ),

            "benchmark_manifest_sha256":
                self.benchmark_manifest_sha256,

            "total_prompts": self.total_prompts,

            "diagnostic_prompts":
                self.diagnostic_prompts,

            "previously_unused_prompts":
                self.previously_unused_prompts,
        }


def sha256_file(path: Path) -> str:
    """Return the SHA256 checksum of a local file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def require_equal(actual, expected, name):
    """Reject unexpected primary protocol settings."""

    if (
        type(actual) is not type(expected)
        or actual != expected
    ):

        raise ValueError(
            f"Invalid primary protocol field {name}: "
            f"expected {expected!r}, found {actual!r}"
        )


def load_inference_protocol(
    path: str | Path | None = None,
) -> InferenceProtocol:
    """Load and strictly validate protocol version 2."""

    path = (
        PROTOCOL_PATH
        if path is None
        else Path(path)
    )

    if not path.is_absolute():

        path = PROJECT_ROOT / path

    path = path.resolve()

    config = load_yaml(path)

    require_equal(
        config["protocol_version"],
        SUPPORTED_PROTOCOL_VERSION,
        "protocol_version",
    )

    require_equal(
        config["protocol_name"],
        "primary_fp16_inference",
        "protocol_name",
    )

    models = config["models"]

    execution = config["execution"]

    speculative = config["speculative"]

    evaluation = config["evaluation"]

    correctness = config["correctness"]

    require_equal(
        models["configuration_file"],
        "configs/models.yaml",
        "models.configuration_file",
    )

    require_equal(
        models["target"]["inference_dtype"],
        "float16",
        "target.inference_dtype",
    )

    require_equal(
        models["draft"]["inference_dtype"],
        "float16",
        "draft.inference_dtype",
    )

    require_equal(
        models["preserve_checkpoint_revisions"],
        True,
        "preserve_checkpoint_revisions",
    )

    require_equal(
        models["preserve_tokenizer_configuration"],
        True,
        "preserve_tokenizer_configuration",
    )

    require_equal(
        execution["batch_size"],
        1,
        "execution.batch_size",
    )

    require_equal(
        execution["device"],
        "cuda:0",
        "execution.device",
    )

    require_equal(
        execution["attention_implementation"],
        "sdpa",
        "execution.attention_implementation",
    )

    require_equal(
        execution["timing_repetitions"],
        3,
        "execution.timing_repetitions",
    )

    require_equal(
        execution[
            "both_models_resident_during_paired_timing"
        ],
        True,
        "execution.both_models_resident",
    )

    require_equal(
        speculative["primary_gamma"],
        4,
        "speculative.primary_gamma",
    )

    require_equal(
        speculative["sensitivity_gammas"],
        [1, 2, 4, 6, 8],
        "speculative.sensitivity_gammas",
    )

    require_equal(
        speculative["candidate_schedule"],
        "constant",
        "speculative.candidate_schedule",
    )

    require_equal(
        speculative["assistant_confidence_threshold"],
        0.0,
        "speculative.assistant_confidence_threshold",
    )

    expected_generation = GenerationConfig().to_dict()

    generation_fields = config["generation"]

    if set(generation_fields) != set(expected_generation):

        raise ValueError(
            "Unexpected generation configuration fields"
        )

    for name, expected in expected_generation.items():

        require_equal(
            generation_fields[name],
            expected,
            f"generation.{name}",
        )

    generation = GenerationConfig(
        **generation_fields
    )

    require_equal(
        correctness["primary_reference_method"],
        "autoregressive",
        "correctness.primary_reference_method",
    )

    require_equal(
        correctness["primary_reference_precision"],
        "float16",
        "correctness.primary_reference_precision",
    )

    require_equal(
        correctness["primary_metric"],
        "exact_generated_token_equivalence",
        "correctness.primary_metric",
    )

    require_equal(
        correctness["benchmark_resampling_allowed"],
        False,
        "correctness.benchmark_resampling_allowed",
    )

    require_equal(
        correctness["report_mismatches"],
        True,
        "correctness.report_mismatches",
    )

    require_equal(
        correctness["exclude_mismatches_from_raw_reporting"],
        False,
        "correctness.exclude_mismatches_from_raw_reporting",
    )

    require_equal(
        evaluation["total_prompts"],
        300,
        "evaluation.total_prompts",
    )

    require_equal(
        evaluation["diagnostic_subset"]["count"],
        9,
        "evaluation.diagnostic_subset.count",
    )

    require_equal(
        evaluation["previously_unused_subset"]["count"],
        291,
        "evaluation.previously_unused_subset.count",
    )

    require_equal(
        evaluation["dataset_manifest"],
        "docs/evaluation_dataset_manifest.json",
        "evaluation.dataset_manifest",
    )

    require_equal(
        evaluation["dataset_manifest_sha256"],
        EXPECTED_BENCHMARK_SHA256,
        "evaluation.dataset_manifest_sha256",
    )

    require_equal(
        evaluation["preserve_frozen_prompt_inventory"],
        True,
        "evaluation.preserve_frozen_prompt_inventory",
    )

    benchmark_manifest = (
        PROJECT_ROOT
        / evaluation["dataset_manifest"]
    )

    benchmark_sha256 = sha256_file(
        benchmark_manifest
    )

    require_equal(
        benchmark_sha256,
        EXPECTED_BENCHMARK_SHA256,
        "actual benchmark manifest checksum",
    )

    return InferenceProtocol(
        version=config["protocol_version"],
        name=config["protocol_name"],

        source_path=path,
        source_sha256=sha256_file(path),

        target_dtype=(
            models["target"]["inference_dtype"]
        ),

        draft_dtype=(
            models["draft"]["inference_dtype"]
        ),

        attention_implementation=(
            execution["attention_implementation"]
        ),

        device=execution["device"],
        batch_size=execution["batch_size"],

        primary_gamma=speculative["primary_gamma"],

        sensitivity_gammas=tuple(
            speculative["sensitivity_gammas"]
        ),

        timing_repetitions=(
            execution["timing_repetitions"]
        ),

        both_models_resident_during_paired_timing=(
            execution[
                "both_models_resident_during_paired_timing"
            ]
        ),

        generation=generation,

        benchmark_manifest_path=benchmark_manifest,

        benchmark_manifest_sha256=benchmark_sha256,

        total_prompts=evaluation["total_prompts"],

        diagnostic_prompts=(
            evaluation["diagnostic_subset"]["count"]
        ),

        previously_unused_prompts=(
            evaluation["previously_unused_subset"]["count"]
        ),
    )
