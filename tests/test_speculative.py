"""Regression tests for the speculative decoding baseline.

The core correctness scenarios were originally validated
through an interactive CPU integration experiment.

These tests preserve those scenarios and add interface
and configuration checks.
"""

import copy

import pytest
import torch

from transformers import LlamaConfig, LlamaForCausalLM

from src.autoregressive import AutoregressiveGenerator
from src.speculative import SpeculativeGenerator
from src.generation import GenerationConfig
from src.model_loader import load_tokenizer
from src.metrics import compare_generation_results


PROMPT = "The future of artificial intelligence is"
PROMPT_ID = "sd_cpu_validation_0001"

PRIMARY_GAMMA = 4

GENERATION_CONFIG = GenerationConfig(
    max_new_tokens=16,
    do_sample=False,
    seed=42,
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():

    original_threads = torch.get_num_threads()

    torch.set_num_threads(2)

    yield

    torch.set_num_threads(original_threads)


@pytest.fixture(scope="module")
def tokenizer():

    return load_tokenizer()


@pytest.fixture(scope="module")
def make_model(tokenizer):

    def factory(seed):

        torch.manual_seed(seed)

        config = LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

        return LlamaForCausalLM(
            config
        ).to("cpu").eval()

    return factory


@pytest.fixture(scope="module")
def target_model(make_model):

    return make_model(seed=42)


@pytest.fixture(scope="module")
def identical_draft(target_model):

    return copy.deepcopy(target_model)


@pytest.fixture(scope="module")
def independent_draft(make_model):

    return make_model(seed=123)


@pytest.fixture(scope="module")
def ar_reference(target_model, tokenizer):

    generator = AutoregressiveGenerator(
        model=target_model,
        tokenizer=tokenizer,
        device="cpu",
    )

    return generator.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=GENERATION_CONFIG,
    )


@pytest.fixture
def sd_generator(
    target_model,
    independent_draft,
    tokenizer,
):

    return SpeculativeGenerator(
        target_model=target_model,
        draft_model=independent_draft,
        tokenizer=tokenizer,
        device="cpu",
        gamma=PRIMARY_GAMMA,
    )


# ==================================================
# 1. Initialization
# ==================================================

def test_speculative_initialization(sd_generator):

    assert isinstance(
        sd_generator,
        AutoregressiveGenerator,
    )

    assert sd_generator.method == "speculative"
    assert sd_generator.gamma == PRIMARY_GAMMA

    assert not sd_generator.model.training
    assert not sd_generator.draft_model.training

    assert sd_generator.device.type == "cpu"


# ==================================================
# 2. Greedy correctness
# ==================================================

def test_identical_draft_correctness(
    target_model,
    identical_draft,
    tokenizer,
    ar_reference,
):

    assert all(
        torch.equal(a, b)
        for a, b in zip(
            target_model.parameters(),
            identical_draft.parameters(),
        )
    )

    generator = SpeculativeGenerator(
        target_model=target_model,
        draft_model=identical_draft,
        tokenizer=tokenizer,
        device="cpu",
        gamma=PRIMARY_GAMMA,
    )

    result = generator.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=GENERATION_CONFIG,
    )

    comparison = compare_generation_results(
        ar_reference,
        result,
    )

    assert comparison["same_generated_tokens"]
    assert comparison["same_generated_text"]
    assert comparison["first_mismatch"] is None


def test_independent_draft_correctness(
    target_model,
    independent_draft,
    sd_generator,
    ar_reference,
):

    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            target_model.parameters(),
            independent_draft.parameters(),
        )
    )

    result = sd_generator.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=GENERATION_CONFIG,
    )

    comparison = compare_generation_results(
        ar_reference,
        result,
    )

    assert comparison["same_generated_tokens"]
    assert comparison["same_generated_text"]
    assert comparison["first_mismatch"] is None


def test_repeated_greedy_generation(sd_generator):

    first = sd_generator.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=GENERATION_CONFIG,
    )

    second = sd_generator.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=GENERATION_CONFIG,
    )

    assert (
        first.generated_token_ids
        == second.generated_token_ids
    )


def test_speculative_warmup(sd_generator):

    sd_generator.warmup(
        prompt=PROMPT,
        config=GenerationConfig(
            max_new_tokens=8,
        ),
        iterations=1,
    )


# ==================================================
# 3. Speculation configuration
# ==================================================

@pytest.mark.parametrize(
    "gamma",
    [1, 2, 4, 6, 8],
)
def test_valid_gamma_configuration(
    sd_generator,
    gamma,
):

    sd_generator.set_gamma(gamma)

    config = (
        sd_generator.draft_model.generation_config
    )

    assert sd_generator.gamma == gamma

    assert config.num_assistant_tokens == gamma

    assert (
        config.num_assistant_tokens_schedule
        == "constant"
    )

    assert config.assistant_confidence_threshold == 0.0


@pytest.mark.parametrize(
    "gamma",
    [0, -1, 1.5, True],
)
def test_invalid_gamma_rejection(
    sd_generator,
    gamma,
):

    with pytest.raises(ValueError):

        sd_generator.set_gamma(gamma)

    assert sd_generator.gamma == PRIMARY_GAMMA


# ==================================================
# 4. Generation arguments
# ==================================================

def test_greedy_generation_kwargs(sd_generator):

    kwargs = sd_generator.generation_kwargs(
        GENERATION_CONFIG
    )

    assert kwargs["assistant_model"] is (
        sd_generator.draft_model
    )

    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 16

    assert kwargs["num_beams"] == 1

    assert kwargs["use_cache"] is True


def test_stochastic_generation_kwargs(sd_generator):

    config = GenerationConfig(
        max_new_tokens=16,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        seed=42,
    )

    kwargs = sd_generator.generation_kwargs(config)

    assert kwargs["do_sample"] is True

    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.9

    assert kwargs["assistant_model"] is (
        sd_generator.draft_model
    )

    draft_config = (
        sd_generator.draft_model.generation_config
    )

    assert draft_config.do_sample is True
    assert draft_config.temperature == 0.7
    assert draft_config.top_p == 0.9


# ==================================================
# 5. Model compatibility
# ==================================================

def test_mismatched_vocabulary_rejection(
    target_model,
    independent_draft,
    tokenizer,
    monkeypatch,
):

    monkeypatch.setattr(
        independent_draft.config,
        "vocab_size",
        len(tokenizer) - 1,
    )

    with pytest.raises(ValueError):

        SpeculativeGenerator(
            target_model=target_model,
            draft_model=independent_draft,
            tokenizer=tokenizer,
            device="cpu",
            gamma=PRIMARY_GAMMA,
        )


def test_valid_context_length(sd_generator):

    sd_generator.validate_context_length(
        input_tokens=16,
        max_new_tokens=16,
    )


def test_draft_context_overflow(
    sd_generator,
    monkeypatch,
):

    monkeypatch.setattr(
        sd_generator.draft_model.config,
        "max_position_embeddings",
        32,
    )

    with pytest.raises(
        ValueError,
        match="draft context limit",
    ):

        sd_generator.validate_context_length(
            input_tokens=24,
            max_new_tokens=16,
        )


# ==================================================
# 6. Result metadata
# ==================================================

def test_speculative_result_metadata(sd_generator):

    result = sd_generator.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=GENERATION_CONFIG,
    )

    assert result.method == "speculative"
    assert result.gamma == PRIMARY_GAMMA

    assert result.prompt_id == PROMPT_ID
    assert result.prompt == PROMPT

    assert result.input_tokens > 0

    assert 1 <= result.generated_tokens <= 16

    assert result.generated_tokens == len(
        result.generated_token_ids
    )

    assert result.wall_time_seconds > 0

    assert result.latency_ms_per_token > 0
    assert result.throughput_tokens_per_second > 0

    assert result.cuda_event_seconds is None

    record = result.to_dict()

    assert record["method"] == "speculative"
    assert record["gamma"] == PRIMARY_GAMMA
