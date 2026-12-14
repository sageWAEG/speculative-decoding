"""CPU integration tests for autoregressive generation."""

import pytest
import torch

from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
)

from src.model_loader import load_tokenizer

from src.generation import GenerationConfig

from src.autoregressive import AutoregressiveGenerator


TEST_PROMPT = "The future of artificial intelligence is"


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer()


@pytest.fixture(scope="module")
def tiny_model(tokenizer):

    torch.manual_seed(42)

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

    return LlamaForCausalLM(config).to("cpu")


@pytest.fixture(scope="module")
def generator(tiny_model, tokenizer):

    return AutoregressiveGenerator(
        model=tiny_model,
        tokenizer=tokenizer,
        device="cpu",
    )


def test_generator_initialization(generator):
    assert generator.device.type == "cpu"
    assert generator.model.training is False


def test_input_preparation(generator):
    inputs = generator.prepare_inputs(TEST_PROMPT)

    assert inputs["input_ids"].shape == (1, 7)

    assert inputs["attention_mask"].shape == (1, 7)

    assert inputs["input_ids"].device.type == "cpu"

    assert inputs["input_ids"].tolist() == [
        [128000, 791, 3938, 315, 21075, 11478, 374]
    ]


@pytest.mark.parametrize(
    "prompt",
    ["", " ", "\n"],
)
def test_empty_prompt(generator, prompt):
    with pytest.raises(ValueError):
        generator.prepare_inputs(prompt)


def test_invalid_prompt_type(generator):
    with pytest.raises(TypeError):
        generator.prepare_inputs(123)


def test_generation_kwargs(generator):
    kwargs = generator.generation_kwargs(
        GenerationConfig(max_new_tokens=4)
    )

    assert kwargs["max_new_tokens"] == 4
    assert kwargs["do_sample"] is False
    assert kwargs["use_cache"] is True
    assert kwargs["num_beams"] == 1
    assert kwargs["num_return_sequences"] == 1
    assert kwargs["return_dict_in_generate"] is False
    assert kwargs["output_scores"] is False
    assert kwargs["pad_token_id"] == 128001
    assert kwargs["eos_token_id"] == 128001


def test_valid_context_length(generator):
    generator.validate_context_length(
        input_tokens=7,
        max_new_tokens=64,
    )


def test_context_length_boundary(generator):
    generator.validate_context_length(
        input_tokens=64,
        max_new_tokens=64,
    )


def test_context_length_exceeded(generator):
    with pytest.raises(ValueError):
        generator.validate_context_length(
            input_tokens=100,
            max_new_tokens=64,
        )


def test_warmup(generator):
    generator.warmup(
        prompt=TEST_PROMPT,
        config=GenerationConfig(max_new_tokens=2),
        iterations=1,
    )


def test_invalid_warmup_iterations(generator):
    with pytest.raises(ValueError):
        generator.warmup(
            prompt=TEST_PROMPT,
            iterations=0,
        )


def test_generation_execution(generator):

    config = GenerationConfig(max_new_tokens=4)

    result = generator.generate(
        prompt=TEST_PROMPT,
        prompt_id="cpu_test_0001",
        config=config,
    )

    assert result.method == "autoregressive"
    assert result.prompt_id == "cpu_test_0001"
    assert result.prompt == TEST_PROMPT
    assert result.input_tokens == 7

    assert 1 <= result.generated_tokens <= 4

    assert result.generated_tokens == len(
        result.generated_token_ids
    )

    assert result.wall_time_seconds > 0

    assert result.latency_ms_per_token > 0

    assert result.throughput_tokens_per_second > 0

    assert result.cuda_event_seconds is None
    assert result.peak_allocated_gib is None
    assert result.peak_reserved_gib is None
    assert result.gamma is None


def test_greedy_reproducibility(generator):

    config = GenerationConfig(
        max_new_tokens=4,
        seed=42,
    )

    first = generator.generate(
        prompt=TEST_PROMPT,
        prompt_id="repeat_test",
        config=config,
    )

    second = generator.generate(
        prompt=TEST_PROMPT,
        prompt_id="repeat_test",
        config=config,
    )

    assert (
        first.generated_token_ids
        == second.generated_token_ids
    )


@pytest.mark.parametrize(
    "prompt_id",
    ["", " "],
)
def test_empty_prompt_id(generator, prompt_id):
    with pytest.raises(ValueError):
        generator.generate(
            prompt=TEST_PROMPT,
            prompt_id=prompt_id,
        )


def test_invalid_prompt_id_type(generator):
    with pytest.raises(TypeError):
        generator.generate(
            prompt=TEST_PROMPT,
            prompt_id=123,
        )


def test_generation_context_overflow(generator):
    with pytest.raises(ValueError):
        generator.generate(
            prompt=TEST_PROMPT,
            prompt_id="overflow_test",
            config=GenerationConfig(
                max_new_tokens=128
            ),
        )


def test_cuda_unavailable(
    tiny_model,
    tokenizer,
    monkeypatch,
):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(RuntimeError):
        AutoregressiveGenerator(
            model=tiny_model,
            tokenizer=tokenizer,
            device="cuda:0",
        )


def test_unsupported_device(tiny_model, tokenizer):
    with pytest.raises(ValueError):
        AutoregressiveGenerator(
            model=tiny_model,
            tokenizer=tokenizer,
            device="meta",
        )
