"""Tests for speculative decoding acceptance instrumentation."""

import copy

import pytest
import torch

from transformers import LlamaConfig, LlamaForCausalLM

from src.autoregressive import AutoregressiveGenerator
from src.speculative import SpeculativeGenerator
from src.generation import GenerationConfig
from src.model_loader import load_tokenizer

from src.instrumentation import (
    AcceptanceRecorder,
    instrument_acceptance,
)


PROMPT = "The future of artificial intelligence is"
PROMPT_ID = "instrumentation_cpu_validation"


def tensor(tokens):
    return torch.tensor([tokens], dtype=torch.long)


# ==================================================
# Synthetic accounting tests
# ==================================================

@pytest.mark.parametrize(
    "candidates,continuation,reported,accepted,target,boundary",
    [
        ([1, 2, 3, 4], [1, 2, 9], 2, 2, 1, False),
        ([1, 2, 3, 4], [1, 2, 3, 4, 9], 4, 4, 1, False),
        ([1, 2, 3, 4], [9], 0, 0, 1, False),
        ([1, 2, 3, 4], [1, 2, 3, 4], 3, 4, 0, True),
        ([], [9], 0, 0, 1, False),
    ],
)
def test_greedy_accounting(
    candidates,
    continuation,
    reported,
    accepted,
    target,
    boundary,
):

    recorder = AcceptanceRecorder(gamma=4)

    prefix = [100, 101]

    recorder.begin_iteration(
        tensor(prefix),
        tensor(prefix + candidates),
    )

    recorder.finish_iteration(
        tensor(prefix + continuation),
        reported,
    )

    row = recorder.iterations[0]

    assert row.proposed_tokens == len(candidates)
    assert row.accepted_tokens == accepted
    assert row.reported_matches == reported

    assert row.unaccepted_tokens == (
        len(candidates) - accepted
    )

    assert row.target_supplied_tokens == target

    assert row.emitted_tokens == len(continuation)

    assert row.emitted_tokens == accepted + target

    assert row.boundary_adjustment == boundary

    recorder.validate_generation_length(
        len(continuation)
    )


def test_stochastic_boundary_ambiguity():

    recorder = AcceptanceRecorder(
        gamma=4,
        do_sample=True,
    )

    recorder.begin_iteration(
        tensor([100]),
        tensor([100, 1, 2, 3, 4]),
    )

    recorder.finish_iteration(
        tensor([100, 1, 2, 3, 4]),
        num_matches=3,
    )

    row = recorder.iterations[0]

    assert row.accepted_tokens is None

    assert row.accepted_lower_bound == 3
    assert row.accepted_upper_bound == 4

    assert row.boundary_adjustment is None

    summary = recorder.summary()

    assert summary["acceptance_rate"] is None

    assert summary["acceptance_rate_lower_bound"] == 0.75

    assert summary["acceptance_rate_upper_bound"] == 1.0


def test_stochastic_unambiguous_accounting():

    recorder = AcceptanceRecorder(
        gamma=4,
        do_sample=True,
    )

    recorder.begin_iteration(
        tensor([100]),
        tensor([100, 1, 2, 3, 4]),
    )

    recorder.finish_iteration(
        tensor([100, 1, 2, 9]),
        num_matches=2,
    )

    row = recorder.iterations[0]

    assert row.accepted_tokens == 2

    assert row.accepted_lower_bound == 2
    assert row.accepted_upper_bound == 2

    assert row.target_supplied_tokens == 1

    assert recorder.summary()["acceptance_rate"] == 0.5


def test_aggregate_accounting():

    recorder = AcceptanceRecorder(gamma=4)

    prefix = [100]

    cases = [
        ([1, 2, 3, 4], [1, 2, 9], 2),
        ([1, 2, 3, 4], [1, 2, 3, 4, 9], 4),
        ([1, 2, 3, 4], [9], 0),
        ([1, 2, 3, 4], [1, 2, 3, 4], 3),
        ([], [9], 0),
    ]

    for candidates, continuation, matches in cases:

        recorder.begin_iteration(
            tensor(prefix),
            tensor(prefix + candidates),
        )

        recorder.finish_iteration(
            tensor(prefix + continuation),
            matches,
        )

        prefix += continuation

    recorder.validate_generation_length(14)

    summary = recorder.summary()

    assert summary["verification_iterations"] == 5
    assert summary["total_proposed_tokens"] == 16
    assert summary["total_accepted_tokens"] == 10
    assert summary["total_unaccepted_tokens"] == 6
    assert summary["total_emitted_tokens"] == 14

    assert summary["total_target_supplied_tokens"] == 4

    assert summary["acceptance_rate"] == pytest.approx(0.625)

    assert summary["effective_tokens_per_iteration"] == (
        pytest.approx(2.8)
    )

    assert summary["full_acceptance_rate"] == 0.5


# ==================================================
# Invalid accounting tests
# ==================================================

def test_candidate_length_exceeds_gamma():

    recorder = AcceptanceRecorder(gamma=2)

    with pytest.raises(RuntimeError):

        recorder.begin_iteration(
            tensor([100]),
            tensor([100, 1, 2, 3]),
        )


def test_invalid_reported_matches():

    recorder = AcceptanceRecorder(gamma=4)

    recorder.begin_iteration(
        tensor([100]),
        tensor([100, 1, 2]),
    )

    with pytest.raises(RuntimeError):

        recorder.finish_iteration(
            tensor([100, 1, 2, 9]),
            num_matches=3,
        )


def test_mismatched_accepted_prefix():

    recorder = AcceptanceRecorder(gamma=4)

    recorder.begin_iteration(
        tensor([100]),
        tensor([100, 1, 2, 3, 4]),
    )

    with pytest.raises(RuntimeError):

        recorder.finish_iteration(
            tensor([100, 8, 2, 9]),
            num_matches=2,
        )


def test_incomplete_iteration():

    recorder = AcceptanceRecorder(gamma=4)

    recorder.begin_iteration(
        tensor([100]),
        tensor([100, 1, 2]),
    )

    with pytest.raises(RuntimeError):

        recorder.validate_generation_length(2)


def test_incorrect_generation_length():

    recorder = AcceptanceRecorder(gamma=4)

    recorder.begin_iteration(
        tensor([100]),
        tensor([100, 1, 2]),
    )

    recorder.finish_iteration(
        tensor([100, 1, 2, 9]),
        num_matches=2,
    )

    with pytest.raises(RuntimeError):

        recorder.validate_generation_length(4)


# ==================================================
# Tiny-model fixtures
# ==================================================

@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():

    previous = torch.get_num_threads()

    torch.set_num_threads(2)

    yield

    torch.set_num_threads(previous)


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

    return make_model(42)


@pytest.fixture(scope="module")
def identical_draft(target_model):

    return copy.deepcopy(target_model)


@pytest.fixture(scope="module")
def independent_draft(make_model):

    return make_model(123)


@pytest.fixture(scope="module")
def ar_reference(target_model, tokenizer):

    ar = AutoregressiveGenerator(
        model=target_model,
        tokenizer=tokenizer,
        device="cpu",
    )

    return ar.generate(
        prompt=PROMPT,
        prompt_id=PROMPT_ID,
        config=GenerationConfig(
            max_new_tokens=16,
            do_sample=False,
            seed=42,
        ),
    )


# ==================================================
# Actual model integration tests
# ==================================================

@pytest.mark.parametrize(
    "draft_fixture",
    [
        "identical_draft",
        "independent_draft",
    ],
)
@pytest.mark.parametrize(
    "gamma",
    [1, 2, 4, 6, 8],
)
def test_instrumented_greedy_generation(
    request,
    target_model,
    tokenizer,
    ar_reference,
    draft_fixture,
    gamma,
):

    draft = request.getfixturevalue(
        draft_fixture
    )

    sd = SpeculativeGenerator(
        target_model=target_model,
        draft_model=draft,
        tokenizer=tokenizer,
        device="cpu",
        gamma=gamma,
    )

    config = GenerationConfig(
        max_new_tokens=16,
        do_sample=False,
        seed=42,
    )

    original_factory = (
        target_model._get_candidate_generator
    )

    with instrument_acceptance(
        target_model=target_model,
        gamma=gamma,
        do_sample=False,
    ) as recorder:

        result = sd.generate(
            prompt=PROMPT,
            prompt_id=PROMPT_ID,
            config=config,
        )

    assert (
        target_model._get_candidate_generator
        == original_factory
    )

    assert (
        result.generated_token_ids
        == ar_reference.generated_token_ids
    )

    assert (
        result.generated_text
        == ar_reference.generated_text
    )

    recorder.validate_generation_length(
        result.generated_tokens
    )

    summary = recorder.summary()

    assert summary["acceptance_count_exact"]

    assert summary["total_emitted_tokens"] == (
        result.generated_tokens
    )

    assert 1 <= summary["verification_iterations"] <= (
        result.generated_tokens
    )

    assert summary["total_proposed_tokens"] == (
        summary["total_accepted_tokens"]
        + summary["total_unaccepted_tokens"]
    )

    assert summary["total_emitted_tokens"] == (
        summary["total_accepted_tokens"]
        + summary["total_target_supplied_tokens"]
    )

    for row in recorder.iterations:

        assert 0 <= row.proposed_tokens <= gamma

        assert (
            0 <= row.accepted_tokens
            <= row.proposed_tokens
        )

        assert 1 <= row.emitted_tokens <= gamma + 1

        assert row.target_supplied_tokens in (0, 1)

    if draft_fixture == "identical_draft":

        assert summary["total_accepted_tokens"] == (
            summary["total_proposed_tokens"]
        )


def test_instrumented_stochastic_generation(
    target_model,
    independent_draft,
    tokenizer,
):

    sd = SpeculativeGenerator(
        target_model=target_model,
        draft_model=independent_draft,
        tokenizer=tokenizer,
        device="cpu",
        gamma=4,
    )

    config = GenerationConfig(
        max_new_tokens=16,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        seed=42,
    )

    original_top_k_target = (
        target_model.generation_config.top_k
    )

    original_top_k_draft = (
        independent_draft.generation_config.top_k
    )

    try:

        target_model.generation_config.top_k = 0
        independent_draft.generation_config.top_k = 0

        clean = sd.generate(
            prompt=PROMPT,
            prompt_id=PROMPT_ID,
            config=config,
        )

        with instrument_acceptance(
            target_model=target_model,
            gamma=4,
            do_sample=True,
        ) as recorder:

            instrumented = sd.generate(
                prompt=PROMPT,
                prompt_id=PROMPT_ID,
                config=config,
            )

        assert (
            clean.generated_token_ids
            == instrumented.generated_token_ids
        )

        recorder.validate_generation_length(
            instrumented.generated_tokens
        )

        summary = recorder.summary()

        assert summary["total_emitted_tokens"] == (
            instrumented.generated_tokens
        )

        assert (
            0 <= summary["accepted_tokens_lower_bound"]
            <= summary["accepted_tokens_upper_bound"]
            <= summary["total_proposed_tokens"]
        )

    finally:

        target_model.generation_config.top_k = (
            original_top_k_target
        )

        independent_draft.generation_config.top_k = (
            original_top_k_draft
        )


def test_hook_restoration_after_exception(target_model):

    original_factory = (
        target_model._get_candidate_generator
    )

    with pytest.raises(RuntimeError):

        with instrument_acceptance(
            target_model=target_model,
            gamma=4,
        ):

            raise RuntimeError(
                "Synthetic exception"
            )

    assert (
        target_model._get_candidate_generator
        == original_factory
    )
