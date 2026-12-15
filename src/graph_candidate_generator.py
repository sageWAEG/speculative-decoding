"""CUDA Graph draft candidates for Transformers 4.51.3.

Preserves HF target verification and candidate-length policy.
Only the assistant execution path is replaced.

Supports batch-size-one greedy speculative decoding.
"""

import copy

from contextlib import contextmanager, ExitStack
from functools import wraps
from unittest.mock import patch

import torch
import transformers

from transformers.generation.candidate_generator import (
    AssistedCandidateGenerator,
)

from transformers.generation.stopping_criteria import (
    StoppingCriteriaList,
)

from src.cuda_graph_decoder import (
    ReusableStaticGraphDecoder,
)

from src.component_profiler import profile_components


CACHE_BUCKETS = (
    256,
    512,
    1024,
    2048,
    4096,
)

SUPPORTED_TRANSFORMERS_VERSION = "4.51.3"


class GraphDecoderPool:
    """Own persistent CUDA Graph decoders for one draft."""

    def __init__(
        self,
        draft_model,
        buckets=CACHE_BUCKETS,
    ):

        self.draft_model = draft_model
        self.buckets = tuple(buckets)

        self.decoders = {}

        self.active_decoder = None

    def capacity_for(self, required):

        for capacity in self.buckets:

            if required <= capacity:

                return capacity

        raise ValueError(
            f"Required capacity {required} "
            f"exceeds supported buckets {self.buckets}"
        )

    @torch.inference_mode()
    def initialize(self, required_lengths):

        capacities = sorted({
            self.capacity_for(length)
            for length in required_lengths
        })

        for capacity in capacities:

            if capacity in self.decoders:

                continue

            decoder = ReusableStaticGraphDecoder(
                model=self.draft_model,
                capacity=capacity,
            )

            decoder.capture()

            self.decoders[capacity] = decoder

    def select(self, required):

        capacity = self.capacity_for(required)

        if capacity not in self.decoders:

            raise RuntimeError(
                f"Graph bucket {capacity} was not "
                "initialized before timed generation."
            )

        return self.decoders[capacity]

    def snapshot(self):

        return {
            str(capacity): {
                "capture_count":
                    decoder.capture_count,

                "capture_seconds":
                    decoder.engine.capture_seconds,

                "warmup_seconds":
                    decoder.engine.warmup_seconds,

                "cache_memory_bytes":
                    decoder.cache_memory_bytes(),

                "statistics":
                    dict(decoder.statistics),
            }

            for capacity, decoder
            in self.decoders.items()
        }


@torch.inference_mode()
def generate_graph_candidates(
    generator,
    decoder,
    input_ids,
):

    assert input_ids.ndim == 2
    assert input_ids.shape[0] == 1

    assert not generator.generation_config.do_sample

    current_length = input_ids.shape[-1]

    min_new, max_new = (
        generator._calculate_new_tokens(input_ids)
    )

    assert min_new == 0

    if max_new == 0:

        return input_ids, None

    assert max_new > 0

    # Match HF's assistant-cache cropping policy:
    #
    # new_cache_size = input_length - 1
    # crop_length = new_cache_size - 1
    #
    # The final candidate has not yet been consumed
    # by the assistant forward pass.

    if decoder.valid_length:

        retained = min(
            decoder.valid_length,
            max(0, current_length - 2),
        )

        decoder.rollback(retained)

    # Reuse the existing generation configuration,
    # matching the per-round assistant token limit.

    config = copy.deepcopy(
        generator.generation_config
    )

    config.max_new_tokens = max_new

    config.max_length = (
        current_length + max_new
    )

    config.min_new_tokens = min_new

    config.min_length = 0

    model = generator.assistant_model

    model._prepare_special_tokens(
        config,
        kwargs_has_attention_mask=True,
        device=input_ids.device,
    )

    processors = model._get_logits_processor(
        generation_config=config,

        input_ids_seq_length=current_length,

        encoder_input_ids=input_ids,

        prefix_allowed_tokens_fn=None,

        logits_processor=generator.logits_processor,

        device=input_ids.device,

        model_kwargs=generator.assistant_kwargs,
    )

    stopping = model._get_stopping_criteria(
        generation_config=config,

        stopping_criteria=StoppingCriteriaList(),
    )

    # Process any input suffix that is not currently
    # represented in the retained draft KV cache.

    missing = input_ids[
        :, decoder.valid_length:
    ]

    assert missing.shape[-1] > 0

    if decoder.valid_length == 0:

        logits = decoder.prefill(missing)

    elif missing.shape[-1] == 1:

        logits = decoder.decode(missing)

    else:

        logits = decoder.append_eager(missing)

    sequences = input_ids

    scores = []

    for step in range(max_new):

        # Match HF's FP32 logits-processing path.
        # Copy before the graph output is overwritten.

        next_logits = logits[:, -1, :].to(
            dtype=torch.float32,
            device=input_ids.device,
            copy=True,
        )

        next_scores = processors(
            sequences,
            next_logits,
        )

        scores.append(next_scores)

        next_token = next_scores.argmax(
            dim=-1,
            keepdim=True,
        )

        sequences = torch.cat(
            [sequences, next_token],
            dim=-1,
        )

        finished = bool(
            stopping(
                sequences,
                tuple(scores),
            ).all()
        )

        if finished or step + 1 == max_new:

            break

        # Process the selected token to predict
        # the next candidate token.

        logits = decoder.decode(next_token)

    candidate_logits = torch.stack(
        scores,
        dim=1,
    )

    assert candidate_logits.shape[1] == (
        sequences.shape[-1] - current_length
    )

    # Like HF assistant.generate(), the last
    # emitted candidate has not been forwarded.

    assert decoder.valid_length == (
        sequences.shape[-1] - 1
    )

    return sequences, candidate_logits


@contextmanager
def use_graph_candidates(
    target_model,
    draft_model,
    pool,
):
    """
    Replace only the candidate-generation operation.

    Install outside component-profiling contexts,
    so the existing profiler sees the optimized
    candidate generator.
    """

    assert (
        transformers.__version__
        == SUPPORTED_TRANSFORMERS_VERSION
    )

    assert pool.draft_model is draft_model

    original_factory = (
        target_model._get_candidate_generator
    )

    @wraps(original_factory)
    def graph_factory(*args, **kwargs):

        generator = original_factory(
            *args,
            **kwargs,
        )

        if type(generator) is not AssistedCandidateGenerator:

            raise RuntimeError(
                "Unsupported candidate generator"
            )

        assert generator.assistant_model is draft_model

        config = generator.generation_config

        assert not config.do_sample

        assert config.num_beams == 1

        assert not draft_model.config.is_encoder_decoder

        assert (
            generator.assistant_confidence_threshold
            == 0.0
        )

        assert (
            draft_model.generation_config
            .num_assistant_tokens_schedule
            == "constant"
        )

        assert config.max_time is None

        assert config.stop_strings is None

        decoder = pool.select(
            config.max_length
        )

        decoder.reset()

        pool.active_decoder = decoder

        original_get = generator.get_candidates

        @wraps(original_get)
        def graph_get(input_ids):

            return generate_graph_candidates(
                generator,
                decoder,
                input_ids,
            )

        generator.get_candidates = graph_get

        return generator

    with patch.object(
        target_model,

        "_get_candidate_generator",

        new=graph_factory,
    ):

        try:

            yield pool

        finally:

            pool.active_decoder = None


@contextmanager
def profile_graph_components(
    target_model,
    draft_model,
    pool,
    gamma,
):
    """Profile eager forwards and graph replay."""

    with profile_components(
        target_model=target_model,

        draft_model=draft_model,

        gamma=gamma,

        do_sample=False,

        profile_attention=False,
    ) as recorder:

        # Eager calls are measured by the existing
        # draft_model.forward instrumentation.
        #
        # CUDA Graph replay bypasses Python forward,
        # so measure decoder.decode explicitly.

        def wrap_decode(original):

            @wraps(original)
            def measured_decode(*args, **kwargs):

                with recorder.measure("draft_forward"):

                    with recorder.measure("draft_graph_replay"):

                        return original(
                            *args,
                            **kwargs,
                        )

            return measured_decode

        with ExitStack() as stack:

            for decoder in pool.decoders.values():

                stack.enter_context(
                    patch.object(
                        decoder,

                        "decode",

                        new=wrap_decode(
                            decoder.decode
                        ),
                    )
                )

            yield recorder
