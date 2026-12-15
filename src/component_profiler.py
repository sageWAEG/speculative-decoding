"""Component-level profiling for Transformers 4.51.3.

Measures asynchronous CUDA-stream intervals and
host-side wall-clock intervals separately.

No synchronization is inserted between measured stages.

Instrumented timing must not be treated as clean
baseline performance.
"""

import time

from collections import defaultdict
from contextlib import contextmanager, ExitStack
from functools import wraps
from unittest.mock import patch

import torch
import transformers

from transformers.generation.candidate_generator import (
    AssistedCandidateGenerator,
)

from src.instrumentation import (
    AcceptanceRecorder,
    SUPPORTED_TRANSFORMERS_VERSION,
)


class Region:
    """One timed region on the current CUDA stream."""

    def __init__(self, name, iteration):

        self.name = name

        self.iteration = iteration

        self.start_event = torch.cuda.Event(
            enable_timing=True
        )

        self.end_event = torch.cuda.Event(
            enable_timing=True
        )

        self.wall_start = None

        self.wall_ms = None

    def start(self):

        self.wall_start = time.perf_counter()

        self.start_event.record()

    def stop(self):

        self.end_event.record()

        self.wall_ms = (
            time.perf_counter()
            - self.wall_start
        ) * 1000

    def to_dict(self):

        return {
            "name": self.name,

            "iteration": self.iteration,

            "wall_ms": self.wall_ms,

            "cuda_stream_ms": (
                self.start_event.elapsed_time(
                    self.end_event
                )
            ),
        }


class ComponentRecorder:
    """Collect component regions and iteration statistics."""

    def __init__(
        self,
        gamma,
        do_sample=False,
    ):

        self.gamma = gamma

        self.do_sample = do_sample

        self.iteration = 0

        self.regions = []

        self.post_region = None

        self.preparation_region = None

        self.acceptance = AcceptanceRecorder(
            gamma=gamma,
            do_sample=do_sample,
        )

        self.target_forward_shapes = []

    def start_region(self, name):

        region = Region(
            name,
            self.iteration,
        )

        region.start()

        return region

    def finish_region(self, region):

        region.stop()

        self.regions.append(region)

    @contextmanager
    def measure(self, name):

        region = self.start_region(name)

        try:

            yield

        finally:

            self.finish_region(region)

    def validate(self, generated_tokens):

        if self.post_region is not None:

            raise RuntimeError(
                "Unfinished post-forward region"
            )

        if self.preparation_region is not None:

            raise RuntimeError(
                "Unfinished preparation region"
            )

        self.acceptance.validate_generation_length(
            generated_tokens
        )

        assert self.iteration == len(
            self.acceptance.iterations
        )

        assert self.iteration == len(
            self.target_forward_shapes
        )

        for name in (
            "candidate",
            "target_preparation",
            "target_forward",
            "post_forward",
        ):

            count = sum(
                region.name == name
                for region in self.regions
            )

            assert count == self.iteration, (
                name,
                count,
                self.iteration,
            )

    def summarize(self, generation_result):

        # Resolve all CUDA events only after
        # the generation call has finished.

        torch.cuda.synchronize()

        self.validate(
            generation_result.generated_tokens
        )

        rows = [
            region.to_dict()
            for region in self.regions
        ]

        totals = defaultdict(
            lambda: {
                "calls": 0,
                "wall_ms": 0.0,
                "cuda_stream_ms": 0.0,
            }
        )

        first_iteration = defaultdict(
            lambda: {
                "calls": 0,
                "wall_ms": 0.0,
                "cuda_stream_ms": 0.0,
            }
        )

        cached_iterations = defaultdict(
            lambda: {
                "calls": 0,
                "wall_ms": 0.0,
                "cuda_stream_ms": 0.0,
            }
        )

        for row in rows:

            name = row["name"]

            selected = (
                first_iteration
                if row["iteration"] == 1
                else cached_iterations
            )

            for group in (totals, selected):

                group[name]["calls"] += 1

                group[name]["wall_ms"] += (
                    row["wall_ms"]
                )

                group[name]["cuda_stream_ms"] += (
                    row["cuda_stream_ms"]
                )

        stages = [
            "candidate",
            "target_preparation",
            "target_forward",
            "post_forward",
        ]

        wall_total = (
            generation_result.wall_time_seconds
            * 1000
        )

        event_total = (
            generation_result.cuda_event_seconds
            * 1000
        )

        stage_wall = sum(
            totals[name]["wall_ms"]
            for name in stages
        )

        stage_cuda = sum(
            totals[name]["cuda_stream_ms"]
            for name in stages
        )

        emitted = generation_result.generated_tokens

        acceptance = self.acceptance.to_dict()

        return {
            "gamma": self.gamma,

            "iterations": self.iteration,

            "generated_tokens": emitted,

            "instrumented_wall_ms": wall_total,

            "instrumented_cuda_stream_ms": event_total,

            "components": dict(totals),

            "first_iteration_components":
                dict(first_iteration),

            "cached_iteration_components":
                dict(cached_iterations),

            "nonoverlapping_stage_names": stages,

            "measured_stage_wall_ms": stage_wall,

            "measured_stage_cuda_stream_ms":
                stage_cuda,

            "unattributed_wall_ms":
                wall_total - stage_wall,

            "unattributed_cuda_stream_ms":
                event_total - stage_cuda,

            "component_cuda_ms_per_token": {
                name: values["cuda_stream_ms"] / emitted
                for name, values in totals.items()
            },

            "component_wall_ms_per_token": {
                name: values["wall_ms"] / emitted
                for name, values in totals.items()
            },

            "target_forward_shapes":
                self.target_forward_shapes,

            "acceptance": acceptance,

            "regions": rows,

            "instrumented_timing_is_primary": False,
        }


@contextmanager
def profile_components(
    target_model,
    draft_model,
    gamma,
    do_sample=False,
    profile_attention=False,
):
    """Temporarily instrument a single assisted generation."""

    if (
        transformers.__version__
        != SUPPORTED_TRANSFORMERS_VERSION
    ):

        raise RuntimeError(
            "Unsupported Transformers version"
        )

    recorder = ComponentRecorder(
        gamma=gamma,
        do_sample=do_sample,
    )

    original_factory = (
        target_model._get_candidate_generator
    )

    original_target = target_model.forward

    original_draft = draft_model.forward

    @wraps(original_draft)
    def measured_draft(*args, **kwargs):

        with recorder.measure("draft_forward"):

            return original_draft(
                *args,
                **kwargs,
            )

    @wraps(original_target)
    def measured_target(*args, **kwargs):

        if recorder.preparation_region is None:

            raise RuntimeError(
                "Unexpected target forward boundary"
            )

        recorder.finish_region(
            recorder.preparation_region
        )

        recorder.preparation_region = None

        input_ids = kwargs.get("input_ids")

        shape = (
            list(input_ids.shape)
            if input_ids is not None
            else None
        )

        recorder.target_forward_shapes.append({
            "iteration": recorder.iteration,

            "input_ids_shape": shape,

            "logits_to_keep": kwargs.get(
                "logits_to_keep"
            ),
        })

        with recorder.measure("target_forward"):

            result = original_target(
                *args,
                **kwargs,
            )

        recorder.post_region = (
            recorder.start_region(
                "post_forward"
            )
        )

        return result

    @wraps(original_factory)
    def measured_factory(*args, **kwargs):

        generator = original_factory(
            *args,
            **kwargs,
        )

        if type(generator) is not AssistedCandidateGenerator:

            raise RuntimeError(
                "Unsupported candidate generator"
            )

        original_get = generator.get_candidates

        original_update = (
            generator.update_candidate_strategy
        )

        @wraps(original_get)
        def measured_get(input_ids):

            recorder.iteration += 1

            with recorder.measure("candidate"):

                candidate_ids, candidate_logits = (
                    original_get(input_ids)
                )

            # Preserve existing acceptance accounting.
            # This diagnostic CPU copy is outside the
            # measured candidate region.

            recorder.acceptance.begin_iteration(
                input_ids,
                candidate_ids,
            )

            recorder.preparation_region = (
                recorder.start_region(
                    "target_preparation"
                )
            )

            return candidate_ids, candidate_logits

        @wraps(original_update)
        def measured_update(
            input_ids,
            scores,
            num_matches,
        ):

            if recorder.post_region is None:

                raise RuntimeError(
                    "Missing post-forward region"
                )

            recorder.finish_region(
                recorder.post_region
            )

            recorder.post_region = None

            recorder.acceptance.finish_iteration(
                input_ids,
                num_matches,
            )

            return original_update(
                input_ids,
                scores,
                num_matches,
            )

        generator.get_candidates = measured_get

        generator.update_candidate_strategy = (
            measured_update
        )

        return generator

    def wrap_attention(original):

        @wraps(original)
        def measured_attention(*args, **kwargs):

            with recorder.measure("target_attention"):

                return original(
                    *args,
                    **kwargs,
                )

        return measured_attention

    with ExitStack() as stack:

        stack.enter_context(
            patch.object(
                draft_model,
                "forward",
                new=measured_draft,
            )
        )

        stack.enter_context(
            patch.object(
                target_model,
                "forward",
                new=measured_target,
            )
        )

        stack.enter_context(
            patch.object(
                target_model,
                "_get_candidate_generator",
                new=measured_factory,
            )
        )

        if profile_attention:

            for layer in target_model.model.layers:

                attention = layer.self_attn

                stack.enter_context(
                    patch.object(
                        attention,
                        "forward",
                        new=wrap_attention(
                            attention.forward
                        ),
                    )
                )

        yield recorder
