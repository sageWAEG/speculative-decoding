"""Acceptance instrumentation for Transformers 4.51.3.

Collects per-iteration candidate and generation-progress
statistics without modifying the installed library.

This instrumentation is intended for diagnostic runs.
Its execution time must not be treated as clean baseline
generation latency.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from typing import Optional
from unittest.mock import patch

import torch
import transformers

from transformers.generation.candidate_generator import (
    AssistedCandidateGenerator,
)


SUPPORTED_TRANSFORMERS_VERSION = "4.51.3"


@dataclass(frozen=True)
class SpeculationIteration:
    """Statistics for one speculative decoding iteration."""

    iteration: int

    gamma: int

    input_length: int
    output_length: int

    proposed_tokens: int
    reported_matches: int
    emitted_tokens: int

    accepted_tokens: Optional[int]

    accepted_lower_bound: int
    accepted_upper_bound: int

    unaccepted_tokens: Optional[int]
    target_supplied_tokens: Optional[int]

    boundary_adjustment: Optional[bool]

    def to_dict(self):

        return asdict(self)


class AcceptanceRecorder:
    """Collect and summarize speculative iteration statistics."""

    def __init__(
        self,
        gamma: int,
        do_sample: bool = False,
    ):

        if (
            isinstance(gamma, bool)
            or not isinstance(gamma, int)
            or gamma < 1
        ):
            raise ValueError(
                "Gamma must be a positive integer"
            )

        self.gamma = gamma
        self.do_sample = do_sample

        self.iterations = []

        self._pending = None

    def begin_iteration(
        self,
        input_ids,
        candidate_ids,
    ):

        if self._pending is not None:

            raise RuntimeError(
                "Previous speculation iteration is incomplete"
            )

        if (
            input_ids.ndim != 2
            or candidate_ids.ndim != 2
            or input_ids.shape[0] != 1
            or candidate_ids.shape[0] != 1
        ):

            raise ValueError(
                "Instrumentation supports batch size one"
            )

        input_length = input_ids.shape[-1]

        proposed = (
            candidate_ids.shape[-1]
            - input_length
        )

        if not 0 <= proposed <= self.gamma:

            raise RuntimeError(
                f"Unexpected candidate length: {proposed}"
            )

        candidate_tokens = (
            candidate_ids[0, input_length:]
            .detach()
            .cpu()
            .tolist()
        )

        self._pending = {
            "input_length": input_length,
            "proposed_tokens": proposed,
            "candidate_tokens": candidate_tokens,
        }

    def finish_iteration(
        self,
        output_ids,
        num_matches,
    ):

        if self._pending is None:

            raise RuntimeError(
                "No pending speculation iteration"
            )

        pending = self._pending

        input_length = pending["input_length"]
        proposed = pending["proposed_tokens"]

        candidates = pending["candidate_tokens"]

        output_length = output_ids.shape[-1]

        emitted = output_length - input_length

        reported = int(num_matches)

        if not 0 <= reported <= proposed:

            raise RuntimeError(
                f"Invalid reported matches: {reported}"
            )

        if not 1 <= emitted <= proposed + 1:

            raise RuntimeError(
                f"Invalid emitted-token count: {emitted}"
            )

        if emitted != reported + 1:

            raise RuntimeError(
                "Unexpected Transformers match accounting"
            )

        emitted_ids = (
            output_ids[0, input_length:]
            .detach()
            .cpu()
            .tolist()
        )

        # The reported accepted prefix must appear
        # unchanged in the emitted continuation.

        if (
            emitted_ids[:reported]
            != candidates[:reported]
        ):

            raise RuntimeError(
                "Reported accepted prefix does not match output"
            )

        # Transformers may reduce n_matches by one when
        # all candidates are accepted at a stopping boundary.
        #
        # A full emitted candidate sequence together with
        # reported == proposed - 1 identifies a boundary
        # adjustment in greedy decoding.
        #
        # For stochastic decoding, retain conservative
        # bounds when this situation is encountered.

        possible_boundary_adjustment = (
            proposed > 0
            and reported == proposed - 1
            and emitted == proposed
            and emitted_ids == candidates
        )

        if possible_boundary_adjustment:

            if self.do_sample:

                accepted = None

                lower = reported
                upper = proposed

                boundary_adjustment = None

            else:

                accepted = proposed

                lower = accepted
                upper = accepted

                boundary_adjustment = True

        else:

            accepted = reported

            lower = accepted
            upper = accepted

            boundary_adjustment = False

        if accepted is None:

            unaccepted = None
            target_supplied = None

        else:

            unaccepted = proposed - accepted

            target_supplied = emitted - accepted

            if target_supplied not in (0, 1):

                raise RuntimeError(
                    "Unexpected target-supplied token count"
                )

        record = SpeculationIteration(
            iteration=len(self.iterations) + 1,

            gamma=self.gamma,

            input_length=input_length,
            output_length=output_length,

            proposed_tokens=proposed,
            reported_matches=reported,
            emitted_tokens=emitted,

            accepted_tokens=accepted,

            accepted_lower_bound=lower,
            accepted_upper_bound=upper,

            unaccepted_tokens=unaccepted,

            target_supplied_tokens=target_supplied,

            boundary_adjustment=boundary_adjustment,
        )

        self.iterations.append(record)

        self._pending = None

    def validate_generation_length(
        self,
        generated_tokens: int,
    ):

        if self._pending is not None:

            raise RuntimeError(
                "Incomplete speculation iteration"
            )

        if not self.iterations:

            raise RuntimeError(
                "No speculation iterations recorded"
            )

        total_emitted = sum(
            row.emitted_tokens
            for row in self.iterations
        )

        if total_emitted != generated_tokens:

            raise RuntimeError(
                f"Recorded {total_emitted} emitted tokens, "
                f"but generation returned {generated_tokens}"
            )

        for previous, current in zip(
            self.iterations,
            self.iterations[1:],
        ):

            if previous.output_length != current.input_length:

                raise RuntimeError(
                    "Non-contiguous speculation iterations"
                )

    def summary(self):

        rows = self.iterations

        if self._pending is not None:

            raise RuntimeError(
                "Incomplete speculation iteration"
            )

        if not rows:

            raise RuntimeError(
                "No speculation iterations recorded"
            )

        count = len(rows)

        proposed = sum(
            r.proposed_tokens for r in rows
        )

        reported = sum(
            r.reported_matches for r in rows
        )

        emitted = sum(
            r.emitted_tokens for r in rows
        )

        lower = sum(
            r.accepted_lower_bound for r in rows
        )

        upper = sum(
            r.accepted_upper_bound for r in rows
        )

        exact = lower == upper

        nonempty = [
            r for r in rows
            if r.proposed_tokens > 0
        ]

        definitely_full = sum(
            r.accepted_lower_bound == r.proposed_tokens
            for r in nonempty
        )

        possibly_full = sum(
            r.accepted_upper_bound == r.proposed_tokens
            for r in nonempty
        )

        return {
            "gamma": self.gamma,

            "do_sample": self.do_sample,

            "verification_iterations": count,

            "total_proposed_tokens": proposed,

            "total_reported_matches": reported,

            "total_emitted_tokens": emitted,

            "total_accepted_tokens": (
                lower if exact else None
            ),

            "accepted_tokens_lower_bound": lower,

            "accepted_tokens_upper_bound": upper,

            "total_unaccepted_tokens": (
                proposed - lower if exact else None
            ),

            "total_target_supplied_tokens": (
                emitted - lower if exact else None
            ),

            "acceptance_rate": (
                lower / proposed
                if exact and proposed
                else None
            ),

            "acceptance_rate_lower_bound": (
                lower / proposed if proposed else None
            ),

            "acceptance_rate_upper_bound": (
                upper / proposed if proposed else None
            ),

            "mean_candidate_length": (
                proposed / count
            ),

            "mean_accepted_length": (
                lower / count if exact else None
            ),

            "effective_tokens_per_iteration": (
                emitted / count
            ),

            "nonempty_candidate_iterations": (
                len(nonempty)
            ),

            "zero_candidate_iterations": (
                count - len(nonempty)
            ),

            "full_acceptance_rate": (
                definitely_full / len(nonempty)
                if nonempty
                and definitely_full == possibly_full
                else None
            ),

            "confirmed_boundary_adjustments": sum(
                r.boundary_adjustment is True
                for r in rows
            ),

            "ambiguous_boundary_iterations": sum(
                r.boundary_adjustment is None
                for r in rows
            ),

            "acceptance_count_exact": exact,

            "candidate_lengths": [
                r.proposed_tokens for r in rows
            ],

            "accepted_lengths": [
                r.accepted_tokens for r in rows
            ],

            "emitted_lengths": [
                r.emitted_tokens for r in rows
            ],
        }

    def to_dict(self):

        return {
            "summary": self.summary(),

            "iterations": [
                row.to_dict()
                for row in self.iterations
            ],
        }


@contextmanager
def instrument_acceptance(
    target_model,
    gamma: int,
    do_sample: bool = False,
):
    """Temporarily instrument assisted generation.

    Use for a single generation call.
    Not intended for concurrent generation on one model.
    """

    if (
        transformers.__version__
        != SUPPORTED_TRANSFORMERS_VERSION
    ):

        raise RuntimeError(
            "Unsupported Transformers version: "
            f"{transformers.__version__}"
        )

    recorder = AcceptanceRecorder(
        gamma=gamma,
        do_sample=do_sample,
    )

    original_factory = (
        target_model._get_candidate_generator
    )

    @wraps(original_factory)
    def instrumented_factory(*args, **kwargs):

        candidate_generator = original_factory(
            *args,
            **kwargs,
        )

        if type(candidate_generator) is not AssistedCandidateGenerator:

            raise RuntimeError(
                "Unsupported candidate generator: "
                f"{type(candidate_generator).__name__}"
            )

        original_get = (
            candidate_generator.get_candidates
        )

        original_update = (
            candidate_generator.update_candidate_strategy
        )

        @wraps(original_get)
        def instrumented_get(input_ids):

            candidate_ids, candidate_logits = (
                original_get(input_ids)
            )

            recorder.begin_iteration(
                input_ids,
                candidate_ids,
            )

            return candidate_ids, candidate_logits

        @wraps(original_update)
        def instrumented_update(
            input_ids,
            scores,
            num_matches,
        ):

            recorder.finish_iteration(
                input_ids,
                num_matches,
            )

            return original_update(
                input_ids,
                scores,
                num_matches,
            )

        candidate_generator.get_candidates = (
            instrumented_get
        )

        candidate_generator.update_candidate_strategy = (
            instrumented_update
        )

        return candidate_generator

    with patch.object(
        target_model,
        "_get_candidate_generator",
        new=instrumented_factory,
    ):

        yield recorder
