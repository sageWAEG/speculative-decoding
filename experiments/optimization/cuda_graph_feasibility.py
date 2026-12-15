"""E16a: CUDA Graph feasibility for cached LLaMA draft execution."""

import gc
import json
import os
import socket
import subprocess
import time

from pathlib import Path

import numpy as np
import torch
import transformers

from transformers.cache_utils import (
    DynamicCache,
    StaticCache,
)

from src.config import PROJECT_ROOT

from src.model_loader import load_model

from src.reference_store import (
    atomic_write_json,
    file_sha256,
)


ROOT = PROJECT_ROOT

OUTPUT = ROOT / "results/optimization/e16a"

CONTEXT_LENGTHS = [64, 256, 1024, 2048]

DECODE_STEPS = 64

WARMUP_STEPS = 10

CACHE_HEADROOM = 128

REPETITIONS = 3

SEED = 42

DEVICE = torch.device("cuda:0")

DTYPE = torch.float16

METHODS = [
    "dynamic_eager",
    "static_eager",
    "static_graph",
]


def synchronize():

    torch.cuda.synchronize()


def git_output(*args):

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
    ).strip()


def make_static_cache(model, capacity):

    return StaticCache(
        config=model.config,
        max_batch_size=1,
        max_cache_len=capacity,
        device=DEVICE,
        dtype=DTYPE,
    )


def make_inputs(model, context_length):

    generator = torch.Generator(device="cpu")

    generator.manual_seed(
        SEED + context_length
    )

    ids = torch.randint(
        low=0,
        high=model.config.vocab_size - 256,
        size=(
            1,
            context_length + DECODE_STEPS
        ),
        generator=generator,
        dtype=torch.long,
    )

    ids = ids.to(DEVICE)

    return (
        ids[:, :context_length].contiguous(),
        ids[:, context_length:].contiguous(),
    )


def make_cache(model, method, capacity):

    if method == "dynamic_eager":

        return DynamicCache()

    return make_static_cache(
        model,
        capacity,
    )


def prefill(model, cache, prefix, capacity):

    length = prefix.shape[1]

    positions = torch.arange(
        length,
        device=DEVICE,
        dtype=torch.long,
    )

    if isinstance(cache, StaticCache):

        mask = torch.zeros(
            (1, capacity),
            device=DEVICE,
            dtype=torch.long,
        )

        mask[:, :length] = 1

    else:

        mask = torch.ones(
            (1, length),
            device=DEVICE,
            dtype=torch.long,
        )

    outputs = model(
        input_ids=prefix,
        attention_mask=mask,
        position_ids=positions.unsqueeze(0),
        cache_position=positions,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )

    del outputs

    synchronize()


def eager_step(
    model,
    cache,
    token,
    position,
    mask,
):

    output = model(
        input_ids=token,
        attention_mask=mask,
        position_ids=position.unsqueeze(0),
        cache_position=position,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )

    return output.logits


class StaticGraphDecoder:

    """Capture a single-token forward pass using fixed buffers."""

    def __init__(
        self,
        model,
        cache,
        capacity,
        initial_position,
    ):

        self.model = model

        self.cache = cache

        self.capacity = capacity

        self.input_ids = torch.zeros(
            (1, 1),
            device=DEVICE,
            dtype=torch.long,
        )

        self.cache_position = torch.full(
            (1,),
            initial_position,
            device=DEVICE,
            dtype=torch.long,
        )

        self.position_ids = (
            self.cache_position.unsqueeze(0)
        )

        self.attention_mask = torch.zeros(
            (1, capacity),
            device=DEVICE,
            dtype=torch.long,
        )

        self.attention_mask[
            :, :initial_position + 1
        ] = 1

        self.graph = torch.cuda.CUDAGraph()

        self.logits = None

        self.capture_seconds = None

        self.warmup_seconds = None

    def forward(self):

        return self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            position_ids=self.position_ids,
            cache_position=self.cache_position,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        ).logits

    def capture(self):

        # Warm up on a side stream before graph capture.
        # Repeated writes to the same cache position
        # are intentional during capture preparation.

        synchronize()

        start = time.perf_counter()

        stream = torch.cuda.Stream()

        stream.wait_stream(
            torch.cuda.current_stream()
        )

        with torch.cuda.stream(stream):

            for _ in range(WARMUP_STEPS):

                output = self.forward()

                del output

        torch.cuda.current_stream().wait_stream(
            stream
        )

        synchronize()

        self.warmup_seconds = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        with torch.cuda.graph(self.graph):

            self.logits = self.forward()

        synchronize()

        self.capture_seconds = (
            time.perf_counter() - start
        )

    def step(
        self,
        token,
        position,
        mask,
    ):

        # Preserve all captured memory addresses.
        # Only the contents of the input buffers change.

        self.input_ids.copy_(token)

        self.cache_position.copy_(position)

        self.attention_mask.copy_(mask)

        self.graph.replay()

        return self.logits


def make_decode_inputs(
    continuation,
    context_length,
    capacity,
    method,
):

    prepared = []

    for index in range(DECODE_STEPS):

        position = context_length + index

        token = continuation[
            :, index:index + 1
        ].contiguous()

        cache_position = torch.tensor(
            [position],
            device=DEVICE,
            dtype=torch.long,
        )

        if method == "dynamic_eager":

            mask = torch.ones(
                (1, position + 1),
                device=DEVICE,
                dtype=torch.long,
            )

        else:

            mask = torch.zeros(
                (1, capacity),
                device=DEVICE,
                dtype=torch.long,
            )

            mask[:, :position + 1] = 1

        prepared.append(
            (token, cache_position, mask)
        )

    synchronize()

    return prepared


def cache_memory_bytes(cache):

    return sum(
        tensor.numel() * tensor.element_size()

        for tensor in (
            list(cache.key_cache)
            + list(cache.value_cache)
        )

        if isinstance(tensor, torch.Tensor)
    )


def run_trial(
    model,
    prefix,
    continuation,
    context_length,
    method,
    repetition,
):

    gc.collect()

    torch.cuda.empty_cache()

    synchronize()

    capacity = context_length + CACHE_HEADROOM

    cache = make_cache(
        model,
        method,
        capacity,
    )

    prefill(
        model,
        cache,
        prefix,
        capacity,
    )

    prepared = make_decode_inputs(
        continuation,
        context_length,
        capacity,
        method,
    )

    decoder = None

    capture_seconds = 0.0

    graph_warmup_seconds = 0.0

    if method == "static_graph":

        decoder = StaticGraphDecoder(
            model=model,
            cache=cache,
            capacity=capacity,
            initial_position=context_length,
        )

        decoder.capture()

        capture_seconds = (
            decoder.capture_seconds
        )

        graph_warmup_seconds = (
            decoder.warmup_seconds
        )

    else:

        # Warm eager execution using a temporary cache.
        # Do not contaminate the measured prefix.

        warm_cache = make_cache(
            model,
            method,
            capacity,
        )

        prefill(
            model,
            warm_cache,
            prefix,
            capacity,
        )

        for token, position, mask in (
            prepared[:WARMUP_STEPS]
        ):

            logits = eager_step(
                model,
                warm_cache,
                token,
                position,
                mask,
            )

            del logits

        synchronize()

        del warm_cache

    synchronize()

    torch.cuda.reset_peak_memory_stats()

    baseline_allocated = (
        torch.cuda.memory_allocated()
    )

    events = []

    wall_times = []

    predictions = []

    logits_history = []

    for token, position, mask in prepared:

        start_event = torch.cuda.Event(
            enable_timing=True
        )

        end_event = torch.cuda.Event(
            enable_timing=True
        )

        synchronize()

        wall_start = time.perf_counter()

        start_event.record()

        if method == "static_graph":

            logits = decoder.step(
                token,
                position,
                mask,
            )

        else:

            logits = eager_step(
                model,
                cache,
                token,
                position,
                mask,
            )

        end_event.record()

        synchronize()

        wall_elapsed = (
            time.perf_counter() - wall_start
        )

        wall_times.append(
            wall_elapsed * 1000
        )

        events.append(
            start_event.elapsed_time(end_event)
        )

        # Correctness extraction is outside timing.
        # Copy graph output before replay overwrites it.

        predictions.append(
            int(logits.argmax(dim=-1).item())
        )

        logits_history.append(
            logits.detach().float().cpu().clone()
        )

        del logits

    synchronize()

    wall_array = np.asarray(wall_times)

    cuda_array = np.asarray(events)

    result = {
        "context_length": context_length,

        "cache_capacity": (
            capacity
            if method != "dynamic_eager"
            else None
        ),

        "method": method,

        "repetition": repetition,

        "decode_steps": DECODE_STEPS,

        "wall_ms_per_step_mean":
            float(wall_array.mean()),

        "wall_ms_per_step_median":
            float(np.median(wall_array)),

        "wall_ms_per_step_p95":
            float(np.percentile(wall_array, 95)),

        "cuda_ms_per_step_mean":
            float(cuda_array.mean()),

        "cuda_ms_per_step_median":
            float(np.median(cuda_array)),

        "wall_times_ms":
            wall_times,

        "cuda_times_ms":
            events,

        "predicted_token_ids":
            predictions,

        "graph_capture_seconds":
            capture_seconds,

        "graph_warmup_seconds":
            graph_warmup_seconds,

        "cache_memory_bytes":
            cache_memory_bytes(cache),

        "allocated_before_timing_gib":
            baseline_allocated / 1024**3,

        "peak_allocated_gib":
            torch.cuda.max_memory_allocated()
            / 1024**3,

        "peak_reserved_gib":
            torch.cuda.max_memory_reserved()
            / 1024**3,
    }

    logits_history = torch.cat(
        logits_history,
        dim=1,
    )

    del decoder
    del cache
    del prepared

    gc.collect()

    torch.cuda.empty_cache()

    return result, logits_history


def compare_predictions(
    reference,
    actual,
    reference_logits,
    actual_logits,
):

    expected = reference["predicted_token_ids"]

    observed = actual["predicted_token_ids"]

    assert len(expected) == len(observed)

    matches = sum(
        a == b

        for a, b in zip(expected, observed)
    )

    difference = (
        reference_logits - actual_logits
    ).abs()

    return {
        "prediction_matches": matches,

        "prediction_count": len(expected),

        "prediction_agreement_rate":
            matches / len(expected),

        "maximum_absolute_logit_difference":
            float(difference.max().item()),

        "mean_absolute_logit_difference":
            float(difference.mean().item()),

        "mismatch_positions_0based": [
            index

            for index, (a, b) in enumerate(
                zip(expected, observed)
            )

            if a != b
        ],
    }


def summarize(trials):

    results = []

    for context_length in CONTEXT_LENGTHS:

        entries = {}

        for method in METHODS:

            rows = [
                row for row in trials

                if row["context_length"]
                == context_length

                and row["method"] == method
            ]

            if not rows:
                continue

            entries[method] = {
                "repetitions": len(rows),

                "mean_wall_ms": float(np.mean([
                    row["wall_ms_per_step_mean"]
                    for row in rows
                ])),

                "mean_cuda_ms": float(np.mean([
                    row["cuda_ms_per_step_mean"]
                    for row in rows
                ])),

                "peak_allocated_gib": max(
                    row["peak_allocated_gib"]
                    for row in rows
                ),

                "mean_capture_seconds":
                    float(np.mean([
                        row["graph_capture_seconds"]
                        for row in rows
                    ])),

                "prediction_matches": sum(
                    row["vs_dynamic_eager"][
                        "prediction_matches"
                    ]
                    for row in rows
                ),

                "prediction_count": sum(
                    row["vs_dynamic_eager"][
                        "prediction_count"
                    ]
                    for row in rows
                ),
            }

        if len(entries) != 3:

            continue

        dynamic = entries["dynamic_eager"]

        static = entries["static_eager"]

        graph = entries["static_graph"]

        saved_ms = (
            static["mean_wall_ms"]
            - graph["mean_wall_ms"]
        )

        results.append({
            "context_length": context_length,

            "methods": entries,

            "static_vs_dynamic_wall_speedup":
                dynamic["mean_wall_ms"]
                / static["mean_wall_ms"],

            "graph_vs_static_wall_speedup":
                static["mean_wall_ms"]
                / graph["mean_wall_ms"],

            "graph_vs_dynamic_wall_speedup":
                dynamic["mean_wall_ms"]
                / graph["mean_wall_ms"],

            "graph_vs_dynamic_cuda_speedup":
                dynamic["mean_cuda_ms"]
                / graph["mean_cuda_ms"],

            "graph_capture_break_even_steps": (
                graph["mean_capture_seconds"]
                * 1000 / saved_ms

                if saved_ms > 0
                else None
            ),
        })

    return results


@torch.inference_mode()
def main():

    assert not git_output(
        "status",
        "--porcelain",
    ), "Git working tree must be clean."

    assert torch.cuda.is_available()

    assert torch.cuda.device_count() == 1

    gpu = torch.cuda.get_device_properties(0)

    assert "A100" in gpu.name

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_path = (
        OUTPUT / "cuda_graph_feasibility.json"
    )

    assert not artifact_path.exists()

    print("===== E16a CUDA GRAPH FEASIBILITY =====")

    print("GPU:", gpu.name)

    print("PyTorch:", torch.__version__)

    print("Transformers:", transformers.__version__)

    torch.manual_seed(SEED)

    model = load_model(
        role="draft",
        device="cuda:0",
        attn_implementation="sdpa",
        dtype_override="float16",
    )

    model.eval()

    model.config.use_cache = True

    assert sum(
        p.numel()
        for p in model.parameters()
    ) == 1235814400

    trials = []

    for context_length in CONTEXT_LENGTHS:

        prefix, continuation = make_inputs(
            model,
            context_length,
        )

        print(
            "\n===== CONTEXT",
            context_length,
            "=====",
            flush=True,
        )

        for repetition in range(
            1,
            REPETITIONS + 1,
        ):

            reference, reference_logits = run_trial(
                model,
                prefix,
                continuation,
                context_length,
                "dynamic_eager",
                repetition,
            )

            reference["vs_dynamic_eager"] = {
                "prediction_matches": DECODE_STEPS,
                "prediction_count": DECODE_STEPS,
                "prediction_agreement_rate": 1.0,
                "maximum_absolute_logit_difference": 0.0,
                "mean_absolute_logit_difference": 0.0,
                "mismatch_positions_0based": [],
            }

            trials.append(reference)

            # Alternate the remaining execution order.

            remaining = (
                ["static_eager", "static_graph"]
                if repetition % 2
                else ["static_graph", "static_eager"]
            )

            for method in remaining:

                result, logits = run_trial(
                    model,
                    prefix,
                    continuation,
                    context_length,
                    method,
                    repetition,
                )

                result["vs_dynamic_eager"] = (
                    compare_predictions(
                        reference,
                        result,
                        reference_logits,
                        logits,
                    )
                )

                trials.append(result)

                del logits

            del reference_logits

            for row in trials[-3:]:

                print(json.dumps({
                    "context_length":
                        row["context_length"],

                    "repetition":
                        row["repetition"],

                    "method":
                        row["method"],

                    "wall_ms":
                        row["wall_ms_per_step_mean"],

                    "cuda_ms":
                        row["cuda_ms_per_step_mean"],

                    "agreement":
                        row["vs_dynamic_eager"][
                            "prediction_agreement_rate"
                        ],

                    "capture_seconds":
                        row["graph_capture_seconds"],
                }), flush=True)

    summary = summarize(trials)

    assert len(trials) == 36

    artifact = {
        "experiment_id": "E16a",

        "status": "completed",

        "execution": {
            "git_commit":
                git_output("rev-parse", "HEAD"),

            "hostname": socket.gethostname(),

            "slurm_job_id":
                os.environ.get("SLURM_JOB_ID"),

            "gpu": gpu.name,

            "torch": str(torch.__version__),

            "transformers":
                transformers.__version__,
        },

        "configuration": {
            "context_lengths": CONTEXT_LENGTHS,
            "decode_steps": DECODE_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "cache_headroom": CACHE_HEADROOM,
            "repetitions": REPETITIONS,
            "seed": SEED,
            "dtype": "float16",
            "attention": "sdpa",
            "batch_size": 1,
            "target_model_loaded": False,
            "input_type": "synthetic_fixed_token_sequences",
        },

        "source_sha256":
            file_sha256(Path(__file__)),

        "completed_trials": len(trials),

        "completed_timed_decode_steps":
            len(trials) * DECODE_STEPS,

        "summary": summary,

        "trials": trials,
    }

    atomic_write_json(
        artifact_path,
        artifact,
    )

    print("\n===== E16a SUMMARY =====")

    print(json.dumps(
        summary,
        indent=2,
    ))

    print("Artifact:", artifact_path)

    print(
        "Artifact SHA256:",
        file_sha256(artifact_path),
    )

    print("E16a CUDA Graph feasibility: COMPLETE")


if __name__ == "__main__":
    main()
