# E16a: CUDA Graph Feasibility

## Objective

Measure whether CUDA Graph replay accelerates
cached single-token LLaMA-3.2-1B draft execution.

## Environment

- NVIDIA A100-SXM4-40GB
- PyTorch 2.7.1+cu126
- Transformers 4.51.3
- FP16, SDPA, batch size 1
- Original draft model
- Target model not loaded

## Experimental design

Three execution paths:

1. Dynamic cache with eager execution.
2. Static cache with eager execution.
3. Static cache with CUDA Graph replay.

Four context lengths: 64, 256, 1024, 2048.

Three repetitions, 64 timed decode steps per trial.

Total: 36 trials and 2304 timed forward steps.

Fixed synthetic token sequences are shared across
execution methods.

## Results

| Context | Dynamic eager ms | Static eager ms | Graph ms | Speedup |
|---:|---:|---:|---:|---:|
| 64 | 17.351643 | 17.572059 | 4.361591 | 3.978283 |
| 256 | 17.516573 | 17.647019 | 4.623952 | 3.788225 |
| 1024 | 17.600894 | 17.616806 | 5.488313 | 3.206977 |
| 2048 | 17.358509 | 17.533613 | 6.632417 | 2.617222 |

The static-cache representation alone does not
provide meaningful acceleration.

CUDA Graph replay reduces measured cached forward
latency by approximately 61.8-74.9%.

The speedup decreases as context length and static
cache capacity increase.

## Graph capture overhead

Capture time is approximately 133-136 ms.

Capture-only amortization requires approximately
11-13 forward steps relative to static eager.

This excludes warmup and integration overhead.

## Prediction agreement

Both static eager and static graph match dynamic
eager predictions in 765 of 768 timed steps.

At context length 2048, each repetition contains
one mismatch for each static execution method.

Equal aggregate agreement does not establish direct
static-eager versus graph prediction equivalence.

Direct comparison is required using existing
saved predicted token IDs.

## Interpretation

The large difference between static eager and
static graph supports investigation of removable
eager execution overhead.

CUDA event intervals include execution gaps and
do not isolate active GPU kernel computation.

No claim is made that GPU arithmetic itself has
been accelerated by the measured speedup.

## Limitations

- Synthetic fixed token sequences.
- Isolated draft execution without target residency.
- Synchronized single-step timing.
- Model loading and prefill excluded.
- Graph capture and warmup excluded from step timing.
- Dynamic eager runs first in each repetition.
- Context length and static capacity vary together.
- No speculative cache rollback tested.
- No full speculative decoding speedup measured.
- No universal exact prediction-equivalence guarantee.

## Decision

Proceed with reusable graph-compatible draft
execution and logical cache rollback.

Do not pursue alternative kernel optimization
methods unless graph integration proves impractical.

## Evidence

Source commit: 2437491

Runner:
experiments/optimization/cuda_graph_feasibility.py

Artifact:
results/optimization/e16a/cuda_graph_feasibility.json

Artifact SHA256:
9f2d1ff084510722ff059138eec90ab77034c464267dc6a6cd87d0b0820cc29a


## Direct graph-versus-static prediction comparison

All 768 graph predictions match the corresponding
static eager predictions exactly.

Both static methods reproduce the same single
mismatch at context length 2048, timed decode
index 38, in all three repetitions.

Both methods agree with dynamic eager on 765
of 768 timed predictions.

The repetitions share the same synthetic sequence,
so the mismatches represent one reproducible case.

This establishes exact argmax agreement between
the two static execution paths on this workload,
not bitwise equality of complete logits.

## Complete graph initialization overhead

| Context | Warmup ms | Capture ms | Total ms |
|---:|---:|---:|---:|
| 64 | 170.54 | 135.53 | 306.07 |
| 256 | 172.01 | 136.44 | 308.45 |
| 1024 | 170.29 | 134.60 | 304.89 |
| 2048 | 169.83 | 133.05 | 302.89 |

Including graph warmup and capture, amortization
against steady-state static eager execution
requires approximately 24-28 forward steps.

This excludes other initialization costs and
does not subtract eager warmup.

## Static cache memory

The measured cache footprint is 32 KiB per
allocated token position.

Measured capacities and cache sizes:

- 192 positions: 6 MiB.
- 384 positions: 12 MiB.
- 1152 positions: 36 MiB.
- 2176 positions: 68 MiB.

Peak reserved memory with the isolated draft
and one graph is approximately 2.88-3.07 GiB.

## Final feasibility conclusion

Proceed with CUDA Graph optimization.

Graph replay accelerates cached draft forward
execution by 2.62-3.98x on the measured workload.

No additional argmax discrepancies were observed
relative to static eager execution.

Graph reuse and correct logical cache rollback
are the next implementation requirements.
