# Profiling-Guided Optimization of Speculative Decoding

A controlled empirical study of draft knowledge distillation,
execution optimization, and speculation-length selection for
efficient large language model inference.

## Overview

Speculative decoding reduces the number of expensive target-model
forward passes by using a smaller draft model to propose candidate
tokens. Its end-to-end performance depends on both candidate-generation
cost and the number of tokens emitted per verification iteration.

This project investigates how these factors interact through
component-level profiling, controlled factorial experiments,
and empirical latency modeling.

## Research Questions

- How do computational bottlenecks change with speculation length?
- How much acceleration can draft knowledge distillation and
  execution optimization provide individually and jointly?
- How does reducing candidate-generation cost affect the
  preferred speculation length?
- Can an empirical cost-and-progress model predict decoding latency
  and improve speculation-length selection?

## Experimental Configuration

| Component | Configuration |
|---|---|
| Target model | LLaMA-3.1-8B |
| Draft model | LLaMA-3.2-1B |
| Hardware | NVIDIA A100-SXM4-40GB |
| Platform | NYU HPC |
| Primary inference precision | FP16 |
| Decoding | Greedy |
| Batch size | 1 |
| Maximum new tokens | 64 |
| Primary speculation length | 4 |
| Original speculation-length grid | 1, 2, 4, 6, 8 |
| Supplemental grid | 8, 10, 12, 16 |

The evaluation workload covers three domains:

- CNN/DailyMail: text summarization.
- GSM8K: mathematical reasoning.
- HumanEval: code generation.

## Methodology

The project evaluates two interventions:

**Draft knowledge distillation.**
Hard-target response distillation aligns the smaller draft model
with teacher-generated responses. A hybrid cross-entropy and
forward-KL objective is also evaluated before selecting the final
distilled draft.

**Execution optimization.**
The optimized candidate-generation path combines static KV caching,
persistent buffers, CUDA Graph replay, capacity bucketing,
and candidate scheduling.

The execution intervention is evaluated as a bundle; its individual
components are not causally isolated.

### Factorial Design

| Condition | Draft model | Execution |
|---|---|---|
| AR | None | Autoregressive reference |
| A | Original | Eager |
| B | Distilled | Eager |
| C | Original | Optimized |
| D | Distilled | Optimized |

### Measurement

Primary latency is measured through synchronized clean wall-clock
runs. Separate instrumented runs provide component-level GPU
execution measurements.

Measured latency includes prompt prefill and token generation.
Model loading, tokenization, warmup, and CUDA Graph initialization
are excluded from the primary steady-state latency metric.

## Main Results

### Fixed-Length Factorial Evaluation

300 prompts, three repetitions, four configurations,
and speculation length 4.

| Condition | Pooled latency (ms/token) | Speedup vs. A |
|---|---:|---:|
| A: Baseline speculative decoding | 28.080 | 1.000x |
| B: Knowledge distillation | 27.651 | 1.016x |
| C: Execution optimization | 18.393 | 1.527x |
| D: Combined optimization | 18.270 | 1.537x |

The combined configuration reduces pooled latency by 34.94%,
with a paired bootstrap 95% speedup confidence interval
of [1.521, 1.552].

Execution optimization accounts for most of the observed latency
reduction. The two interventions exhibit modest diminishing returns.

The reference for these speedups is baseline speculative decoding,
not standard autoregressive decoding.

### Speculation-Length Sensitivity

The original sweep finds that execution optimization shifts the
best tested pooled speculation length from 4 to 8.

A supplemental evaluation extends the optimized configurations
to speculation lengths 10, 12, and 16, repeating length 8 as
a within-allocation control.

No statistically supported pooled-latency improvement beyond
length 8 is observed. Length 16 produces statistically supported
performance deterioration on the tested workload.

The exact global optimum is not established.

### Empirical Latency Modeling

An empirical cost-and-progress model estimates latency using
prefix survival, candidate-generation cost, verification cost,
and finite-generation effects.

Relative to direct latency ridge regression, the predictive
prefix model reduces held-out latency MAE by approximately 29.3%.

However, predictive RMSE increases slightly, and the tested
adaptive prefix-policy confidence intervals include one.
Additional adaptive acceleration is not established.

The model is evaluated through prompt-grouped cross-validation
on the original speculation-length grid. It is not retrained
or evaluated on the supplemental grid.

### Numerical Correctness

All 4,500 matched eager-versus-optimized comparisons in the
original factorial and speculation-length experiments preserve
the exact generated token sequences.

Agreement with standard autoregressive decoding is approximately
98%, rather than universal.

The supplemental sweep also identifies gamma-dependent output
differences for an individual prompt.

These results establish observed output preservation, not a
universal numerical equivalence guarantee or semantic accuracy.

## Repository Structure

    speculative-decoding/
    ├── src/          # Model loading, inference and optimization
    ├── configs/      # Experimental and software configurations
    ├── experiments/  # Benchmark and experimental runners
    ├── analysis/     # Statistical analysis and empirical modeling
    ├── tests/        # Implementation validation
    ├── scripts/      # Environment and execution utilities
    └── docs/         # Scientific analysis and evidence manifests

Model weights, datasets, runtime logs, and large experimental
artifacts are stored outside Git.

## Scientific Documentation

See the [research documentation index](docs/README.md) for
experiment descriptions, scientific findings, limitations,
evidence manifests, and closure records.

## Reproducibility and Limitations

The principal experimental implementation is preserved through
source checksums, frozen configurations, and evidence manifests.

Primary conclusions apply to the tested model pair, hardware,
workload, precision, batch size, and greedy decoding protocol.

Statistical intervals quantify workload-level uncertainty through
paired prompt-cluster bootstrap resampling. They do not establish
variability across independent hardware allocations.

## Research Status

All planned computational experiments and statistical analyses
are complete. Experimental evidence has been preserved through
verified archives and documented checksums.

Final manuscript preparation is in progress.

## Author

Xiaowen Song

New York University
