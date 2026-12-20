# Supplemental Speculation-Length Analysis

## 1. Motivation

The original speculation-length sweep evaluated gamma values
of 1, 2, 4, 6, and 8. The optimized configurations achieved
their lowest observed pooled latency at gamma 8, which was
the upper boundary of the tested grid.

The supplemental experiment investigates whether increasing
speculation length beyond this boundary produces further
acceleration.

## 2. Experimental methodology

The supplemental experiment evaluates two configurations:

- C: Original draft with execution optimization.
- D: Hard-target distilled draft with execution optimization.

Experimental settings:

- Speculation lengths: 8, 10, 12, and 16.
- Same 90 prompts as the original speculation-length sweep.
- Three repetitions.
- 2,160 measured generations.
- Greedy decoding with FP16 inference.
- Batch size one.
- NVIDIA A100-SXM4-40GB.
- Maximum generation budget of 64 new tokens.
- Clean synchronized wall-clock latency.

Gamma 8 was repeated as a within-allocation control.
The original speculation-length experiment remains unchanged.

Statistical analysis uses 10,000 paired prompt-cluster
bootstrap replicates, stratified by workload domain.
All repetitions are retained within each sampled prompt.

## 3. Full-workload performance

| Gamma | C pooled | D pooled | C mean | D mean |
|---|---:|---:|---:|---:|
| 8 | 16.705 | 15.848 | 27.807 | 26.078 |
| 10 | 16.536 | 15.921 | 28.737 | 27.162 |
| 12 | 16.666 | 16.162 | 30.013 | 28.474 |
| 16 | 17.770 | 16.829 | 33.240 | 30.993 |

All latency values are expressed in milliseconds per
emitted token.

Condition C achieves its lowest observed pooled latency
at gamma 10, whereas condition D achieves its lowest
observed pooled latency at gamma 8.

Both configurations achieve their lowest equal-request
mean latency within the supplemental grid at gamma 8.

## 4. Common-correct workload

Eighty-eight of the 90 prompts match the autoregressive
reference across both configurations, all four speculation
lengths, and all three repetitions.

The following table reports pooled speedups relative to
gamma 8, with paired 95% bootstrap confidence intervals.

| Gamma | C speedup | C 95% CI | D speedup | D 95% CI |
|---|---:|---|---:|---|
| 10 | 1.0070 | [0.9910, 1.0237] | 0.9970 | [0.9842, 1.0109] |
| 12 | 0.9995 | [0.9759, 1.0242] | 0.9813 | [0.9599, 1.0050] |
| 16 | 0.9397 | [0.9092, 0.9722] | 0.9435 | [0.9134, 0.9776] |

Neither gamma 10 nor gamma 12 provides statistically
supported pooled-latency improvement over gamma 8.

Gamma 16 produces deterioration in both configurations,
with confidence intervals entirely below one.

Under equal-request mean latency, all tested values
above gamma 8 produce deterioration in both configurations.

The performance conclusions are consistent between
the full and common-correct workloads.

## 5. Knowledge distillation after execution optimization

On the common-correct workload, condition D achieves
the following pooled speedups relative to condition C.

| Gamma | Speedup | 95% CI |
|---|---:|---|
| 8 | 1.0453 | [1.0198, 1.0715] |
| 10 | 1.0349 | [1.0065, 1.0656] |
| 12 | 1.0263 | [0.9964, 1.0584] |
| 16 | 1.0495 | [1.0135, 1.0887] |

These results provide supplementary evidence that
hard-target distillation can contribute to performance
after execution optimization.

However, they do not establish that distillation changes
the optimal speculation length.

## 6. Output consistency

Two GSM8K prompts fail the common-correct criterion:

- gsm8k:1300
- gsm8k:552

Condition C exhibits gamma-dependent output differences
for gsm8k:1300. Its output at gamma 8 differs from the
outputs at gamma 10, 12, and 16.

Condition D preserves its observed generated token
sequences across all four tested speculation lengths,
but does not universally match the autoregressive
reference.

The causes of these discrepancies have not been isolated.

## 7. Scientific interpretation

Execution optimization makes longer speculation beneficial
within the original tested range. However, this benefit
does not continue indefinitely.

The supplemental experiment identifies a relatively flat
pooled-latency region near gamma 8 to 10, followed by
performance deterioration at larger speculation lengths.

This observation is consistent with the empirical
cost-and-progress framework: additional candidate
computation can eventually outweigh the verification
savings associated with longer accepted prefixes.

Gamma 8 is a reasonable fixed setting for the combined
configuration under the tested pooled-latency objective.

## 8. Limitations

- The precise global optimum has not been established.
- Results apply to the tested model pair, workload,
  hardware, decoding protocol, and discrete gamma grid.
- Confidence intervals estimate prompt-level uncertainty,
  not GPU-allocation or hardware variability.
- Exploratory confidence intervals are not adjusted
  for multiple comparisons.
- The common-correct analysis is conditional on observed
  autoregressive agreement.
- The supplemental experiment contains clean runs only
  and does not independently establish component-level
  causal mechanisms.
- The original and supplemental sweeps use separate
  allocations and different warmup procedures.
- The experiment does not validate an online adaptive
  speculation-length policy.

## 9. Reproducibility

Runner:
experiments/factorial/evaluate_extended_gamma.py

Statistical analysis:
analysis/analyze_extended_gamma.py

Figure generation:
analysis/plot_extended_gamma.py

Raw evidence:
results/factorial/e21b/

Figures:
figures/factorial/e21b/F23_extended_gamma_latency.pdf
figures/factorial/e21b/F24_extended_gamma_bootstrap.pdf

The original Phase 6 experiment and its closure remain
unchanged.
