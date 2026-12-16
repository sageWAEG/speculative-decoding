# Phase 6: Full Factorial Evaluation and Gamma Sensitivity

## 1. Experimental scope

Configurations:
A: original draft, eager execution.
B: hard-target distilled draft, eager execution.
C: original draft, static-cache CUDA Graph execution.
D: distilled draft, static-cache CUDA Graph execution.

Target: LLaMA-3.1-8B.
Draft: LLaMA-3.2-1B.
Hardware: A100 40GB.
Precision: FP16.
Batch size: one.
Decoding: greedy.
Output budget: 64 tokens.

## 2. E20: Full factorial evaluation

300 prompts, gamma 4, three repetitions,
four configurations, 3600 clean generations.

Pooled latency (ms/token):

| Condition | Estimate | 95% CI |
|---|---:|---:|
| A | 28.080068 | [27.596211, 28.606652] |
| B | 27.650986 | [27.153693, 28.188355] |
| C | 18.392916 | [18.056254, 18.741632] |
| D | 18.269637 | [17.922727, 18.640048] |

Primary factorial effects:

| Effect | Estimate | 95% CI |
|---|---:|---:|
| KD | 1.015518 | [1.006641, 1.024635] |
| Execution optimization | 1.526678 | [1.519193, 1.533614] |
| Optimization after KD | 1.513494 | [1.506050, 1.520283] |
| KD after optimization | 1.006748 | [0.997827, 1.015993] |
| Combined | 1.536980 | [1.521474, 1.552477] |

Combined latency reduction:
34.937347%, CI [34.274283%, 35.586795%].

KD after optimization is inconclusive under
the primary pooled objective.

Under equal-request mean latency, KD after
optimization achieves 1.018583 speedup,
CI [1.007323, 1.031110].

Full-benchmark combined mean-latency speedup:
1.503093, CI [1.463172, 1.544015].

## 3. Factorial interaction

I_add = (T_B - T_D) - (T_A - T_C).

I_mult = T_B * T_C / (T_A * T_D).

Full-benchmark pooled additive interaction:
-0.305803 ms/token,
CI [-0.402047, -0.211496].

Multiplicative interaction:
0.991364, CI [0.989178, 0.993499].

Both intervals exclude their null values.

Interventions exhibit complementary acceleration
with modest diminishing returns at gamma 4.

## 4. Robustness subsets

Common-correct 292 prompts:
Combined speedup 1.535790,
CI [1.519671, 1.551843].

Additional 270 prompts:
Combined speedup 1.532810,
CI [1.516199, 1.549070].

Both subsets preserve the negative additive
and multiplicative interaction direction.

The additional prompts exclude the focused
E18 workload, but are not an independently
held-out dataset.

## 5. E21: Gamma sensitivity

90 prompts, five gamma values, four conditions,
three repetitions, 5400 clean generations
and 5400 instrumented generations.

All completed within one GPU allocation.

Pooled latency (ms/token):

| Gamma | A | B | C | D |
|---:|---:|---:|---:|---:|
| 1 | 30.405748 | 30.357101 | 29.820318 | 29.685360 |
| 2 | 28.681454 | 28.331976 | 23.148060 | 22.979717 |
| 4 | 28.124011 | 27.583861 | 18.536387 | 18.115565 |
| 6 | 29.761295 | 28.918028 | 17.030488 | 16.543150 |
| 8 | 32.574832 | 30.956168 | 16.719174 | 15.985215 |

Best tested pooled gamma:
A=4, B=4, C=8, D=8.

Best tested mean gamma:
A=1, B=1, C=6, D=6.

Pooled bootstrap selection frequencies
for the best tested gamma:

A: 98.45%.
B: 99.60%.
C: 96.58%.
D: 100.00%.

Gamma 8 is the upper boundary of the tested grid.
No global optimality claim is made.

Best-to-best pooled speedup:
1.759376, CI [1.697212, 1.824123].

Best-to-best common-correct pooled speedup:
1.754112, CI [1.691600, 1.817260].

Maximum same-gamma combined speedup:
2.037810 at gamma 8,
CI [1.976422, 2.102839].

Best-to-best minima are retrospectively selected
on the evaluated workload.

## 6. Gamma-dependent interaction

| Gamma | Additive interaction | 95% CI |
|---:|---:|---:|
| 1 | 0.086310 | [0.027335, 0.144131] |
| 2 | -0.181135 | [-0.276816, -0.088615] |
| 4 | -0.119327 | [-0.294889, 0.061477] |
| 6 | -0.355929 | [-0.656847, -0.056388] |
| 8 | -0.884706 | [-1.399071, -0.408640] |

| Gamma | Multiplicative interaction | 95% CI |
|---:|---:|---:|
| 1 | 1.002939 | [1.000981, 1.004867] |
| 2 | 0.995052 | [0.992253, 0.997818] |
| 4 | 1.003578 | [1.000055, 1.007320] |
| 6 | 1.000290 | [0.996783, 1.003858] |
| 8 | 0.993943 | [0.988338, 0.999471] |

Interaction depends on gamma, workload,
and interaction scale.

Marginal intervals should be interpreted
cautiously because they are not adjusted
for multiple comparisons.

## 7. Bottleneck crossover

Target-minus-candidate stage share:

| Gamma | A | B | C | D |
|---:|---:|---:|---:|---:|
| 1 | 26.984 | 26.850 | 30.626 | 30.616 |
| 2 | -1.355 | -1.544 | 20.840 | 20.809 |
| 4 | -30.935 | -30.641 | 5.635 | 5.695 |
| 6 | -46.109 | -45.683 | -5.234 | -5.207 |
| 8 | -55.746 | -55.171 | -14.152 | -13.704 |

All 20 individual bootstrap intervals exclude zero.

The change in dominance is bracketed by gamma
1 and 2 for eager execution, and gamma 4 and 6
for optimized execution.

## 8. E22: Workload-dependent performance

9000 structured condition-trial records.

Execution optimization speedup decreases
across increasing input-length groups.

Context length, cache capacity, and domain
are correlated. Causal isolation is not claimed.

Short reference outputs favor smaller gamma.

The 87-prompt common-correct empirical oracle
provides additional pooled latency reductions:

A: approximately 6.31%.
B: approximately 6.18%.
C: approximately 4.44%.
D: approximately 2.95%.

The empirical oracle is retrospective and
potentially optimistic.

Reference output length is not available
before generation in deployment.

## 9. E23: Numerical correctness

E20 reference agreement:
3522/3600.

E21 clean reference agreement:
5292/5400.

E21 clean/profile agreement:
5400/5400.

Matched eager-versus-optimized output agreement:
4500/4500 across E20 and E21.

Cross-allocation gamma-4 output agreement:
1080/1080 comparisons.

Common-correct prompts:
E20: 292/300.
E21: 87/90 across all conditions and gammas.

Execution optimization introduces no observed
output discrepancies relative to the corresponding
eager speculative implementation.

Universal exact autoregressive equivalence
is not established.

Token agreement is not semantic task accuracy.

## 10. E24: Empirical cost-model dataset

Request records: 5400.
Iteration records: 79086.
Prefix-survival records: 252.

Single-iteration requests: 372.

Maximum decomposition error:
1.4210854715202004e-14.

Maximum prefix identity error:
8.881784197001252e-16.

Cached target-forward cost remains approximately
35.0-35.8 ms per iteration across tested settings.

Candidate-generation cost increases much more
slowly with gamma after optimization.

The aggregate-acceptance geometric plug-in
approximation underestimates observed progress
by approximately 54-56% at gamma 8.

For multiple-iteration requests:

S/N = P/N + C_cached/E.

P denotes excess initial-iteration cost,
not isolated prefill latency.

For single-iteration requests, cached cost
is undefined and the initial cost is retained.

Empirical progress identity:

E = sum_j Pr(A >= j) + E[B].

The identities reconstruct observed measurements.
Predictive accuracy has not yet been established.

## 11. E25: Statistical methodology

10000 paired prompt-cluster bootstrap resamples.
Seed 42.
Dataset-stratified resampling.
All conditions, repetitions and gamma values
retained within each sampled prompt cluster.

Individual percentile 95% intervals.
No multiplicity adjustment.

Intervals quantify workload-resampling uncertainty
conditional on measured experimental records.

No GPU-allocation-level uncertainty estimate.

Groups below ten prompts omit intervals.

## 12. Scientific conclusions

1. Draft execution optimization is the principal
   source of end-to-end acceleration.

2. Distillation provides smaller, workload-dependent
   benefits, especially at larger gamma.

3. Interventions remain complementary, but their
   interaction depends on workload and gamma.

4. Execution optimization changes the dominant
   execution stage and shifts the optimal tested
   speculation length toward larger values.

5. The execution optimization preserves all
   observed corresponding eager outputs.

6. Aggregate acceptance alone is insufficient
   to characterize empirical decoding progress.

## 13. Remaining limitations

Greedy decoding only.
Batch size one.
One target/draft model family.
A100 40GB hardware.
FP16 inference.
Graph initialization excluded from primary latency.
Graph intervention includes static caching,
replay and modified candidate scheduling.
Finite-precision AR discrepancies remain.
Gamma greater than 8 is untested.
Workload-adaptive gamma requires held-out evaluation.
The original stochastic extension is not evaluated
with the optimized implementation.

## 14. Phase 7 objective

Fit a predictive empirical cost-and-progress model.

Use prompt-grouped cross-validation.

Separate explanatory models with retrospective
features from deployable pre-generation predictors.

Compare against fixed gamma, domain-specific
gamma, and the retrospective empirical oracle.

Evaluate latency error, gamma accuracy,
latency regret, and held-out policy performance.

Prepare the final NeurIPS-format research report.
