# Phase 5: Draft Execution Optimization

## 1. Research objective

Investigate whether draft execution optimization
reduces speculative decoding latency, changes the
dominant bottleneck, and compounds with knowledge
distillation.

The selected intervention is persistent static-cache
CUDA Graph candidate execution.

Target verification remains implemented by the
existing Hugging Face assisted decoding algorithm.

## 2. E16a: Isolated graph feasibility

36 trials, 2304 timed draft forward steps.

| Context | Dynamic eager ms | Graph ms | Speedup |
|---:|---:|---:|---:|
| 64 | 17.351643 | 4.361591 | 3.978283 |
| 256 | 17.516573 | 4.623952 | 3.788225 |
| 1024 | 17.600894 | 5.488313 | 3.206977 |
| 2048 | 17.358509 | 6.632417 | 2.617222 |

Graph-static argmax agreement: 768/768.

Both static methods reproduce one shared mismatch
at context 2048, timed index 38, across three
repetitions relative to dynamic eager.

Graph capture: approximately 133-136 ms.

Warmup plus capture: approximately 303-308 ms
in the E16a measurements.

See docs/cuda_graph_feasibility.md.

## 3. E16b: Persistent graph decoder

All 14 rollback, catch-up and graph reuse cases
passed across the original and hard-KD drafts.

All compared logits were exactly equal to their
static eager reference logits.

Maximum absolute logit difference: zero.

Cache addresses and graph identities remained
unchanged.

See docs/graph_decoder_correctness.md.

## 4. E17: Integration

120 clean and instrumented generation runs.

All reproduced the frozen autoregressive references.

Optimized original draft:
19.573202 ms/token.

Optimized distilled draft:
18.374873 ms/token.

Graph replay usage and clean/profile graph counts
were confirmed.

Persistent capacity buckets:
256, 512, 1024, 2048, 4096.

Total static KV-cache storage:
248 MiB per resident draft.

All 300 frozen evaluation prompts fit within the
selected capacities, including the output budget.

## 5. E18: Matched factorial evaluation

30 prompts, three repetitions per condition.

360 condition trials:
360 clean and 360 instrumented generations.

All 720 generations reproduce frozen references.

| Configuration | Pooled ms/token | Mean ms/token |
|---|---:|---:|
| A | 29.663526 | 58.166354 |
| B | 28.050725 | 54.862567 |
| C | 19.086432 | 40.944261 |
| D | 18.311054 | 39.150514 |

Configuration D achieves 54.611821 tokens/s.

## 6. Statistical analysis

E19 uses 10000 paired prompt-cluster bootstrap
replicates, stratified by dataset, seed 42.

All four conditions and three repetitions are
retained within each sampled prompt cluster.

Intervals are individual percentile 95% intervals
without multiplicity adjustment.

### Pooled speedups

| Comparison | Estimate | 95% CI |
|---|---:|---:|
| A to B | 1.057496 | [1.025903, 1.093738] |
| A to C | 1.554168 | [1.527796, 1.575755] |
| B to D | 1.531901 | [1.509698, 1.549832] |
| C to D | 1.042345 | [1.013338, 1.076730] |
| A to D | 1.619979 | [1.568936, 1.675965] |

Combined latency reduction:
38.270810%, CI [36.262549%, 40.332890%].

### Equal-request mean latency speedups

| Comparison | Estimate | 95% CI |
|---|---:|---:|
| A to B | 1.060219 | [1.021423, 1.117807] |
| A to C | 1.420623 | [1.348833, 1.518700] |
| B to D | 1.401324 | [1.332128, 1.499978] |
| C to D | 1.045817 | [1.011004, 1.099897] |
| A to D | 1.485711 | [1.384458, 1.636585] |

## 7. Factorial interaction

Additive interaction:

I_add = (T_B - T_D) - (T_A - T_C)

Multiplicative interaction:

I_mult = T_B * T_C / (T_A * T_D)

| Aggregation | Interaction | Estimate | 95% CI |
|---|---|---:|---:|
| Pooled | Additive | -0.837423 | [-1.277469, -0.424845] |
| Mean | Additive | -1.510041 | [-2.649959, -0.653063] |
| Pooled | Multiplicative | 0.985673 | [0.977329, 0.993820] |
| Mean | Multiplicative | 0.986415 | [0.977414, 0.994327] |

Both interventions provide complementary
improvements, with diminishing returns relative
to additive and multiplicative independence.

The interaction direction is supported by the
individual bootstrap intervals.

Distillation reducing redundant draft computation
is a plausible explanation for the interaction.

## 8. Bottleneck migration

| Configuration | Candidate share | Target share |
|---|---:|---:|
| A | 64.926% | 34.114% |
| B | 64.659% | 34.394% |
| C | 45.834% | 52.611% |
| D | 45.690% | 52.782% |

Target share minus candidate share:

| Configuration | Difference pp | 95% CI |
|---|---:|---:|
| A | -30.811959 | [-31.829738, -29.487799] |
| B | -30.265833 | [-31.238313, -29.013238] |
| C | 6.776513 | [5.730142, 8.061094] |
| D | 7.092370 | [6.004588, 8.431861] |

Candidate-stage speedups:

A to C: 2.215341, CI [2.157525, 2.265136].

B to D: 2.179523, CI [2.124688, 2.225692].

The measured dominant stage shifts from candidate
generation to target verification.

Target verification implementation is unchanged.

## 9. Domain effects

| Dataset | KD speedup | Graph speedup | Combined speedup |
|---|---:|---:|---:|
| CNN/DailyMail | 1.017392 | 1.462434 | 1.475616 |
| GSM8K | 1.098357 | 1.609417 | 1.726629 |
| HumanEval | 1.042913 | 1.570540 | 1.628855 |

| Dataset | Additive interaction | Multiplicative interaction |
|---|---:|---:|
| CNN/DailyMail | -0.291060 | 0.991765 |
| GSM8K | -1.676872 | 0.976758 |
| HumanEval | -0.491766 | 0.994456 |

Domain results are descriptive and use only ten
selected prompts per domain.

## 10. Prompt-level results

- KD faster than original: 25/30.
- Graph faster than original: 30/30.
- Combined faster than original: 30/30.
- Combined faster than graph: 23/30.
- Negative additive interaction: 24/30.

## 11. Numerical correctness

All focused E17 and E18 generations match the
frozen autoregressive references.

Universal exact equivalence is not established.

The static cache changes some draft predictions
relative to dynamic eager execution.

Consequently the optimization may alter proposal
and verification trajectories even when final
outputs remain identical.

Earlier Phase 2 and Phase 4 reference discrepancies
remain relevant limitations.

## 12. Optimization freeze

Freeze persistent static-cache CUDA Graph candidate
execution for configurations C and D.

C uses the original draft.

D uses the selected B1 hard-target distilled draft.

Do not change the frozen model weights.

Do not change the target verification implementation.

No additional execution optimization is planned
before the full factorial evaluation.

## 13. Limitations

- Purposively selected focused 30-prompt workload.
- One matched GPU allocation for E18.
- Confidence intervals do not capture allocation-level
  variability.
- Graph initialization excluded from steady-state
  primary latency.
- Static cache, graph replay and modified candidate
  scheduling jointly constitute the intervention.
- The optimized path currently supports greedy
  decoding only.
- Full benchmark generalization remains untested.
- Speculation-length sensitivity remains untested.
- No universal exact numerical equivalence claim.

## 14. Evidence

E16a source commit: 2437491
E16b source commit: f1e7e75
E17 source commit: 4b5005c
E18 source commit: c13a3f6

E19 analysis:
analysis/analyze_optimization.py

Scientific analysis:
results/optimization/analysis/scientific_analysis.json

Figures:
figures/optimization/

Figure visual inspection is deferred to final
report preparation.
