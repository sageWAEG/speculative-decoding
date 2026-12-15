# Phase 4: Draft Knowledge Distillation

Date: 2026-12-15

## Research question

Does aligning a small draft model with the frozen target
model improve speculative decoding acceptance and
end-to-end inference latency?

Does richer probability-distribution supervision
provide additional benefits over response-only
hard-target supervision?

## Model configurations

- A: Original LLaMA-3.2-1B draft.
- B1: LLaMA-3.2-1B distilled using hard-target
  response-only cross-entropy.
- B2: LLaMA-3.2-1B distilled using equal-weight
  hard-target CE and full-vocabulary forward KL.

The target and teacher are LLaMA-3.1-8B.

Both distilled models are merged into standalone FP16
models without runtime LoRA operations.

The three draft models have the same architecture
and 1,235,814,400 inference parameters.

## Training dataset

Source: Open-Orca/SlimOrca.

The reduced frozen dataset contains:

- 5,000 training prompts.
- 250 validation prompts.
- 427,937 training response tokens.
- 21,843 validation response tokens.
- 1,306,373 training sequence tokens.
- Maximum response length: 128 tokens.

Both methods use identical teacher response datasets.

Teacher responses were generated using FP16 greedy
autoregressive decoding.

Hybrid teacher logits were computed online using
a frozen BF16 teacher.

## Training methodology

Both methods initialize independently from the
original draft model.

Shared configuration:

- LoRA rank 16.
- LoRA alpha 32.
- LoRA dropout 0.05.
- Learning rate 2e-4.
- Effective batch size 32.
- Two scheduled epochs.
- Seed 42.
- 312 actual optimizer updates.
- BF16 training.
- FP32 adapter merge followed by FP16 export.

Hard KD uses micro-batch 8 and accumulation 4.
Hybrid KD uses micro-batch 4 and accumulation 8.

Hard KD selects checkpoint 312.
Hybrid KD selects checkpoint 150.

The hybrid objective is:

L = 0.5 CE + 0.5 KL(teacher || student).

The full vocabulary of 128,256 tokens is used.
Teacher and student distributions are computed at
supervised response positions only.

## Computational cost

Hard KD training runtime: 392.1427 seconds.

Hybrid KD training runtime: 1008.1434 seconds.

Hybrid training requires approximately 2.57 times
the measured training runtime of hard KD.

Hard KD peak allocated memory: 10.1438 GiB.

Hybrid KD peak allocated memory: 18.2296 GiB.

The retained teacher dataset represents approximately
4.203 GPU-hours of generation time.

These are measured computation times, not total
Slurm allocation costs.

## E15: Hard KD comparison

Workload: 30 selected prompts, three repetitions,
gamma 4, A100 40GB, greedy decoding, batch size 1,
FP16 inference, 64 maximum generated tokens.

Results:

- Original acceptance: 72.041%.
- Hard KD acceptance: 77.036%.
- Original pooled latency: 30.0503 ms/token.
- Hard KD pooled latency: 28.3853 ms/token.
- Pooled speedup: 1.058658x.
- Pooled latency reduction: 5.5408%.
- Both conditions match the frozen reference in
  all 90 paired trials.

## E15b: Three-way comparison

Same 30-prompt workload and inference protocol.

540 generation runs completed, consisting of
270 clean and 270 instrumented generations.

| Metric | Original | Hard KD | Hybrid KD |
|---|---:|---:|---:|
| Acceptance (%) | 72.0410 | 77.0363 | 75.3623 |
| Effective progress | 3.75986 | 3.91418 | 3.82847 |
| Verification iterations | 837 | 804 | 822 |
| Proposed tokens | 3219 | 3057 | 3105 |
| Accepted tokens | 2319 | 2355 | 2340 |
| Unaccepted proposals | 900 | 702 | 765 |
| Emitted tokens | 3147 | 3147 | 3147 |
| Pooled latency | 29.35135 | 28.05597 | 28.63099 |
| Mean generation latency/token | 57.88475 | 55.18819 | 54.25459 |
| Reference matches | 90/90 | 90/90 | 90/90 |

Latency measurements are in milliseconds per token.

Hard KD versus original:

- Acceptance improvement: 4.9953 percentage points.
- Pooled speedup: 1.046171x.
- Pooled latency reduction: 4.4134%.

Hybrid KD versus original:

- Acceptance improvement: 3.3213 percentage points.
- Pooled speedup: 1.025160x.
- Pooled latency reduction: 2.4543%.

Hybrid KD versus hard KD:

- Acceptance change: -1.6740 percentage points.
- Pooled latency increases by 2.0495%.
- Mean per-generation latency decreases by 1.6917%.

## Domain-level results

| Domain | A acceptance | B1 acceptance | B2 acceptance |
|---|---:|---:|---:|
| HumanEval | 81.6568% | 85.0610% | 85.0610% |
| GSM8K | 54.5657% | 62.1027% | 59.2417% |
| CNN/DailyMail | 88.1119% | 89.3617% | 88.0702% |

| Domain | A pooled latency | B1 pooled latency | B2 pooled latency |
|---|---:|---:|---:|
| HumanEval | 26.57761 | 25.77064 | 25.78872 |
| GSM8K | 34.98894 | 32.22096 | 33.49028 |
| CNN/DailyMail | 26.18734 | 25.98216 | 26.40803 |

Hard KD achieves the strongest pooled acceptance
improvements, particularly on GSM8K.

Hybrid KD has the lowest equal-request-weighted
mean latency in E15b, whereas hard KD has the lowest
token-pooled latency.

The preferred draft therefore depends on the
performance aggregation metric.

## Execution bottleneck

Candidate generation remains the dominant measured
component in all three configurations.

Candidate stage shares:

- A: 64.6339%.
- B1: 64.4526%.
- B2: 64.3419%.

Target verification shares:

- A: 34.4879%.
- B1: 34.6766%.
- B2: 34.7772%.

Distillation reduces absolute execution costs,
primarily by improving useful decoding progress,
but does not substantially change the dominant
bottleneck at gamma 4.

This motivates subsequent draft-side execution
optimization.

Draft forward time is nested within candidate
generation time and must not be added to it.

## Reproducibility

The original and hard KD acceptance statistics,
proposed and accepted token counts, and verification
iteration counts reproduce exactly across E15 and E15b.

Hard KD produces pooled latency reductions of
4.41% and 5.54% in the two matched executions.

This observed range is not a statistical
confidence interval.

Timing variation reinforces the importance of
fresh matched measurements in the factorial study.

## Statistical methodology

Use paired prompt-level bootstrap resampling.

All repetitions and configurations belonging to
one prompt remain grouped.

Resampling is stratified by evaluation domain.

Use 10,000 bootstrap replicates with seed 42
and 95% percentile confidence intervals.

The analysis script reports both pooled latency
and mean per-generation latency.

Confidence intervals are conditional on the
purposively selected evaluation workload.

See distillation_manifest.json for the full
computed statistical analysis.

## Scientific conclusions

1. Both KD variants improve overall draft
   acceptance relative to the original model.

2. Hard KD provides the strongest pooled
   acceptance and throughput improvements.

3. Hybrid KD does not uniformly outperform
   hard-target distillation.

4. More sophisticated distribution supervision
   does not guarantee better greedy speculative
   decoding performance.

5. Distillation effectiveness is workload-dependent
   and sensitive to latency aggregation.

6. Candidate generation remains the dominant
   bottleneck after either distillation method.

7. All tested E15/E15b outputs match their frozen
   target reference. This is not a universal
   exact-equivalence guarantee.

## Limitations

The 30 prompts are purposively selected rather than
a representative random sample of the benchmark.

Hard and hybrid KD use different micro-batches
and checkpoint-selection objectives.

The selected checkpoint steps differ.

The hybrid teacher logits are BF16 while the
original teacher response labels were produced
under the FP16 generation protocol.

The comparison is therefore an ablation of
trained KD variants rather than a strictly
isolated comparison of loss functions.

The observed validation-loss discrepancies after
checkpoint restoration remain unexplained.

Selected and exported adapter checksums agree
for both models.

The validation losses of the two KD methods are
not directly comparable because their objectives
differ.

No claim is made that hard KD is universally
superior to soft-logit distillation.

## Final factorial model selection

Status: PENDING.

E15 and E15b have already been inspected.

Do not select a final distilled model solely
from these frozen evaluation results.

Use the existing 250-prompt validation dataset
as a separate development workload.

Require correctness agreement with a fresh
target reference, then prefer lower pooled
latency as the development selection criterion.

Record mean per-generation latency as an
additional metric, without changing the
original factorial study's primary metric.

Once selected, freeze the distilled model
for configurations B and D.

No further KD training is planned.

## Evidence artifacts

- results/distillation/student_training_summary.json
- results/distillation/student_training_history.json
- results/distillation/student_merge_summary.json
- results/distillation/e15/distillation_evaluation.json
- results/distillation/hybrid/student_training_summary.json
- results/distillation/hybrid/student_training_history.json
- results/distillation/hybrid/student_merge_summary.json
- results/distillation/e15b/kd_variant_evaluation.json
- results/distillation/analysis/scientific_analysis.json
- docs/distillation_manifest.json

Analysis source:
analysis/analyze_distillation.py

Experiment source through E15b:
Git commit efd2e0c.

Phase 4 closure requires evidence preservation,
figure inspection, and a recorded draft selection.

## Final E15b statistical results

Paired prompt-level bootstrap, 10,000 replicates,
seed 42, stratified by domain.

### Pooled latency speedup

| Comparison | Estimate | 95% CI |
|---|---:|---:|
| A -> B1 | 1.046171 | [1.014197, 1.082451] |
| A -> B2 | 1.025160 | [0.995064, 1.061972] |
| B1 -> B2 | 0.979916 | [0.955672, 1.005380] |

### Mean per-generation latency speedup

| Comparison | Estimate | 95% CI |
|---|---:|---:|
| A -> B1 | 1.048861 | [1.011151, 1.103236] |
| A -> B2 | 1.066910 | [1.012248, 1.143917] |
| B1 -> B2 | 1.017208 | [0.987218, 1.056871] |

### Acceptance improvement (percentage points)

| Comparison | Estimate | 95% CI |
|---|---:|---:|
| A -> B1 | 4.995304 | [1.897463, 8.381277] |
| A -> B2 | 3.321312 | [0.344707, 6.942595] |
| B1 -> B2 | -1.673991 | [-4.273725, 1.243430] |

### Interpretation

Hard-target KD provides evidence of improved pooled
latency, mean per-generation latency, acceptance,
and effective decoding progress relative to A.

Hybrid KD provides evidence of improved acceptance
and mean per-generation latency relative to A.
Its pooled speedup interval includes 1.

The direct hard-versus-hybrid comparisons do not
establish superiority of either method.

Hard KD has the stronger pooled performance point
estimate, while hybrid KD has the stronger
mean per-generation latency point estimate.

These are individual, unadjusted percentile
bootstrap intervals, conditional on the selected
30-prompt workload.

### Prompt-level latency heterogeneity

- A -> B1: 18 faster, 12 slower.
- A -> B2: 16 faster, 14 slower.
- B1 -> B2: 11 faster, 19 slower.

Do not treat repeated generations as independent
prompts or generalize these findings beyond the
evaluated workload without further evidence.

## Evidence preservation checkpoint

Scientific analysis and initial evidence inventory
committed at d82d243.

Six primary artifact checksums verified.

Evidence inventory: 525 files, 4.797781 GiB.

Portable backup:
phase4_distillation_20261215_202432.tar.gz

Archive size: approximately 95 MB.

Archive integrity and SHA256 verification passed.

The archive preserves both selected adapters,
teacher response datasets, raw E15/E15b records,
scientific analysis, figures and logs.

Full merged model weights remain in scratch.

Final model selection and final evidence inventory
update remain pending E15c.

## E15c development evaluation and final model selection

The development evaluation used 250 existing validation
prompts, with fresh FP16 autoregressive target references.

A total of 750 generation runs completed.

Neither distilled model satisfied the original strict
250/250 exact-reference eligibility requirement.

### Development results

| Metric | Hard KD | Hybrid KD |
|---|---:|---:|
| Exact reference matches | 239/250 | 240/250 |
| Pooled latency (ms/token) | 30.474043 | 30.416991 |
| Mean latency (ms/token) | 33.048212 | 33.413492 |
| Total emitted tokens | 12457 | 12457 |

The models produced identical output sequences on
249 of 250 prompts.

Ten mismatches were shared by both models, one occurred
only in hard KD, and none occurred only in hybrid KD.

There were 239 common-correct prompts.

Four shared mismatches changed output length.

The shared divergences suggest a common verification
or numerical mechanism, but their precise cause
has not been established.

### Paired development bootstrap

10,000 paired prompt-level bootstrap replicates,
seed 42, percentile 95% confidence intervals.

| Population | Metric | B1/B2 speedup | 95% CI |
|---|---|---:|---:|
| All 250 | Pooled | 1.001876 | [0.993704, 1.010237] |
| All 250 | Mean | 0.989068 | [0.969230, 1.005629] |
| Common-correct 239 | Pooled | 1.002443 | [0.994019, 1.010974] |
| Common-correct 239 | Mean | 0.988971 | [0.968614, 1.006743] |

No interval establishes a clear latency advantage
for either distilled variant.

The development prompts were also used for checkpoint
selection, so they are not an independent test set.

Only one timing repetition was used per prompt.
The bootstrap does not capture allocation-level
timing variation.

### Final model-selection decision

Select B1, the hard-target distilled draft, for
configurations B and D.

This is an explicitly post-hoc parsimony decision
because the original strict eligibility rule failed.

Hard KD is selected for its lower training cost,
simpler objective, continuity with the original
research treatment, and absence of an established
hybrid performance advantage on development data.

This decision does not establish that hard KD
is statistically superior or universally preferable.

The original E15c null selection is preserved.

See docs/final_draft_selection.json for the frozen
model identity and complete selection rationale.

Hybrid KD remains a completed scientific ablation.

No further KD training or evaluation experiments
are planned before execution optimization.

### Correctness policy for subsequent experiments

Report all evaluated prompts and their exact
reference agreement.

Also report performance on the common-correct
subset shared across factorial configurations.

Do not silently discard divergent prompts.

Do not claim universal exact greedy equivalence.

### Development evidence

Evaluation:
results/distillation/development_selection/development_selection.json

Analysis:
results/distillation/development_selection/development_analysis.json

Analysis source:
analysis/analyze_development_selection.py

