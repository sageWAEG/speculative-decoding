# Experiment Registry

## 1. Research objective

Investigate how draft-model knowledge distillation and
profiling-guided execution optimization, individually and
jointly, affect end-to-end speculative decoding latency
at batch size 1.

## 2. Research questions

- RQ1: Where are the primary speculative decoding
  latency bottlenecks, and how do they change with
  speculation length?
- RQ2: How does draft-model distillation affect
  acceptance behavior and end-to-end inference latency?
- RQ3: Can profiling-guided execution optimization
  reduce component-level and end-to-end latency?
- RQ4: How do distillation and execution optimization
  interact when combined?

## 3. Experimental conventions

- Primary decoding mode: greedy.
- Secondary decoding mode: stochastic.
- Primary speculation length: gamma = 4.
- Planned gamma sweep: 1, 2, 4, 6, 8.
- Inference batch size: 1.
- Target: LLaMA 3.1 8B.
- Original draft: LLaMA 3.2 1B.
- Precision: BF16.
- Primary hardware: single NVIDIA A100-SXM4-40GB.
- Primary metric: synchronized wall-clock milliseconds
  per generated token.
- Model loading, tokenization, input transfer, warm-up,
  and result serialization are excluded from measured
  generation latency.
- Prefill is included.
- CUDA event elapsed time is not equivalent to the sum
  of individual GPU kernel execution times.

## 4. Completed experiments

### E01-E03: Initial setup diagnostics

Artifacts:

- results/setup/initial_smoke_test.json
- results/setup/smoke_test_20261213_210138_614189.json

Runner for integrated smoke test:

- scripts/smoke_test_models.py

Results:

| Experiment | AR ms/token | SD ms/token | Speedup |
|---|---:|---:|---:|
| Initial smoke test | 34.1853 | 30.3034 | 1.1281x |
| Integrated smoke test | 34.9682 | 32.0733 | 1.0903x |

Both experiments verified greedy output equivalence.

Classification: setup diagnostics.

Limitations:

- Single prompt.
- One measured trial per method in each experiment.
- No acceptance statistics.
- No component-level profiling.
- Initial interactive runner was not saved independently.

These measurements are not dataset-level benchmark results.

### E04a: Target-only AR baseline validation

Artifact:

- results/baseline/ar_validation_20261214_010727_006015.json

Recovered runner:

- experiments/baseline/validate_ar.py

Original execution:

- Host: b-19-148
- Slurm job: 77535
- GPU: NVIDIA A100-SXM4-40GB
- Target only; no draft loaded.
- Greedy decoding.
- One prompt.
- Five measured repetitions.
- 64 generated tokens per repetition.
- Two warm-up runs of eight tokens.

Results:

| Metric | Value |
|---|---:|
| Mean latency (ms/token) | 34.34453859062501 |
| Median latency (ms/token) | 34.37612521875 |
| Standard deviation (ms/token) | 0.09823705989058282 |
| Latency CV (%) | 0.28603400692475306 |
| Mean throughput (tokens/s) | 29.11690160403211 |
| Peak allocated memory (GiB) | 14.975600719451904 |

Correctness:

- All five repetitions produced identical token sequences.
- All outputs matched the initial AR smoke-test reference.

Implementation subsequently validated and committed:

- 82e458d

Reproducibility status:

- Original experiment executed interactively.
- Standalone runner recovered retrospectively.
- Syntax and safe import verified.
- Historical configuration checks passed.
- Full GPU rerun not performed.

Classification: single-prompt baseline validation.

### E04b: Matched greedy AR/SD validation

Artifact:

- results/baseline/paired_validation_20261214_040402_196268.json

Recovered runner:

- experiments/baseline/validate_greedy.py

Original execution:

- Host: b-19-12
- Slurm job: 77658
- GPU: NVIDIA A100-SXM4-40GB
- Both models resident during AR and SD.
- Shared target model.
- Greedy decoding.
- Gamma = 4.
- One prompt.
- Five paired repetitions.
- Alternating execution order.
- 64 generated tokens per method per trial.

Results:

| Metric | AR | SD |
|---|---:|---:|
| Mean latency (ms/token) | 34.58113414062467 | 31.16346435937558 |
| Standard deviation (ms/token) | 0.33422697587722383 | 0.27688308580255533 |
| Mean throughput (tokens/s) | 28.919654281089763 | 32.09089597815134 |
| Latency CV (%) | 0.9665009091896325 | 0.888486217737389 |
| Peak allocated memory (GiB) | 17.277484893798828 | 17.28887414932251 |

Additional statistics:

- Ratio-of-means speedup: 1.109669122207874
- Mean paired speedup: 1.1096759287250813
- Paired speedup SD: 0.005995144421541694
- Latency reduction: 9.883047118556277%

Correctness:

- All five paired trials produced identical AR and SD
  token sequences.
- All outputs matched the original AR reference.

Reproducibility status:

- Original experiment executed interactively.
- Standalone runner recovered retrospectively.
- Historical configuration checks passed.
- Execution order verified.
- Historical statistics independently recalculated.
- All six recorded historical source hashes matched.
- Full GPU rerun not performed.

Classification: single-prompt paired baseline validation.

Limitations:

- No dataset-level generalization.
- Actual candidate lengths not measured.
- Acceptance statistics not measured.
- Component-level latency not measured.
- The observed speedup does not establish the underlying
  system bottleneck.

## 5. Automated correctness validation

| Test module | Passed tests |
|---|---:|
| tests/test_model_loading.py | 23 |
| tests/test_generation.py | 29 |
| tests/test_metrics.py | 19 |
| tests/test_autoregressive.py | 20 |
| tests/test_speculative.py | 20 |
| Total | 111 |

Complete regression suite runtime: 25.62 seconds.

The speculative correctness suite covers identical and
independently initialized draft models, greedy output
equivalence, gamma configuration, warm-up, input
compatibility, and generation metadata.

Stochastic argument propagation is tested, but statistical
distributional equivalence has not been established.

## 6. Completed stochastic experiment

### E20a: Preliminary stochastic execution validation

Artifact:

- results/baseline/stochastic_validation_20261214_052948_729344.json

Runner:

- experiments/baseline/validate_stochastic.py

Original execution:

- Git revision: a774e64d09d285b439b9db0400cf707b61456dc1
- Host: b-19-2
- Slurm job: 77729
- GPU: NVIDIA A100-SXM4-40GB
- Runner committed before execution.
- Both models resident during AR and SD.
- Gamma: 4.
- Temperature: 0.7.
- Top-p: 0.9.
- Configured top-k: 0.
- Seeds: [42, 123, 2026].
- Three paired trials.

Results:

| Metric | AR | SD |
|---|---:|---:|
| Mean latency (ms/token) | 34.0071939323 | 31.7004011667 |
| Latency SD (ms/token) | 0.0684861371 | 1.1106412865 |
| Latency CV (%) | 0.2013872042 | 3.5035559349 |
| Mean throughput (tok/s) | 29.4056224672 | 31.5706780519 |
| Peak allocated memory (GiB) | 17.2819204330 | 17.2926273346 |

Additional statistics:

- Ratio-of-means speedup: 1.0727685670
- Mean paired speedup: 1.0736787650
- Paired speedup SD: 0.0389737288
- Latency reduction: 6.7832493625%

Correctness:

- Both methods executed successfully.
- All measured generations produced 64 tokens.
- Same-method seed-42 reproducibility passed for AR and SD.
- Cross-method token equality is not required.
- Distributional equivalence was not tested.

Classification: preliminary stochastic execution validation.

Limitations:

- Single prompt and three seeds.
- Different sampled trajectories may affect latency.
- Effective internal sampling distributions not audited.
- No acceptance or rejection-resampling instrumentation.
- Not a dataset-level benchmark.
- Greedy and stochastic experiments used different allocations.

## 7. Planned evidence collection

| ID | Evidence | Status |
|---|---|---|
| E01 | Initial inference latency | Collected |
| E02 | GPU memory footprint | Collected |
| E03 | Initial greedy correctness | Collected |
| E04a | Target-only AR validation | Collected |
| E04b | Matched greedy AR/SD validation | Collected |
| E04c | Dataset-level baseline performance | Pending |
| E05 | Multi-prompt correctness | Pending |
| E06 | Latency across gamma values | Pending |
| E07 | Draft execution latency | Pending |
| E08 | Target verification latency | Pending |
| E09 | Acceptance-processing latency | Pending |
| E10 | GPU execution traces | Pending |
| E11 | Original draft acceptance distribution | Pending |
| E12 | Stochastic rejection-resampling overhead | Pending |
| E13 | Teacher response generation statistics | Pending |
| E14 | Distillation training and validation loss | Pending |
| E15 | Distilled draft acceptance behavior | Pending |
| E16 | Execution optimization correctness | Pending |
| E17 | Isolated optimization speedup | Pending |
| E18 | Factorial evaluation results | Pending |
| E19 | Bottleneck shifts after distillation | Pending |
| E20a | Stochastic execution validation | Collected |
| E20b | Extended stochastic evaluation | Pending |
| E21 | Interaction effects and uncertainty | Pending |

## 8. Reproducibility policy

For future formal experiments:

1. Save executable experiment code.
2. Record experimental settings.
3. Validate syntax and configuration.
4. Commit the experiment implementation.
5. Execute the experiment.
6. Save raw measurements and provenance.
7. Register the resulting evidence.
8. Preserve analysis and plotting scripts.

Original result artifacts must not be overwritten.

Historical runners reconstructed after execution must be
explicitly identified as retrospective reconstructions.

Experimental figures and reported measurements must be
derived from actual recorded data.

Raw artifacts and runner checksums are maintained in:

- docs/evidence_manifest.json

Large datasets, checkpoints, caches and profiling traces
are excluded from ordinary Git tracking.


---

## E11a: Pretrained acceptance instrumentation validation

Artifact: results/profiling/acceptance_validation_20261214_083340_617868.json

Runner: experiments/profiling/validate_acceptance.py

Execution revision: e91bd554e9bb0e732fedc820bc5eacd9e7255bc7

Hardware:

- Host: b-19-16
- Slurm job: 77870
- GPU: NVIDIA A100-SXM4-40GB

Configuration:

- Original pretrained target and draft.
- Gamma: 4.
- Batch size: 1.
- BF16 and SDPA.
- Maximum new tokens: 64.
- One greedy and three stochastic diagnostic cases.
- Stochastic seeds: 42, 123, 2026.
- Clean and instrumented generation for each case.

### Measured acceptance statistics

| Metric | Greedy | Stoch. 42 | Stoch. 123 | Stoch. 2026 |
|---|---:|---:|---:|---:|
| Proposed tokens | 67 | 68 | 68 | 73 |
| Accepted tokens | 45 | 47 | 46 | 45 |
| Unaccepted tokens | 22 | 21 | 22 | 28 |
| Emitted tokens | 64 | 64 | 64 | 64 |
| Target-supplied tokens | 19 | 17 | 18 | 19 |
| Verification iterations | 19 | 17 | 18 | 19 |
| Acceptance rate (%) | 67.1642 | 69.1176 | 67.6471 | 61.6438 |
| Mean candidate length | 3.5263 | 4.0000 | 3.7778 | 3.8421 |
| Mean accepted length | 2.3684 | 2.7647 | 2.5556 | 2.3684 |
| Effective tokens/iteration | 3.3684 | 3.7647 | 3.5556 | 3.3684 |
| Full acceptance rate (%) | 44.4444 | 58.8235 | 58.8235 | 42.1053 |

### Correctness

- All four clean/instrumented token comparisons passed.
- Greedy output matched the historical target AR reference.
- All three historical stochastic output trajectories matched.
- All acceptance accounting identities passed.
- All temporary hooks were restored.
- No ambiguous boundary iterations occurred.
- All 136 CPU regression tests passed before execution.

### Limitations

- Single prompt and single gamma.
- One diagnostic generation per case.
- Instrumentation introduces synchronization overhead.
- Instrumented latency is not a clean performance benchmark.
- Historical latency and current acceptance measurements
  were collected on different allocations.
- Historical output equality does not establish identical
  historical internal candidate trajectories.
- Distributional equivalence was not tested.
- Component-level latency remains unmeasured.


---

## E06/E11b: Controlled speculation-length sweep

Artifact: results/profiling/gamma_sweep_20261214_095558_943075.json

Runner: experiments/profiling/sweep_gamma.py

Execution revision: 10faef3c286888653412054e5fea884a379ddd34

Execution log:
logs/profiling/gamma_sweep_20261214_095057.log

Derived artifact manifest:
docs/gamma_sweep_derived_manifest.json

### Experimental design

- Single NVIDIA A100-SXM4-40GB.
- Original pretrained LLaMA-3.1-8B target.
- Original pretrained LLaMA-3.2-1B draft.
- Batch size one, BF16, SDPA.
- Greedy decoding with seed 42.
- Gamma in {1, 2, 4, 6, 8}.
- 64 generated tokens per measured generation.
- Five paired timing repetitions per gamma.
- Counterbalanced gamma execution positions.
- Approximately balanced within-pair method order.
- Both pretrained models resident.
- Separate instrumented acceptance diagnostic per gamma.

### Clean performance results

Latency units: milliseconds per generated token.
SD columns denote sample standard deviation.

| Gamma | AR mean | AR SD | SD mean | SD SD | Speedup | Latency reduction (%) | Faster trials |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34.808707 | 0.345763 | 33.850632 | 0.139907 | 1.028303 | 2.752402 | 5/5 |
| 2 | 34.707804 | 0.384861 | 33.243248 | 0.484219 | 1.044056 | 4.219674 | 5/5 |
| 4 | 34.836425 | 0.456183 | 31.501970 | 0.541200 | 1.105849 | 9.571748 | 5/5 |
| 6 | 34.699276 | 0.457513 | 35.676737 | 0.434284 | 0.972602 | -2.816948 | 0/5 |
| 8 | 34.755777 | 0.441231 | 37.091474 | 0.451996 | 0.937029 | -6.720314 | 0/5 |

### Acceptance results

| Gamma | Proposed | Accepted | Unaccepted | Acceptance (%) | Iterations | Tokens/iteration |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35 | 28 | 7 | 80.000000 | 36 | 1.777778 |
| 2 | 53 | 36 | 17 | 67.924528 | 28 | 2.285714 |
| 4 | 67 | 45 | 22 | 67.164179 | 19 | 3.368421 |
| 6 | 87 | 47 | 40 | 54.022989 | 17 | 3.764706 |
| 8 | 97 | 49 | 48 | 50.515464 | 15 | 4.266667 |

### Derived metrics

| Gamma | Derived iteration cost (ms) | Target iteration reduction (%) |
|---:|---:|---:|
| 1 | 60.178901 | 43.750000 |
| 2 | 75.984567 | 56.250000 |
| 4 | 106.111899 | 70.312500 |
| 6 | 134.312421 | 73.437500 |
| 8 | 158.256957 | 76.562500 |

Derived iteration cost combines clean generation
latency with separately measured iteration counts.
It is not direct component-level profiling.

### Correctness and reproducibility

- 25 clean paired trials completed.
- 50 clean generated outputs matched the AR reference.
- Five instrumented outputs matched the AR reference.
- All acceptance accounting checks passed.
- All instrumentation hooks were restored.
- All nine execution-source hashes matched.
- Independent statistics validation passed.
- Complete gamma-4 iteration records matched E11a
  across GPU allocations.

### Main preliminary result

Gamma 4 achieved the minimum measured SD latency
and maximum matched speedup.

Mean SD latency: 31.501970 ms/token.

Speedup: 1.105849x.

Latency reduction:
9.571748%.

Gamma 6 and gamma 8 were slower than matched AR
in every timing repetition.

### Derived outputs

- Nine PDF figure files.
- Nine PNG figure files.
- Five-row numerical CSV summary.
- Reproducible plotting implementation:
  analysis/plot_gamma_sweep.py.

### Limitations

- Single prompt and one timing allocation.
- Greedy decoding only.
- One acceptance diagnostic per gamma.
- Five repeated timings are not five independent workloads.
- No direct component-level latency measurements.
- Error bars describe sample standard deviation.
- The best gamma is specific to the tested configuration.
- Final visual inspection of figures remains pending.


---

## E22: Evaluation workload characterization

Artifact: results/evaluation/input_lengths_20261214_181342_154898.json

Execution revision: 02c7a6ed983deb6682359983c5910ccca147a9d0

Analysis implementation:
analysis/analyze_input_lengths.py

Plotting implementation:
analysis/plot_input_lengths.py

Derived artifact manifest:
docs/input_length_analysis_manifest.json

### Method

- CPU-only analysis.
- Pinned target tokenizer.
- Identical tokenizer arguments to the inference pipeline.
- All 12973 source records included.
- Original source text and formatting preserved.
- No model weights loaded.
- No truncation or sample selection.
- Linear percentile interpolation.

### Measured input token lengths

| Dataset | Records | Min | Mean | Median | SD | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| humaneval | 164 | 39 | 132.2927 | 118.00 | 64.3509 | 271.10 | 312.07 | 392 |
| gsm8k | 1319 | 27 | 63.6960 | 60.00 | 21.7746 | 107.10 | 129.00 | 190 |
| cnn_dailymail | 11490 | 70 | 859.2587 | 772.00 | 438.4913 | 1749.55 | 2140.00 | 3099 |

### Hypothetical context filtering

| Input cap | HumanEval excluded | GSM8K excluded | CNN/DM excluded |
|---:|---:|---:|---:|
| 128 | 68 (41.4634%) | 15 (1.1372%) | 11476 (99.8782%) |
| 256 | 11 (6.7073%) | 0 (0.0000%) | 11213 (97.5892%) |
| 512 | 0 (0.0000%) | 0 (0.0000%) | 8800 (76.5883%) |
| 1024 | 0 (0.0000%) | 0 (0.0000%) | 3352 (29.1732%) |
| 2048 | 0 (0.0000%) | 0 (0.0000%) | 198 (1.7232%) |
| 4096 | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) |

### Context validation

Shared configured model context limit: 131072.

Maximum measured input: 3099 tokens.

Maximum new tokens: 64.

Maximum possible sequence length: 3163.

Context-limit violations: 0.

### Configuration decision

Preserve complete prompts without truncation.
Enforce the shared model context limit.

Actual GPU memory feasibility will be checked
during a long-input inference pilot.

### Derived figures

- F15a: Per-domain input token-length histograms.
- F15b: Cross-domain token-length box plots.
- F15c: Empirical cumulative distributions.

### Limitations

This analysis describes the full source datasets,
not the final selected evaluation subsets.

Input length and domain are partially confounded.

No inference latency, acceptance, speedup,
or component costs were measured.


---

## E23: Deterministic evaluation workload selection

Execution revision:
a4ede130d48351eaa5bd9b5e8ceaa5f0c4555413

Original selection metadata:
data/eval/selection_metadata.json

Final dataset manifest:
docs/evaluation_dataset_manifest.json

Preparation implementation:
scripts/prepare_evaluation_subsets.py

Selection implementation:
src/evaluation_selection.py

Distribution analysis:
analysis/plot_evaluation_subsets.py

### Selection protocol

- Seed 42.
- Python random.Random.sample.
- Independent RNG initialization per dataset.
- Sampling without replacement.
- Preserve original source text.
- Retain lowest source index for exact duplicate prompts.
- No input truncation.
- Enforce the shared model context limit.
- No acceptance-based or latency-based sample filtering.

### Source accounting

Source records: 12973.

Exact duplicate exclusions: 2.

Context exclusions: 0.

Eligible records: 12971.

Selected prompts: 300, comprising 100 per dataset.

Globally distinct selected prompt hashes: 300.

### Measured selected workload

| Dataset | Eligible | Selected | Eligible mean | Selected mean | Relative difference | Selected tokens |
|---|---:|---:|---:|---:|---:|---:|
| humaneval | 164 | 100 | 132.292683 | 127.930000 | -3.297751% | 12793 |
| gsm8k | 1319 | 100 | 63.695982 | 63.780000 | +0.131905% | 6378 |
| cnn_dailymail | 11488 | 100 | 859.209088 | 902.850000 | +5.079196% | 90285 |

Total selected input tokens: 109456.

Maximum selected input length: 2180.

Maximum planned sequence length: 2244.

### Derived figures

- F15d: Eligible versus selected input-length ECDFs.
- F15e: Selected workload composition.

### Validation

Deterministic selection independently reproduced.

Independent descriptive statistics verified.

All frozen JSONL checksums verified.

No frozen evaluation records modified.

### Limitations

Input length alone does not establish inference cost.

Equal prompt counts do not imply equal computational workloads.

Sample means alone do not establish representativeness.

No GPU inference or distillation overlap checks performed.


---

## E23b: Final frozen benchmark validation

Parent evidence: E23.

Validation artifact:
results/evaluation/frozen_benchmark_validation.json

Validation manifest:
docs/evaluation_validation_manifest.json

Implementation:
src/evaluation_loader.py

Permanent tests:
tests/test_evaluation_loader.py

Validation runner:
scripts/validate_frozen_evaluation.py

### Validation results

- 45/45 new loader tests passed.
- 280/280 complete regression tests passed.
- All 300 frozen evaluation records loaded successfully.
- All 300 prompts independently retokenized.
- 109456 input tokens verified.
- Zero token-length mismatches.
- 300 input-token sequence SHA256 hashes established.
- Frozen dataset and original benchmark manifest unchanged.

### Execution provenance

Validation was performed using uncommitted implementation
files whose exact source checksums were recorded.

The subsequent Git commit preserves those implementation files.

### Completion status

Evaluation dataset preparation is complete.

GPU execution feasibility, target-output equivalence,
target reference generation, and distillation overlap
checks remain outstanding.

No model weights were loaded and no GPU inference
was performed during this validation.


---

## E24: Multi-domain numerical correctness investigation

### Evidence inventory

Numerical correctness manifest:
docs/numerical_correctness_manifest.json

General evidence manifest:
docs/evidence_manifest.json

Primary inference protocol:
configs/inference_protocol.yaml

Protocol amendment revision:
8164a12

| Evidence | Description | Execution revision | Status |
|---|---|---|---|
| E24 | Original BF16 multi-domain pilot | 2069a4c | Collected; correctness mismatches |
| E24b | BF16 repeatability | 2069a4c | Collected; mismatches reproduced |
| E24c | First-divergence target-score diagnostic | e9dc44e | Collected |
| E24c-repeat1 | Repeated score diagnostic | e9dc44e | Collected |
| E24c-repeat2 | Repeated score diagnostic | e9dc44e | Collected |
| E24d-1 | BF16 SDPA gamma-1 diagnostic | 98d7b57 | Collected |
| E24d-2 | BF16 eager gamma-4 diagnostic | 98d7b57 | Collected |
| E24e | FP16 SDPA gamma-4 diagnostic | d5e6058 | Collected |
| E24e-repeat | FP16 cross-node repeatability | d5e6058 | Collected |

### Experiment implementations

- experiments/baseline/multidomain_pilot.py
- experiments/baseline/diagnose_divergence.py
- experiments/baseline/diagnose_configuration.py

Evidence registration implementations:

- scripts/build_numerical_correctness_manifest.py
- scripts/build_evidence_manifest.py

Historical implementation checksums are recorded
separately from current runner checksums.

### Experimental purpose

Establish GPU memory feasibility for the selected
multi-domain evaluation workload and investigate
exact greedy output equivalence between target
autoregressive decoding and speculative decoding.

The investigation was extended after the original
pilot revealed reproducible output divergence.

### Diagnostic workload

Nine prompts selected from the frozen benchmark.

For each dataset, records were sorted by input-token
length and source index.

Zero-based ranks 0, 49 and 99 were selected.

| Dataset | Source index | Input tokens |
|---|---:|---:|
| HumanEval | 23 | 39 |
| HumanEval | 146 | 115 |
| HumanEval | 129 | 392 |
| GSM8K | 758 | 30 |
| GSM8K | 451 | 61 |
| GSM8K | 1209 | 167 |
| CNN/DailyMail | 3753 | 185 |
| CNN/DailyMail | 7574 | 868 |
| CNN/DailyMail | 9196 | 2180 |

Total input tokens: 4037.

The frozen benchmark inventory was not modified.

### Common experimental controls

- NVIDIA A100-SXM4-40GB.
- Batch size one.
- Pinned original target and draft checkpoints.
- Shared pinned target tokenizer.
- Greedy decoding.
- Seed 42.
- Maximum new tokens: 64.
- KV caching enabled.
- Constant speculation schedule.
- Both models resident during paired timing.
- Alternating AR-first and SD-first execution order.
- Separate untimed warm-up.
- Exact generated-token comparison.

### Numerical configuration results

| Evidence | Precision | Attention | Gamma | Exact pairs | AR matches original BF16 AR | SD matches original BF16 AR |
|---|---|---|---:|---:|---:|---:|
| E24 | BF16 | SDPA | 4 | 4/9 | 9/9 | 4/9 |
| E24b | BF16 | SDPA | 4 | 4/9 | 9/9 | 4/9 |
| E24d-1 | BF16 | SDPA | 1 | 5/9 | 9/9 | 5/9 |
| E24d-2 | BF16 | eager | 4 | 5/9 | 5/9 | 6/9 |
| E24e | FP16 | SDPA | 4 | 9/9 | 6/9 | 6/9 |
| E24e-repeat | FP16 | SDPA | 4 | 9/9 | 6/9 | 6/9 |

Exact equivalence is defined relative to the
autoregressive output under the same configuration.

Cross-precision reference preservation is a
separate measurement.

### Prompt-level equivalence

| Prompt | BF16 SDPA g4 | BF16 SDPA g1 | BF16 eager g4 | FP16 SDPA g4 |
|---|---|---|---|---|
| HumanEval/23 | No | Yes | No | Yes |
| HumanEval/146 | Yes | Yes | Yes | Yes |
| HumanEval/129 | No | No | No | Yes |
| GSM8K/758 | No | No | No | Yes |
| GSM8K/451 | Yes | Yes | Yes | Yes |
| GSM8K/1209 | No | No | No | Yes |
| CNN/DM 185 tokens | Yes | Yes | Yes | Yes |
| CNN/DM 868 tokens | No | No | Yes | Yes |
| CNN/DM 2180 tokens | Yes | Yes | Yes | Yes |

### First-divergence measurements

Zero-based generated-token positions.

| Prompt | BF16 SDPA g4 | BF16 SDPA g1 | BF16 eager g4 |
|---|---:|---:|---:|
| HumanEval/23 | 6 | Match | 6 |
| HumanEval/129 | 1 | 1 | 19 |
| GSM8K/758 | 31 | 31 | 36 |
| GSM8K/1209 | 2 | 3 | 2 |
| CNN/DM 868 tokens | 27 | 27 | Match |

Both original and repeated BF16 SDPA gamma-4
executions reproduced all AR and SD token sequences.

All five cross-method divergence positions reproduced.

### E24c: Detailed target-score evidence

Failing case: HumanEval/129.

Passing control: HumanEval/146.

Both methods reproduce historical outputs when
raw logits and processed scores are collected.

At generated-token index zero, both prompts exhibit
zero maximum absolute target-logit discrepancy over
128256 compared vocabulary entries.

At generated-token index one:

| Measurement | HumanEval/129 | HumanEval/146 |
|---|---:|---:|
| AR top-two margin | 0.0625 | 0.875 |
| SD top-two margin | 0.0625 | 0.875 |
| Maximum absolute logit difference | 0.125 | 0.1015625 |
| Mean absolute logit difference | 0.016207197681 | 0.017628896981 |
| Raw argmax agreement | No | Yes |
| Processed argmax agreement | No | Yes |

For HumanEval/129:

| Token ID | AR logit | SD logit |
|---|---:|---:|
| 674 | 15.1250 | 15.0625 |
| 308 | 15.0625 | 15.1250 |

AR emitted token 674.

SD emitted token 308.

Both emitted tokens agree with their respective
processed target-score argmax.

The immediate divergence mechanism is a target-logit
preference reversal.

The underlying kernel-level computational cause
has not been fully isolated.

All three score-diagnostic artifacts contain
identical recorded result summaries.

The three executions overlapped within one GPU
allocation and are not independent hardware replications.

### FP16 repeatability

Original FP16 execution:

- Host: b-19-5.
- Slurm job: 78413.
- Exact equivalence: 9/9.

Repeated FP16 execution:

- Host: b-19-7.
- Slurm job: 78444.
- Exact equivalence: 9/9.

All nine AR output sequences reproduced exactly.

All nine SD output sequences reproduced exactly.

All five original BF16 mismatches resolved.

No new cross-method mismatches observed.

Three FP16 AR outputs differ from their original
BF16 AR outputs.

### FP16 diagnostic performance

| Prompt | Original speedup | Repeated speedup |
|---|---:|---:|
| HumanEval/23 | 1.214446 | 1.213037 |
| HumanEval/146 | 1.495244 | 1.460722 |
| HumanEval/129 | 0.711012 | 0.732491 |
| GSM8K/758 | 1.113148 | 1.108812 |
| GSM8K/451 | 1.011556 | 1.010175 |
| GSM8K/1209 | 1.153546 | 1.152892 |
| CNN/DM 185 tokens | 1.462978 | 1.448436 |
| CNN/DM 868 tokens | 1.400590 | 1.407098 |
| CNN/DM 2180 tokens | 1.379759 | 1.367884 |

All FP16 paired timings preserve exact generated-token
equivalence on the diagnostic workload.

Eight prompts accelerated in both executions.

HumanEval/129 exhibited a slowdown in both executions.

These are diagnostic timings, not primary estimates
of full-benchmark performance.

### GPU memory feasibility

| Configuration | Maximum peak allocated GiB |
|---|---:|
| BF16 SDPA gamma 4 | 17.846049 |
| BF16 SDPA gamma 1 | 17.844159 |
| BF16 eager gamma 4 | 19.136119 |
| FP16 SDPA gamma 4 | 17.847214 |

All completed paired experiments fit within the
available A100 memory for the tested workload.

### Evidence validation

- Nine completed raw artifacts verified.
- 73 historical source checksum comparisons passed.
- 36 unique commit/source combinations verified.
- Six completed paired-workload executions.
- 108 paired diagnostic generations.
- 12 score-collection diagnostic generations.
- Both BF16 and FP16 repeatability checks passed.
- Three score-diagnostic result summaries reproduced.
- Nine E24 artifacts registered in the general manifest.
- Total registered raw evidence artifacts: 19.
- Cross-manifest provenance validation passed.

The earlier interrupted E24 attempt is outside the
completed-artifact inventory.

### Methodological amendment

Adopt FP16/SDPA for subsequent primary inference
experiments under protocol version 2.

Retain gamma 4 as the primary speculation length.

Preserve original checkpoint identities, tokenizer,
frozen prompts and historical BF16 evidence.

Define the primary correctness reference as target
autoregressive generation under FP16/SDPA.

Do not pool historical BF16 timings with primary
FP16 timing results.

The numerical configuration was selected using
nine frozen benchmark prompts.

Report results separately for:

- All 300 frozen prompts.
- The nine numerical diagnostic prompts.
- The remaining 291 previously unused prompts.

Do not resample the benchmark based on correctness
or performance.

The new protocol must be explicitly consumed by
subsequent primary inference runners.

### Remaining limitations

- Universal exact greedy equivalence is not established.
- FP16 equivalence has been tested on nine unique prompts.
- FP16 equivalence at other gamma values remains unverified.
- Distilled and optimized inference remain unverified.
- FP16 numerical-range behavior is not comprehensively tested.
- Only one original failing prompt received detailed score analysis.
- E24c retained score summaries rather than full logit vectors.
- E24c recorded runner-only source checksums.
- Attention and precision changes can alter target AR outputs.
- Detailed component-level timing remains unmeasured.
- The 64-token output limit is a controlled workload limit.
- Full task-level quality evaluation has not been performed.

### Derived scientific figures

Plotting implementation:
analysis/plot_numerical_correctness.py

Derived artifact manifest:
docs/numerical_correctness_derived_manifest.json

Generated figure families:

| Figure | Description |
|---|---|
| F16a | Original BF16 speedup and output correctness |
| F16b | Numerical configuration correctness matrix |
| F16c | First-divergence target-logit preference reversal |
| F16d | Argmax margin and numerical perturbation bound |
| F16e | FP16 cross-node speedup repeatability |
| F16f | Maximum peak allocated GPU memory |

Generated outputs:

- Six PDF figures.
- Six PNG figures.
- One numerical summary CSV with 54 rows.
- One derived artifact manifest.

Independent validation:

- Nine raw source artifact checksums verified.
- All 13 derived artifact checksums verified.
- Six PDF format checks passed.
- Six PNG integrity checks passed.
- All 54 execution/prompt identities verified.
- Source-to-CSV numerical agreement passed.
- Independent speedup recomputation passed.
- Configuration-specific correctness counts passed.

All 13 derived files and the derived manifest were
backed up outside scratch storage.

Backup directory:
~/research_backups/speculative-decoding/figures/numerical_correctness

Visual inspection remains pending.

The figures describe preliminary diagnostic evidence,
not final held-out benchmark performance.

The original numerical correctness manifest remains
unchanged as the historical source for this analysis.


## E25: Primary FP16 inference implementation validation

Status: Completed.

Runner:
experiments/baseline/validate_primary_inference.py

Raw artifact:
results/diagnostics/primary_inference_validation_20261215_012153_430747.json

Completed generations: 27.
Historical token matches: 27/27.
Historical decoded-text matches: 27/27.

Target-only AR versus paired AR: 9/9.
Paired AR versus paired SD: 9/9.

Classification: implementation diagnostic.
Not a primary performance benchmark.


## E05a: Frozen target AR references

Status: Completed.

Runner:
experiments/baseline/generate_references.py

Metadata:
results/references/reference_generation_metadata.json

Registered manifest:
docs/target_reference_manifest.json

Completed references: 300/300.
Historical diagnostic matches: 9/9.
Generated output tokens: 14,825.

All references use pinned target-only FP16 inference,
SDPA, batch size one and greedy decoding.

The references establish model-output equivalence
rather than task-level ground truth.


## E04c/E05b: Primary paired baseline evaluation

Status: Completed with preserved correctness mismatches.

Runner:
experiments/baseline/benchmark_primary.py

Raw artifact:
results/baseline/primary_gamma4/benchmark_gamma4.json

Registered manifest:
docs/primary_baseline_manifest.json

Configuration:
- Original target and original draft.
- FP16 inference.
- SDPA.
- Gamma=4.
- Batch size one.
- Both models resident.
- Three timing repetitions per prompt.
- 300 frozen prompts.
- Alternating paired execution order.

Completed pairs: 900/900.
Completed generations: 1,800.
AR reference matches: 900/900.
SD reference matches: 879/900.
Fully matching prompts: 293/300.

Primary unconditional speedup: 1.013750x.

Domain speedups:
- HumanEval: 1.143162x.
- GSM8K: 0.898990x.
- CNN/DailyMail: 1.025922x.

Maximum peak allocated GPU memory: 17.847214 GiB.

All seven divergent prompts remain in the raw evidence.

E04c and E05b share one execution and raw artifact.


### Derived analysis

Implementation:
analysis/analyze_primary_baseline.py

Output:
results/baseline/primary_gamma4/scientific_analysis.json

Figures:
- F17a: Primary latency, speedup and exact equivalence.
- F17b: Input/output-length-dependent speedup.
- F17c: Per-prompt speedup distributions.

Figure and derived evidence checksums are registered
in docs/primary_baseline_manifest.json.

Visual inspection remains pending.


## Phase 2 closure

Baseline implementation, numerical protocol selection,
frozen reference generation and primary benchmark
execution are complete.

The baseline establishes the motivation for component
profiling, draft distillation and execution optimization.

Residual numerical mismatches are documented rather
than excluded or concealed.

Future experiments retain the frozen prompt inventory
and compare against the established FP16 AR references.


## E07/E08/E09/E11: Multi-domain component profiling

Status: Completed.

450 clean and 450 instrumented speculative generations.

Thirty prompts, five speculation lengths and three
repetitions.

All 450 clean/profiled output sequences match.

Stage-level bottleneck shifts from verification
at gamma=1 toward draft generation at gamma>=4.

## E08b/E10/E12: Focused execution profiling

Status: Completed.

36 attention trials and 12 representative GPU traces.

Includes greedy execution and stochastic sampling.

## Phase 3 consolidated findings

Scientific analysis:
docs/bottleneck_analysis.md

Evidence and figure manifest:
docs/component_profiling_manifest.json

Optimal-gamma analysis plan:
docs/optimal_gamma_model.md

Primary optimization target: draft execution.

Proposed implementation: CUDA Graph acceleration,
subject to feasibility.

Fallback: focused draft-side kernel fusion.

No optimization performance claim has been established.
