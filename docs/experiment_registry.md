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
