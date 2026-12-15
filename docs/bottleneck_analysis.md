# Phase 3: Profiling-guided bottleneck analysis

## 1. Experimental evidence

Main component profiling:
results/profiling/component_sweep/component_sweep.json

SHA256:
a95bef3b5b8fa62958a5b00fa8069df96ec2cd2073e73734fe369b4634425121

Focused execution profiling:
results/profiling/execution_analysis/execution_analysis.json

SHA256:
dfdb9099330af55114360a8c26216d6f5d66f6d05e49deeee7c5d927565aed90

Backup:
phase3_profiling_20261215_055010.tar.gz

Backup SHA256:
58b04aa2a540b2164ef1f2a2ce04e455c2ace547d6832e5350f72df8e37833e8

The main sweep contains 450 clean and 450 instrumented
generations across 30 prompts, five speculation lengths
and three repetitions.

Focused profiling contains 36 attention measurements
and 12 representative GPU traces.

## 2. Stage-level bottleneck shift

Gamma | Candidate ms/token | Verification ms/token
1     | 11.153             | 19.665
2     | 14.509             | 14.163
4     | 18.848             | 9.965
6     | 22.577             | 8.347
8     | 25.983             | 7.408

Target verification dominates at gamma=1.

The two stages are approximately balanced at gamma=2.

Draft candidate generation dominates at gamma>=4.

At gamma=4, candidate generation represents 64.81%
of the measured stage subtotal, while target
verification represents 34.26%.

Draft forward calls represent approximately 93.79%
of the candidate generation interval.

## 3. Per-iteration scaling

Gamma | Cached draft ms | Cached verification ms
1     | 20.736          | 35.813
2     | 37.850          | 35.948
4     | 70.541          | 35.975
6     | 102.082         | 36.262
8     | 132.484         | 36.251

Cached candidate cost grows approximately linearly.

Cached verification cost remains approximately
36 ms per iteration over the measured range.

An endpoint-based descriptive approximation is:

Cd(gamma) = 4.77 + 15.96 * gamma
Cv(gamma) = 36

The predicted stage crossover is approximately 1.96.

These are workload-specific descriptive estimates,
not general complexity bounds.

## 4. First-iteration effects

First target forward intervals are approximately
13-14 ms longer than cached forward intervals.

The first iteration includes prompt prefill.

The difference is not an isolated measurement of
prefill latency.

## 5. Acceptance and useful generation progress

Gamma | Acceptance | Emitted tokens/iteration
1     | 0.876344   | 1.856637
2     | 0.826362   | 2.609453
4     | 0.720410   | 3.759857
6     | 0.630934   | 4.560870
8     | 0.562329   | 5.163265

Increasing gamma increases useful progress but also
increases unused candidate computation.

At gamma=4, GSM8K acceptance is substantially lower
than HumanEval and CNN/DailyMail on the selected
profiling workload.

This motivates improving draft-target agreement
through distillation.

## 6. Output-length dependence

Mean clean latency in ms/token:

Gamma | 1-8 tokens | 9-63 tokens | 64 reference tokens
1     | 65.3728    | 30.9745     | 30.9313
2     | 77.2291    | 31.3193     | 27.9412
4     | 101.9831   | 29.5086     | 27.4088
6     | 127.1169   | 31.0055     | 28.8783
8     | 153.0628   | 35.3209     | 31.7078

Short completions cannot amortize larger candidate
generation costs effectively.

Pooled clean latency is approximately equal at
gamma=2 and gamma=4.

The profiling subset deliberately oversamples short
and long completions, and is not representative of
the full benchmark.

The gamma=8 group includes a divergent output.

## 7. Target attention

Gamma | Attention fraction of target forward
1     | 0.506921
4     | 0.490714
8     | 0.462024

The attention measurements cover complete target
self-attention modules, not isolated SDPA kernels.

Target attention is an important component of
verification, but is not the largest measured
overall stage at gamma=4.

## 8. Operator-level characterization

Three long-output greedy traces show matrix
multiplication as the largest reported operator
self-CUDA category, approximately 55-59%.

Thousands of short multiplication, addition,
copying, concatenation and reduction operations
are also observed.

Efficient and flash attention have higher combined
reported operator fractions for CNN/DailyMail than
the other two representative traces.

Operator and kernel attribution can overlap.

Annotated profiler percentages above 100% are not
valid additive latency fractions.

The current tables do not establish whether
memory bandwidth or launch overhead dominates
clean draft execution.

## 9. Stochastic rejection sampling

Six stochastic traces contain 50 calls to
_speculative_sampling.

The sampling path differs from greedy acceptance.

Trace timings are diagnostic and must not be
treated as clean benchmark performance.

## 10. Instrumentation and correctness

Clean and instrumented sequences match in all
450 profiling pairs.

447 of 450 clean generations match the frozen
FP16 AR references.

The three mismatches occur for gsm8k:1300 at
gamma=8. All three repetitions generate 27 tokens
rather than the reference 64 tokens.

Pooled instrumentation overhead is approximately
0.74-1.10%.

Measured component intervals cover approximately
98.76-99.45% of the instrumented CUDA interval.

CUDA elapsed time is not necessarily active
GPU kernel execution time.

## 11. Optimization decision

The main optimization target is draft execution.

The first proposed implementation is draft-side
CUDA Graph acceleration, conditional on identifying
exploitable launch overhead and graph-compatible
cache handling.

A focused draft-side kernel fusion is the fallback
if graph execution is infeasible.

Quantization is excluded from the primary execution
optimization because it would confound numerical
precision and draft acceptance.

The primary factorial experiment retains gamma=4.

The optimal-gamma analytical model will be evaluated
during the final analysis phase.

No execution speedup from the proposed optimization
has yet been measured.
