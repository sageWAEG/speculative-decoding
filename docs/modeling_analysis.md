# Phase 7: Empirical Model Fitting and Evaluation

## 1. Dataset

90 unique prompts.
5400 request-level records.
79086 iteration-level records.

Four factorial configurations.
Five speculation lengths.
Three repetitions.

Five prompt-grouped cross-validation folds,
stratified by dataset.

Each fold contains 72 training prompts and
18 held-out prompts.

All conditions, gamma values, and repetitions
of a prompt remain within the same fold.

## 2. Estimation method

Regularized ridge regression.
Fixed regularization alpha = 10.
Random seed = 42.
Scikit-learn version = 1.6.1.

No test-fold hyperparameter tuning.

The explanatory model uses observed output length.
The predictive model estimates output length from
pre-generation features.

## 3. Progress prediction

Held-out MAE:

| Model | Explanatory | Predictive |
|---|---:|---:|
| Geometric | 0.969910 | 1.416858 |
| Direct progress | 0.529483 | 0.953571 |
| Empirical prefix | 0.477142 | 0.905223 |

Empirical prefix prediction improves MAE and RMSE
relative to the tested progress baselines.

Predictive MAPE is approximately equal for the
geometric and empirical prefix estimators.

## 4. Latency prediction

Held-out MAE (ms/token):

| Model | Explanatory | Predictive |
|---|---:|---:|
| Direct latency | 11.054001 | 17.906626 |
| Empirical prefix | 4.693619 | 12.655430 |
| Direct progress | 5.672299 | 13.629092 |
| Geometric | 9.936426 | 19.103927 |
| Prefix constant target | 4.694393 | 12.657781 |

Held-out MAPE (percent):

| Model | Explanatory | Predictive |
|---|---:|---:|
| Direct latency | 36.092943 | 54.033819 |
| Empirical prefix | 12.999805 | 23.768301 |
| Direct progress | 15.995245 | 26.919492 |
| Geometric | 36.225582 | 58.492354 |
| Prefix constant target | 12.991082 | 23.753356 |

The empirical prefix model reduces latency MAE
by approximately 57.54 percent in the explanatory
setting and 29.33 percent in the predictive setting
relative to direct latency regression.

The constant-target approximation produces
nearly identical errors.

Formal statistical equivalence is not established.

## 5. Output-length uncertainty

Predictive output-length MAE: 20.810902 tokens.
RMSE: 24.511889 tokens.

The maximum generation budget is 64 tokens.

Predictive prefix latency errors by reference
output-length group:

| Output tokens | Prompts | MAE | Bias |
|---|---:|---:|---:|
| 1-16 | 19 | 44.790023 | -44.273366 |
| 17-32 | 6 | 3.289797 | -0.043710 |
| 33-48 | 10 | 2.746837 | -0.750733 |
| 49-64 | 55 | 4.377656 | 3.018943 |

The shortest-output group contributes approximately
74.7 percent of total absolute prediction error.

Output-length uncertainty is a plausible major
limitation, but its effect is not causally isolated
from other model-estimation errors.

## 6. Held-out policy evaluation

11520 selection records.
256 policy summaries.

Policies are evaluated using actual measured
latencies at the selected gamma.

Training-fold fixed gamma provides the baseline.

Common-correct 87-prompt pooled speedups:

| Policy | A | B | C | D |
|---|---:|---:|---:|---:|
| Fixed | 1 | 1 | 1 | 1 |
| Domain | 1.014567 | 1.012480 | 1.015488 | 1.006665 |
| Direct latency | 0.916170 | 0.911304 | 0.943079 | 0.934537 |
| Empirical prefix | 1.007028 | 0.993822 | 1.003050 | 0.996937 |
| Direct progress | 0.986431 | 0.979550 | 1.000000 | 1.000000 |
| Geometric | 0.937947 | 0.927272 | 0.804166 | 0.790032 |
| Prefix constant | 1.007350 | 0.996866 | 1.003050 | 0.996937 |
| Oracle | 1.067362 | 1.065870 | 1.046461 | 1.030396 |

Empirical prefix policy confidence intervals:

A: [0.989839, 1.023784].
B: [0.969367, 1.016577].
C: [0.996304, 1.010546].
D: [0.989787, 1.001995].

All intervals include 1.

No additional adaptive speedup is established.

Domain-specific selection performs best among
the tested deployable policies by pooled point
estimate in all four configurations.

The domain-specific C policy has an individual
interval excluding 1: [1.006226, 1.024517].

Policy intervals condition on frozen out-of-fold
selections without model refitting.

Intervals are exploratory and not adjusted
for multiple comparisons.

## 7. Explanatory policy

Common-correct average per-prompt regret:

| Configuration | Fixed | Predictive prefix | Explanatory prefix |
|---|---:|---:|---:|
| A | 15.903735 | 13.236656 | 4.975656 |
| B | 14.987617 | 16.977764 | 5.448434 |
| C | 9.603525 | 9.156638 | 3.194463 |
| D | 7.966211 | 8.164624 | 2.465807 |

The explanatory model uses observed output length.
It is not a deployable pre-generation policy.

These results support the importance of
finite-generation effects.

## 8. Final modeling conclusions

1. Prefix survival improves progress prediction
   relative to the tested geometric approximation.

2. Structured cost-and-progress estimation improves
   latency MAE relative to direct regression.

3. Cached target-forward cost can be approximated
   by a configuration-specific constant with
   negligible observed prediction-error changes.

4. Short-output prediction remains difficult.

5. Improved latency prediction does not necessarily
   imply better gamma-selection performance.

6. No statistically supported adaptive prefix-policy
   speedup is established.

7. Gamma 8 remains the recommended tested fixed
   setting for configuration D under the measured
   pooled-latency objective.

## 9. Limitations

Only 90 unique prompt clusters.
Known benchmark domain labels.
No independent external workload.
No additional hardware evaluation.
Greedy decoding only.
Gamma values above 8 remain untested.
Continuous approximation to iteration counts.
Reference output-length prediction is imperfect.
Retrospective oracle is sensitive to timing noise.
Common-correct evaluation conditions on outcomes.

The proposed model is an interpretable empirical
predictor, not a demonstrated universally optimal
adaptive decoding algorithm.

## 10. Evidence

Model fitting summary SHA256:
37d8080bc1cd61e30d7a2f5c69fa085df4d6b3629443d71002424a902a83960e

Model evaluation summary SHA256:
364c8bdb9deb9fad3efb28334c489d62189233aae9548a471314e5472bcfa495

All planned computational experiments are complete.
