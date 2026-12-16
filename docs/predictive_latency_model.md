# Phase 7: Predictive Cost-and-Progress Model

## 1. Objective

Explain and predict the latency of speculative decoding
under draft distillation and execution optimization.

Configurations A/B/C/D follow the frozen factorial design.

Tested gamma values: 1, 2, 4, 6, 8.

Primary prediction target: clean wall-clock ms/token.

## 2. Conventional model

Under constant conditional acceptance alpha,
full proposal lengths and one target-supplied token:

E_geo(gamma) = sum_{j=0}^gamma alpha^j.

L_geo(gamma) = (C_v + gamma*C_d) / E_geo(gamma).

Aggregate acceptance is not generally the constant
conditional acceptance probability.

E24 shows approximately 54-56 percent underestimation
of effective progress at gamma 8 when aggregate
acceptance is substituted into this approximation.

## 3. Empirical progress

Let A denote accepted candidate tokens.
Let B denote target-supplied tokens.
Let J denote emitted tokens.

J = A + B.

Define prefix survival:

q_j = Pr(A >= j).

Then:

E = sum_{j=1}^gamma q_j + E[B].

Position-dependent conditional survival:

p_j = Pr(A >= j | A >= j-1).

q_j = product_{t=1}^j p_t.

Conditional survival may incorporate both proposal
availability and conditional acceptance.

The empirical identity is descriptive. Predictive
performance requires held-out estimation.

## 4. Execution costs

Nonoverlapping stage costs:

C = C_candidate + C_target + C_other.

C_other includes target preparation and post-forward.

Nested draft-forward and CUDA Graph replay
measurements are not added again.

Initial candidate-cost hypothesis:

C_candidate = a + b*gamma.

Context-dependent extension:

C_candidate = a + b*gamma
                + c*log2(cache_capacity)
                + h*gamma*log2(cache_capacity).

Coefficients may depend on configuration.

Target verification cost is approximately constant
in E24, around 35.0-35.8 ms per cached iteration.

Compare constant and more flexible target cost models.

## 5. Finite-generation decomposition

For K > 1:

C_cached = sum_{k=2}^K C_k / (K-1).

P = C_first - C_cached.

E = N/K.

S/N = P/N + C_cached/E.

P is excess initial-iteration cost,
not isolated prefill latency.

For K = 1, cached cost is undefined.

## 6. Predictive request latency

Predict:

N_hat: output length.
E_hat: effective progress.
C_first_hat: first iteration cost.
C_cached_hat: cached iteration cost.
R_hat: clean-minus-instrumented request residual.

K_cached_hat = max(0, N_hat/E_hat - 1).

T_hat = C_first_hat
        + K_cached_hat*C_cached_hat
        + R_hat.

L_hat = T_hat/N_hat.

Predicted output length must remain within
the generation budget.

Predicted costs and progress require physically
reasonable bounds.

The clean/profile residual may be negative.

## 7. Optimal gamma

gamma_star = argmin_{gamma in Gamma} L_hat(gamma,x).

Under a differentiable steady-state approximation:

L = C/E.

L' = (C'*E - C*E') / E^2.

Interior stationary condition:

C'/C = E'/E.

For discrete gamma values, larger gamma is beneficial
when the relative progress gain exceeds the
relative iteration-cost increase.

Execution optimization reduces marginal candidate cost.
Distillation changes the effective progress curve.

## 8. Explanatory and predictive models

Explanatory models may use observed output length
and measured decoding characteristics.

Predictive models use only pre-generation features
from the held-out prompt.

No held-out acceptance rate, iteration count,
reference output length, measured latency,
or reference agreement may be used as a predictor.

Domain labels are available in this benchmark;
real deployment would require known or inferred labels.

## 9. Evaluation design

Use five prompt-grouped cross-validation folds,
stratified by dataset.

Keep all configurations, gamma values, and
repetitions for each prompt in the same fold.

Perform preprocessing and parameter estimation
using training folds only.

Any hyperparameter selection must avoid test-fold
information leakage.

Compare:

1. Training-fold best fixed gamma.
2. Training-fold domain-specific gamma.
3. Direct latency regression.
4. Interpretable cost-and-progress prediction.
5. Retrospective per-prompt empirical oracle.

Evaluate latency MAE, MAPE, gamma accuracy,
regret and measured held-out policy latency.

Report all-prompt results and a separately identified
common-correct evaluation subset.

Correctness-conditioned evaluation is retrospective,
not a deployable correctness guarantee.

## 10. Evidence

E21: 5400 clean and 5400 profiled generations.
E24: 5400 request records.
E24: 79086 iteration records.
E24: 252 prefix-survival records.

Primary input files:

results/factorial/analysis/e21_request_costs.csv
results/factorial/analysis/e21_iteration_costs.csv
results/factorial/analysis/e21_prefix_survival.csv

This document defines the proposed formulation.

Model fitting, cross-validation and policy evaluation
remain pending.

No additional GPU experiments are planned.
