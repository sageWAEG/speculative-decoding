# Profiling-driven optimal speculation length

## Research question

Can component-level measurements predict the optimal
speculation length as a function of draft cost,
verification cost, acceptance behavior, context length,
output length, and execution overhead?

## Analytical model

Latency per token is approximated by:

L = P/N + (Cd + Cv + Ca + Co)/E

P: Additional first-iteration and initialization cost.
N: Generated output length.
Cd: Draft candidate-generation cost.
Cv: Target verification cost.
Ca: Acceptance or rejection-sampling cost.
Co: Remaining execution overhead.
E: Expected emitted tokens per iteration.

The theoretical constant conditional acceptance model is:

E = (1 - alpha^(gamma+1))/(1 - alpha)

This ignores EOS and finite-length boundary effects.

The empirical model should instead use observed
accepted-prefix survival probabilities and target-supplied
token counts.

## Preliminary measured relationships

Cached candidate-generation cost increases approximately
linearly with gamma over the tested range.

Cached target verification cost remains approximately
36 ms per iteration on the selected profiling workload.

Short outputs cannot amortize speculative overhead
as effectively as long outputs.

The preferred gamma depends on the latency aggregation
method and workload characteristics.

## Hypotheses

H09a: Reducing draft execution cost favors longer speculation.
H09b: Improving draft acceptance can favor longer speculation.
H09c: Reducing verification cost can favor shorter speculation.
H09d: Short expected outputs favor smaller gamma or AR.
H09e: Combined interventions can shift the optimal gamma.

These hypotheses remain subject to empirical testing.

## Evaluation

Use existing profiling observations to fit interpretable
component-cost and generation-progress models.

Evaluate latency prediction on disjoint prompt groups.

Report prediction error, optimal-gamma accuracy,
latency regret and correctness constraints.

Preserve gamma=4 for the primary factorial experiment.

Use gamma sensitivity measurements for secondary analysis.

Do not treat known reference output length as information
available to an online decoding policy.

## Scope

This is an analytical extension of the original
profiling-guided optimization research.

It does not require implementing a new adaptive
speculative decoding algorithm.

Complete the fitted model during Phase 7, after the
distillation, execution optimization and factorial results
are available.
