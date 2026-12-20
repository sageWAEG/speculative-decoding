# Research Documentation

This directory records the experimental methodology, scientific
analysis, reproducibility metadata, and evidence-preservation
procedures for the speculative decoding project.

## Scientific Analysis

| Research stage | Documentation |
|---|---|
| Draft knowledge distillation | [Distillation analysis](distillation_analysis.md) |
| Execution optimization | [Optimization analysis](optimization_analysis.md) |
| Full factorial evaluation | [Factorial analysis](factorial_analysis.md) |
| Empirical model formulation | [Predictive latency model](predictive_latency_model.md) |
| Model fitting and policy evaluation | [Modeling analysis](modeling_analysis.md) |
| Extended speculation-length evaluation | [Supplemental analysis](extended_gamma_analysis.md) |

## Evidence Preservation

| Research stage | Manifest | Closure |
|---|---|---|
| Phase 4: Distillation | [Manifest](distillation_manifest.json) | [Closure](phase4_closure.json) |
| Phase 5: Optimization | [Manifest](optimization_manifest.json) | [Closure](phase5_closure.json) |
| Phase 6: Factorial evaluation | [Manifest](factorial_manifest.json) | [Closure](phase6_closure.json) |
| Phase 7: Empirical modeling | [Manifest](modeling_manifest.json) | [Closure](phase7_closure.json) |
| Supplemental gamma sweep | [Manifest](extended_gamma_manifest.json) | [Closure](extended_gamma_closure.json) |

## Implementation Decisions

- [Final distilled draft selection](final_draft_selection.json)
- [CUDA Graph feasibility](cuda_graph_feasibility.md)
- [Graph decoder correctness](graph_decoder_correctness.md)

## Reading Order

1. Distillation analysis.
2. Optimization analysis.
3. Factorial analysis.
4. Predictive latency model.
5. Modeling analysis.
6. Supplemental speculation-length analysis.

## Scope of Historical Documentation

The research documents preserve the decisions and findings available
at each experimental stage.

The original factorial evaluation and predictive modeling use
speculation lengths 1, 2, 4, 6, and 8.

The supplemental experiment evaluates optimized configurations
at speculation lengths 8, 10, 12, and 16. It does not replace the
original factorial experiment or retrain the predictive model.

Consequently, historical limitations should be interpreted relative
to the experimental scope of their respective documents.

## Evidence Access

Large experimental artifacts are maintained outside Git. Recorded
manifests contain evidence locations, checksums, and reproducibility
information. Closure records register the verified backup archives.

The original experimental sources and historical manifests are
retained to preserve reproducibility.
