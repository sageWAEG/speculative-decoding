# E16b: Persistent CUDA Graph Decoder

## Objective

Establish whether a persistent static KV cache and
reusable CUDA Graph can support logical rollback,
replacement tokens, eager catch-up and reuse across
different requests.

## Experimental configuration

- Original and hard-KD LLaMA-3.2-1B drafts.
- FP16, SDPA, batch size 1.
- Static cache capacity: 512 positions.
- Initial prefix length: 128 tokens.
- One graph capture per model.
- Static eager reference execution.
- Target model not loaded.

## Results

All 14 correctness cases passed.

For both original and distilled draft models:

- R0-R4: retain zero through four speculative inputs.
- R5: rollback followed by multi-token eager catch-up.
- R6: reset and reuse for a different request.

All compared logits were exactly equal.

Maximum absolute logit difference: 0.

Cache addresses and graph identities were preserved.

Logical cache lengths matched the references.

Each model executed:

- 50 graph decode calls.
- 8 eager append calls.
- 866 eager append tokens.
- 7 prefills.
- 6 rollbacks.
- 13 discarded cache positions.
- 7 cache resets.

## Initialization measurements

| Model | Warmup ms | Capture ms |
|---|---:|---:|
| Original | 3111.624 | 142.523 |
| Hard KD | 174.075 | 139.163 |

The first-model warmup is substantially longer.

Possible cold-start CUDA or library initialization
effects are not independently isolated.

The measured static KV-cache footprint is 16 MiB
per model at capacity 512.

## Interpretation

Persistent graph replay supports the tested logical
rollback and graph reuse operations without introducing
logit discrepancies relative to static eager execution.

This does not establish universal equivalence to
dynamic-cache execution or full speculative decoding.

The synthetic test sequences do not cover all
possible real-prompt or stopping-boundary behaviors.

## Decision

Proceed with integration into the existing Hugging
Face assisted decoding algorithm.

Preserve target verification and isolate the
optimization to draft candidate execution.

## Evidence

Source commit: f1e7e75

Implementation:
src/cuda_graph_decoder.py

Experiment:
experiments/optimization/test_graph_decoder.py

Artifact:
results/optimization/e16b/graph_decoder_correctness.json

Artifact SHA256:
59b22d5391ac0c44fdb5a618ad5049fe2e599e842c595afab23957de6e107801
