# HPC Setup and Integration Validation

Validation date: December 13, 2026

## 1. Purpose

This document records the successful validation of the
hardware, software, pretrained checkpoints, and initial
generation pipeline for the speculative decoding research
project.

These measurements are setup diagnostics rather than
formal experimental benchmark results.

## 2. Hardware Environment

- Platform: NYU HPC
- GPU: NVIDIA A100-SXM4-40GB
- GPUs per inference process: 1
- Compute capability: 8.0
- Available GPU memory reported by PyTorch: 39.516 GiB
- BF16 support: Verified
- Batch size: 1

## 3. Software Environment

| Component | Version |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.7.1+cu126 |
| CUDA runtime | 12.6 |
| Transformers | 4.51.3 |
| Accelerate | 1.6.0 |
| Triton | 3.3.1 |
| PEFT | 0.15.2 |
| NumPy | 1.26.4 |
| pytest | 8.3.5 |
| Apptainer | 1.5.5 |

The project uses an isolated Conda environment inside
an Apptainer container with a dedicated ext3 overlay.

Model loading and inference were successfully performed
with the container overlay mounted read-only.

## 4. Pretrained Models

### Target

- Model: meta-llama/Llama-3.1-8B
- Revision: d04e592bb4f6aa9cfee91e2e20afa771667e1d4b
- Parameters: 8,030,261,248
- BF16 parameter memory: 14.958 GiB

### Draft

- Model: meta-llama/Llama-3.2-1B
- Revision: 4e20de362430cd3b72f300e6b0f18e50e7166e08
- Parameters: 1,235,814,400
- BF16 parameter memory: 2.302 GiB

### Compatibility

- Shared vocabulary verified
- Total vocabulary size: 128,256
- BOS token ID: 128000
- EOS token ID: 128001
- Padding token: EOS
- Padding side: Left
- Precision: BF16
- Device placement: cuda:0
- Configured attention implementation: SDPA
- Offline checkpoint loading: Passed

## 5. CPU Validation

All 23 automated unit tests passed.

Coverage includes:

- Configuration loading
- Configuration consistency
- Data type resolution
- Model-loading arguments
- Invalid input handling
- CUDA availability error handling
- Tokenizer configuration
- Tokenization and decoding

The reusable smoke-test script additionally passed:

- Syntax validation
- Command-line interface validation
- Performance comparison validation
- Token mismatch detection

## 6. GPU Memory Validation

| Stage | Allocated (GiB) | Reserved (GiB) | Free (GiB) |
|---|---:|---:|---:|
| Before loading | 0.000 | 0.000 | 39.098 |
| Target only | 14.958 | 14.961 | 24.137 |
| Target and draft | 17.259 | 17.754 | 21.344 |
| After AR generation | 17.267 | 17.766 | 21.241 |
| After SD generation | 17.267 | 17.770 | 21.237 |

Peak allocated memory:

- Autoregressive generation: 17.277 GiB
- Speculative decoding: 17.289 GiB

Both pretrained models and the tested short-sequence
generation workloads fit on a single A100 40GB GPU.

## 7. Initial Generation Experiment

### Configuration

- Prompt: The future of artificial intelligence is
- Input tokens: 7
- Generated tokens: 64
- Decoding strategy: Greedy
- Speculation length limit: gamma = 4
- Assistant token schedule: Constant
- Assistant confidence threshold: 0.0
- KV cache: Enabled
- Precision: BF16
- Attention implementation: SDPA
- Warm-up: 8 new tokens per method

### Preliminary Results

| Metric | Run 1 | Run 2 |
|---|---:|---:|
| AR latency (ms/token) | 34.1853 | 34.9682 |
| SD latency (ms/token) | 30.3034 | 32.0733 |
| Speedup | 1.1281x | 1.0903x |
| Latency reduction | 11.36% | 8.28% |
| Exact token equivalence | True | True |

Run 1 was performed interactively on node b-19-112.
Run 2 used the reusable smoke-test script on node b-19-58.

Both runs generated identical greedy token sequences
between autoregressive and assisted generation.

## 8. Reproduction

Enter the project container:

    bash scripts/enter.sh ro

Run CPU unit tests:

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        python -m pytest tests/ -v

Run the full integration smoke test from an active
A100 GPU allocation:

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        python -u -m scripts.smoke_test_models \
        --gamma 4 \
        --max-new-tokens 64

The smoke-test script automatically saves timestamped
JSON diagnostics under results/setup/.

## 9. Local Diagnostic Artifacts

- results/setup/initial_smoke_test.json
- results/setup/smoke_test_20261213_210138_614189.json

Raw diagnostic artifacts are excluded from Git.

## 10. Limitations

- Only one prompt was tested.
- Each run contains one timed measurement per method.
- AR was measured before SD.
- Both models were resident during AR.
- Actual speculative candidate lengths were not recorded.
- Acceptance rates were not measured.
- Component-level latency was not measured.
- SDPA's actual underlying CUDA kernels were not profiled.
- Greedy equivalence does not establish stochastic
  sampling distribution equivalence.
- Results do not constitute statistically validated
  benchmark evidence.

Formal benchmarking, latency profiling, draft
distillation, and execution optimization are addressed
in subsequent research phases.

## 11. Outstanding Infrastructure Checks

- Verify official GPU-hour accounting.
- Verify personal scratch storage quota.
- Perform appropriate offline overlay maintenance
  when the overlay is not mounted.
- Establish backup procedures for raw experiment results.

## 12. Validation Status

- Hardware environment: PASS
- Software environment: PASS
- Offline checkpoint loading: PASS
- CPU unit tests: PASS
- Single-GPU model pair loading: PASS
- Autoregressive generation: PASS
- Assisted generation: PASS
- Single-prompt greedy equivalence: PASS
- Reusable end-to-end GPU smoke test: PASS
