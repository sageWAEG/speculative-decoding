# Profiling-Guided Optimization of Speculative Decoding

A factorial study of draft distillation and execution efficiency.

## Research Configuration

- Platform: NYU HPC
- GPU: NVIDIA A100-SXM4-40GB
- Target: LLaMA-3.1-8B
- Draft: LLaMA-3.2-1B
- Precision: BF16
- Inference batch size: 1
- Speculation lengths: 1, 2, 4, 6, 8
- Primary speculation length: 4
- GPU budget: 200 GPU-hours

## Experimental Configurations

| Configuration | Draft | Execution |
|---|---|---|
| AR | None | Autoregressive |
| A | Original | Baseline |
| B | Distilled | Baseline |
| C | Original | Optimized |
| D | Distilled | Optimized |

## Research Phases

1. HPC environment setup
2. Baseline implementation
3. Latency profiling
4. Draft distillation
5. Execution optimization
6. Experimental evaluation
7. Analysis and NeurIPS-format report
