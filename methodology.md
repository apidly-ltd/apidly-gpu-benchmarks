# Methodology

All figures come from one standalone script, [`scripts/bench.py`](scripts/bench.py) (suite `gpu-bench`, version 1; run through `scripts/run.sh`-style launch with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=4`). It needs Python 3 and a CUDA build of PyTorch, downloads no model weights, and is synthetic and deterministic.

## Fixed conditions

- One GPU only (CUDA device 0). Seed 1234. TF32 disabled for matmul and cuDNN; cuDNN benchmark mode off.
- Clocks and power limits are not locked: the figures are what a customer gets out of the box, after a 5 second settle.
- Each test warms up, then times a fixed number of iterations with CUDA events. The reported figure is derived from the **median iteration time**. A test that fails on a given GPU or driver is reported as an error, never filled in.
- Torch 2.5.1 (CUDA 12.4) and driver 580.x were used in the November 2026 runs; exact versions are recorded in each run's conditions.

## The five tests

| Test | Metric / unit | What is timed |
|---|---|---|
| `matmul-fp16` | `tflops` / TFLOPS | 8192 x 8192 x 8192 half-precision GEMM, 30 iterations, 5 warm-up. FLOPs = 2n^3. |
| `matmul-fp32` | `tflops` / TFLOPS | 4096 x 4096 x 4096 single-precision GEMM (TF32 off), 20 iterations, 5 warm-up. |
| `vram-copy` | `gb_per_s` / GB/s | Device-to-device copy of a 1 GiB FP32 tensor, 30 iterations, 3 warm-up. Bytes counted = read + write (2 GiB per copy). |
| `resnet50-infer` | `images_per_s` / images/s | ResNet-50 built in the script with random weights, FP16, batch 64, 224 x 224, channels-last, `inference_mode`, 30 iterations, 5 warm-up. |
| `transformer-fwd` | `tokens_per_s` / tokens/s | 12-layer decoder-shaped transformer (d_model 768, 12 heads, vocab 32000, about 124 M parameters, random weights), FP16, batch 8 x 512 tokens, causal mask, forward pass only, 20 iterations, 3 warm-up. Tokens = 8 x 512. |

## From runs to the published figure

A **run** is one launch of the suite on one server of that GPU class. A class was measured on 1 to 3 runs (the `runs` column). The published `value` is the **median across runs** of each run's figure (mean of the two middle values when the count is even), rounded to 3 decimals. `measured_date` is the latest run date for the class. Only single-GPU classes (`gpu_count` = 1) are included.

## Limits

- Few runs per class (1 to 3): treat differences of a few percent as noise; classes with one run have no run-to-run check.
- Synthetic, random-weight workloads at fixed shapes. They indicate relative speed, not the speed of your model.
- Only the fields above are published; no server identifiers, locations or prices are included, by design.
