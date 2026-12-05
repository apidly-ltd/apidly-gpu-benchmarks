#!/usr/bin/env bash
# Runs the GPU benchmark suite on this computer and prints the JSON result to stdout (progress to stderr). Licence: Apache-2.0.
# Usage: bash run.sh [path/to/bench.py]   Needs python3 with a CUDA build of PyTorch.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
PY="${1:-$HERE/bench.py}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >&2 || { echo '{"errors":["nvidia-smi failed"]}'; exit 2; }
sleep 5
exec "$(command -v python3 || command -v python)" "$PY" --budget "${BENCH_BUDGET:-240}"
