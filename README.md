---
license: cc-by-4.0
pretty_name: Apidly GPU benchmarks (November 2026)
language: [en]
tags: [gpu, benchmark, performance, tflops, resnet-50, transformer, inference]
size_categories: [n<1K]
task_categories: [other]
configs:
  - config_name: default
    data_files: data/benchmarks-2026-11.csv
---

# Apidly GPU benchmarks, November 2026

[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](./LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](./LICENSE-DATA.txt)
[![Docs](https://img.shields.io/badge/docs-apidly.com-informational)](https://apidly.com/docs)

![Transformer tokens per second across the measured GPU classes](./chart-transformer-tokens-per-second.png)

**Quickstart (30 seconds, offline):**

```bash
git clone https://github.com/apidly-ltd/apidly-gpu-benchmarks && cd apidly-gpu-benchmarks
python3 scripts/validate.py   # prints: OK: 65 rows
python3 -c "import csv; print(next(csv.DictReader(open('data/benchmarks-2026-11.csv'))))"
```

Measured performance of 13 GPU classes on five synthetic tests, published by [APIDLY LTD](https://apidly.com) as the same figures shown on the "measured performance" section of its GPU pages. Runs took place on 21 and 22 November 2026.

## Files

- `data/benchmarks-2026-11.csv` and `.json`: 65 rows (13 classes x 5 tests).
- `methodology.md`: exactly how each test runs.
- `scripts/bench.py`, `scripts/run.sh`: the harness (Apache-2.0). `scripts/export.py`: builds the data files. `scripts/validate.py`: schema check (`python3 scripts/validate.py`).

## Columns

`gpu_class`, `gpu_count`, `test`, `metric`, `value` (median across runs), `unit`, `measured_date` (latest run of the class), `runs` (launches behind the median).

## Medians per GPU class

| GPU class | Runs | FP16 TFLOPS | FP32 TFLOPS | ResNet-50 img/s | Transformer tok/s | VRAM copy GB/s |
|---|---:|---:|---:|---:|---:|---:|
| GTX 1070 | 2 | 5.42 | 5.15 | 299 | 13886 | 202 |
| GTX 1080 Ti | 2 | 6.66 | 8.46 | 493 | 21581 | 356 |
| RTX 2060 | 3 | 28.08 | 6.36 | 1237 | 67308 | 280 |
| RTX 2080 Ti | 2 | 55.79 | 12.21 | 2321 | 124995 | 532 |
| RTX 3060 | 2 | 25.18 | 6.83 | 976 | 48177 | 337 |
| RTX 3060 Ti | 1 | 34.12 | 8.94 | 1679 | 79141 | 420 |
| RTX 3070 | 1 | 43.03 | 10.95 | 1853 | 99601 | 416 |
| RTX 3080 | 1 | 59.10 | 18.60 | 2769 | 141240 | 686 |
| RTX 3090 | 2 | 69.30 | 22.59 | 3326 | 173515 | 839 |
| RTX 4060 | 2 | 31.75 | 7.97 | 1298 | 80316 | 251 |
| RTX 4070 SUPER | 2 | 71.08 | 20.88 | 2637 | 161593 | 429 |
| RTX 4080 SUPER | 1 | 102.69 | 32.16 | 3896 | 204976 | 626 |
| RTX A4000 | 2 | 62.15 | 9.44 | 1767 | 110368 | 338 |

FP16/FP32 = square matrix-multiply throughput (FP32 with TF32 off); ResNet-50 = FP16 inference, batch 64; Transformer = 12-layer 124 M-parameter forward pass, FP16, batch 8 x 512 tokens; VRAM copy = device-to-device copy bandwidth. Each class was measured on 1 to 3 runs, so small differences are within noise. See [methodology.md](methodology.md).

## Licence

Data: [CC BY 4.0](LICENSE-DATA.txt) (credit "APIDLY LTD, apidly.com"). Scripts: [Apache-2.0](LICENSE).

## Contributing

Found a wrong number or want another GPU class measured? See [CONTRIBUTING.md](CONTRIBUTING.md). Docs and GPU pages: [apidly.com](https://apidly.com).

## Citation

See [CITATION.cff](CITATION.cff). Apidly GPU benchmarks, November 2026. APIDLY LTD, 2026. https://apidly.com

<!-- apidly-family -->
---

Part of [Apidly](https://apidly.com) by APIDLY LTD. Docs: [apidly.com/docs](https://apidly.com/docs). More open source: [CLI](https://github.com/apidly-ltd/apidly-cli) · [examples](https://github.com/apidly-ltd/apidly-examples) · [LangChain, LlamaIndex, Vercel AI SDK](https://github.com/apidly-ltd/apidly-integrations) · [JavaScript SDK](https://github.com/apidly-ltd/apidly-js) · [MCP server](https://github.com/apidly-ltd/apidly-mcp) · [Python SDK](https://github.com/apidly-ltd/apidly-python) · [voice agent](https://github.com/apidly-ltd/apidly-voice-agent) · [GPU budget desk](https://github.com/apidly-ltd/gpu-budget-desk) · [n8n node](https://github.com/apidly-ltd/n8n-nodes-apidly) · [GitHub Action](https://github.com/apidly-ltd/setup-apidly) · [Terraform provider](https://github.com/apidly-ltd/terraform-provider-apidly).
