#!/usr/bin/env python3
"""Validate data/benchmarks-*.csv against the schema. Stdlib only. Licence: Apache-2.0."""
import csv, glob, re, sys
FIELDS = ["gpu_class", "gpu_count", "test", "metric", "value", "unit", "measured_date", "runs"]
TESTS = {"matmul-fp16": ("tflops", "TFLOPS"), "matmul-fp32": ("tflops", "TFLOPS"), "resnet50-infer": ("images_per_s", "images/s"),
         "transformer-fwd": ("tokens_per_s", "tokens/s"), "vram-copy": ("gb_per_s", "GB/s")}
errs, n = [], 0
files = sys.argv[1:] or sorted(glob.glob("data/benchmarks-*.csv"))
if not files: errs.append("no CSV files found")
for p in files:
    with open(p, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != FIELDS: errs.append(f"{p}: header {rd.fieldnames} != {FIELDS}")
        seen = set()
        for i, r in enumerate(rd, 2):
            n += 1; w = f"{p}:{i}"
            try:
                if float(r["value"]) <= 0: errs.append(f"{w}: value must be > 0")
                if int(r["runs"]) < 1: errs.append(f"{w}: runs must be >= 1")
                if int(r["gpu_count"]) < 1: errs.append(f"{w}: gpu_count must be >= 1")
            except (ValueError, TypeError): errs.append(f"{w}: non-numeric value/runs/gpu_count")
            if r["test"] not in TESTS: errs.append(f"{w}: unknown test {r['test']}")
            elif (r["metric"], r["unit"]) != TESTS[r["test"]]: errs.append(f"{w}: metric/unit mismatch for {r['test']}")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["measured_date"] or ""): errs.append(f"{w}: bad date")
            if not r["gpu_class"].strip(): errs.append(f"{w}: empty gpu_class")
            k = (r["gpu_class"], r["gpu_count"], r["test"])
            if k in seen: errs.append(f"{w}: duplicate {k}")
            seen.add(k)
print("\n".join(errs) if errs else f"OK: {n} rows")
sys.exit(1 if errs else 0)
