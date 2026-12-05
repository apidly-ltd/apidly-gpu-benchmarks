#!/usr/bin/env python3
"""Build data/benchmarks-2026-11.{csv,json} from a benchmark samples file (JSON list of per-run rows).
Usage: python3 scripts/export.py SAMPLES.json
Keeps only publishable fields; run, server and location identifiers never leave this script.
Licence: Apache-2.0."""
import csv, json, statistics, sys
from collections import defaultdict
TESTS = [("matmul-fp16", "tflops"), ("matmul-fp32", "tflops"), ("resnet50-infer", "images_per_s"),
         ("transformer-fwd", "tokens_per_s"), ("vram-copy", "gb_per_s")]
FIELDS = ["gpu_class", "gpu_count", "test", "metric", "value", "unit", "measured_date", "runs"]
rows = json.load(open(sys.argv[1]))
g = defaultdict(list)
for r in rows:
    g[(r["gpuModel"], r["gpuCount"], r["benchmark"], r["metric"], r["unit"])].append(r)
latest = defaultdict(str)
for k, rs in g.items():
    latest[k[:2]] = max(latest[k[:2]], max(r["measuredAt"] for r in rs))
order = {t: i for i, (t, _) in enumerate(TESTS)}
out = []
for (model, cnt, test, metric, unit), rs in sorted(g.items(), key=lambda x: (x[0][0], x[0][1], order.get(x[0][2], 99))):
    out.append({"gpu_class": model, "gpu_count": cnt, "test": test, "metric": metric,
                "value": round(statistics.median(r["value"] for r in rs), 3), "unit": unit,
                "measured_date": latest[(model, cnt)][:10], "runs": len({r["runId"] for r in rs})})
with open("data/benchmarks-2026-11.csv", "w", newline="") as f:
    w = csv.DictWriter(f, FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(out)
json.dump(out, open("data/benchmarks-2026-11.json", "w"), indent=2); open("data/benchmarks-2026-11.json", "a").write("\n")
print(len(out), "rows")
