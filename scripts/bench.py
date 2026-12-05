#!/usr/bin/env python3
# Licence: Apache-2.0
"""GPU benchmark suite, version 1. Standalone: needs only Python 3 and PyTorch with CUDA. No downloads of model weights.

Everything is synthetic and deterministic: fixed seeds, fixed shapes, TF32 off, cuDNN benchmark off, one GPU (device 0).
Each test warms up, then times `iters` iterations with CUDA events and reports the median-iteration figure plus the sample count.
Output: one JSON document on stdout (progress on stderr). Total wall time is bounded by --budget seconds (default 240).

Tests (name / metric / unit):
  matmul-fp16      tflops        8192x8192x8192 half-precision GEMM
  matmul-fp32      tflops        4096x4096x4096 single-precision GEMM (TF32 disabled)
  vram-copy        gb_per_s      device-to-device copy of a 1 GiB tensor (read + write bytes counted)
  resnet50-infer   images_per_s  ResNet-50 (random weights, built here), FP16, batch 64, 224x224, channels-last
  transformer-fwd  tokens_per_s  12-layer decoder-shaped transformer (d=768, 12 heads, vocab 32000, random weights), FP16, batch 8 x 512 tokens
Internal only (never shown to customers): disk write/read MB/s, download Mbit/s.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

VERSION = "1"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def sh(cmd, timeout=60):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=240)
    ap.add_argument("--skip-internal", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    import torch
    import torch.nn as nn

    out = {"suite": "gpu-bench", "version": VERSION, "startedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": [], "errors": [], "internal": {}}
    if not torch.cuda.is_available():
        out["errors"].append("cuda not available")
        print(json.dumps(out))
        return
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    smi = sh("nvidia-smi --query-gpu=driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader")
    drv = smi.split(",")[0].strip() if smi else ""
    out["environment"] = {
        "gpuName": props.name,
        "gpuCountVisible": torch.cuda.device_count(),
        "vramMb": props.total_memory // (1024 * 1024),
        "computeCapability": f"{props.major}.{props.minor}",
        "driver": drv,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "cudnn": str(torch.backends.cudnn.version()),
        "python": platform.python_version(),
        "tf32": False,
        "seed": 1234,
        "smiClocksPowerLimit": smi,
    }
    cond_base = {"driver": drv, "cuda": str(torch.version.cuda), "torch": torch.__version__, "tf32": False, "seed": 1234, "gpus": 1}

    def timed(fn, iters, warm):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e) / 1000.0)
        return times

    def add(bench, metric, unit, value, samples, cond, spread):
        out["results"].append({"benchmark": bench, "benchmarkVersion": VERSION, "metric": metric, "unit": unit, "value": round(value, 3), "sampleCount": samples, "conditions": {**cond_base, **cond}, "min": spread[0], "max": spread[1]})
        log(f"  {bench:16s} {value:12.2f} {unit}  (n={samples})")

    def guarded(name, fn):
        if time.time() - t_start > args.budget:
            out["errors"].append(f"{name}: skipped, time budget used")
            return
        try:
            log(f"[{int(time.time() - t_start)}s] {name}")
            fn()
        except Exception as ex:  # an unsupported GPU/driver combination is reported, never papered over
            out["errors"].append(f"{name}: {type(ex).__name__}: {str(ex)[:200]}")
            log("  FAILED", name, ex)
        finally:
            torch.cuda.empty_cache()

    def t_matmul(dtype, n, bench, prec, iters):
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        ts = timed(lambda: torch.matmul(a, b), iters, 5)
        flops = 2 * n**3
        add(bench, "tflops", "TFLOPS", flops / statistics.median(ts) / 1e12, len(ts), {"precision": prec, "m": n, "n": n, "k": n}, (round(flops / max(ts) / 1e12, 3), round(flops / min(ts) / 1e12, 3)))

    def t_copy():
        x = torch.empty(1024**3 // 4, device=dev, dtype=torch.float32).normal_()
        y = torch.empty_like(x)
        ts = timed(lambda: y.copy_(x), 30, 3)
        byts = 2 * x.numel() * 4
        add("vram-copy", "gb_per_s", "GB/s", byts / statistics.median(ts) / 1e9, len(ts), {"bytes": 1024**3, "precision": "fp32"}, (round(byts / max(ts) / 1e9, 3), round(byts / min(ts) / 1e9, 3)))

    class Bottleneck(nn.Module):
        def __init__(self, cin, mid, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, mid, 1, bias=False)
            self.b1 = nn.BatchNorm2d(mid)
            self.c2 = nn.Conv2d(mid, mid, 3, stride, 1, bias=False)
            self.b2 = nn.BatchNorm2d(mid)
            self.c3 = nn.Conv2d(mid, cout, 1, bias=False)
            self.b3 = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU(inplace=True)
            self.down = None
            if stride != 1 or cin != cout:
                self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

        def forward(self, x):
            r = x if self.down is None else self.down(x)
            y = self.relu(self.b1(self.c1(x)))
            y = self.relu(self.b2(self.c2(y)))
            y = self.b3(self.c3(y))
            return self.relu(y + r)

    def resnet50():
        layers = [nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1)]
        cin = 64
        for mid, n, stride in ((64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)):
            for i in range(n):
                layers.append(Bottleneck(cin, mid, mid * 4, stride if i == 0 else 1))
                cin = mid * 4
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2048, 1000)]
        return nn.Sequential(*layers)

    def t_resnet():
        torch.manual_seed(1234)
        m = resnet50().to(dev).half().to(memory_format=torch.channels_last).eval()
        x = torch.randn(64, 3, 224, 224, device=dev, dtype=torch.half).to(memory_format=torch.channels_last)
        with torch.inference_mode():
            ts = timed(lambda: m(x), 30, 5)
        v = 64 / statistics.median(ts)
        add("resnet50-infer", "images_per_s", "images/s", v, len(ts), {"precision": "fp16", "batch": 64, "resolution": 224, "layout": "channels_last", "weights": "random"}, (round(64 / max(ts), 2), round(64 / min(ts), 2)))

    class Block(nn.Module):
        def __init__(self, d, h):
            super().__init__()
            self.n1 = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, h, batch_first=True)
            self.n2 = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x, mask):
            y = self.n1(x)
            x = x + self.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
            return x + self.mlp(self.n2(x))

    def t_transformer():
        torch.manual_seed(1234)
        d, h, nl, vocab, bs, seq = 768, 12, 12, 32000, 8, 512
        emb = nn.Embedding(vocab, d)
        blocks = nn.ModuleList([Block(d, h) for _ in range(nl)])
        head = nn.Linear(d, vocab, bias=False)
        emb, blocks, head = emb.to(dev).half().eval(), blocks.to(dev).half().eval(), head.to(dev).half().eval()
        ids = torch.randint(0, vocab, (bs, seq), device=dev)
        mask = torch.triu(torch.ones(seq, seq, device=dev, dtype=torch.bool), 1)

        def fwd():
            x = emb(ids)
            for b in blocks:
                x = b(x, mask)
            return head(x)

        with torch.inference_mode():
            ts = timed(fwd, 20, 3)
        tok = bs * seq
        add("transformer-fwd", "tokens_per_s", "tokens/s", tok / statistics.median(ts), len(ts), {"precision": "fp16", "batch": bs, "seq": seq, "layers": nl, "dModel": d, "heads": h, "vocab": vocab, "weights": "random", "params_m": 124}, (round(tok / max(ts), 1), round(tok / min(ts), 1)))

    guarded("matmul-fp16", lambda: t_matmul(torch.half, 8192, "matmul-fp16", "fp16", 30))
    guarded("matmul-fp32", lambda: t_matmul(torch.float32, 4096, "matmul-fp32", "fp32", 20))
    guarded("vram-copy", t_copy)
    guarded("resnet50-infer", t_resnet)
    guarded("transformer-fwd", t_transformer)

    if not args.skip_internal:
        try:
            log("[internal] disk")
            f = "/tmp/.bench_disk.bin"
            w = sh(f"dd if=/dev/zero of={f} bs=1M count=1024 oflag=direct 2>&1 | tail -1", 90)
            r = sh(f"dd if={f} of=/dev/null bs=1M iflag=direct 2>&1 | tail -1", 90)
            os.path.exists(f) and os.remove(f)
            out["internal"]["diskWrite"] = w
            out["internal"]["diskRead"] = r
            log("[internal] network")
            nt = sh("curl -sL -A 'Mozilla/5.0' -o /dev/null -m 25 -w '%{speed_download} %{size_download}' 'https://speed.cloudflare.com/__down?bytes=100000000'", 40)
            if not nt or nt.split()[-1] in ("0", "1"):
                nt = sh("curl -sL -o /dev/null -m 25 -w '%{speed_download} %{size_download}' 'https://proof.ovh.net/files/100Mb.dat'", 40)
            out["internal"]["download"] = nt
            out["internal"]["cpu"] = sh("nproc; grep -m1 'model name' /proc/cpuinfo", 10)
            out["internal"]["memGb"] = sh("awk '/MemTotal/ {printf \"%.0f\", $2/1048576}' /proc/meminfo", 10)
        except Exception as ex:
            out["errors"].append(f"internal: {ex}")
    out["finishedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["wallSeconds"] = round(time.time() - t_start, 1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
