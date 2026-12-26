#!/usr/bin/env python3
"""
benchmark_live.py — can this machine convert voice faster than real time?

Times OpenVoice's tone converter on the same window sizes that live mode uses.
A block size passes when p95 inference takes at most 70% of the block length.

Run:  python benchmark_live.py [--devices cpu mps] [--seconds 3]
"""

import argparse
import time

import numpy as np
import torch

from live_engine import CONTEXT_MS, StreamingConverter, infer_window, load_live_converter

PASS_RATIO = 0.70


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    default_devices = ["cpu"]
    if torch.backends.mps.is_available():
        default_devices.append("mps")
    if torch.cuda.is_available():
        default_devices.append("cuda")
    p.add_argument("--openvoice_dir", default="./OpenVoice")
    p.add_argument("--devices", nargs="+", default=default_devices)
    p.add_argument("--blocks_ms", nargs="+", type=int, default=[200, 300, 400, 500])
    p.add_argument("--context_ms", type=int, default=CONTEXT_MS)
    p.add_argument("--seconds", type=float, default=3.0,
                   help="Measuring time per device and block size.")
    args = p.parse_args()

    rng = np.random.default_rng(0)

    print(f"{'device':<7}{'block':>7}{'runs':>6}{'p50':>9}{'p95':>9}{'max':>9}{'p95/block':>11}")
    for device in args.devices:
        converter = load_live_converter(args.openvoice_dir, device)
        se = torch.randn(1, 256, 1, device=device) * 0.1
        for block_ms in args.blocks_ms:
            n = StreamingConverter(None, block_ms, args.context_ms).window_size
            audio = (rng.standard_normal(n) * 0.05).astype(np.float32)
            for _ in range(5):  # warmup
                infer_window(converter, audio, se, se)
            times = []
            end = time.perf_counter() + args.seconds
            while time.perf_counter() < end:
                t0 = time.perf_counter()
                infer_window(converter, audio, se, se)
                times.append((time.perf_counter() - t0) * 1000)
            p50, p95 = np.percentile(times, [50, 95])
            ratio = p95 / block_ms
            verdict = "PASS" if ratio <= PASS_RATIO else "fail"
            print(f"{device:<7}{block_ms:>5}ms{len(times):>6}{p50:>7.0f}ms{p95:>7.0f}ms"
                  f"{max(times):>7.0f}ms{ratio:>10.0%} {verdict}", flush=True)
        del converter


if __name__ == "__main__":
    main()
