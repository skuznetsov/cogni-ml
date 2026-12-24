#!/usr/bin/env python3
"""Compare warm Dory2 prefill on matching BF16 prompts, one process at a time."""

import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ("10,25708,1010,11,1010,10,3263,1010,88427,2342,1593,3403,10693,1058,"
          "35858,119685,1152,1138,30549,11449,11,1010,10,1503,19464,1010,12,13").split(",")
DECODE = "3173,1102,1337,119685,1152,1138,30549,11449"


def measure(exe, args, count):
    ids = ",".join(PROMPT[i % len(PROMPT)] for i in range(count))
    cmd = [ROOT / "scripts/run_safe.sh", exe, "300", "16384", "--model", args.model,
           "--loops", "2", "--ids", ids, "--bench", "--decode-ids", DECODE,
           "--warmup", str(args.warmup), "--repeat", str(args.repeat)]
    # The reference logs raw token bytes alongside ASCII timing rows.
    run = subprocess.run(cmd, env={**os.environ, "RUN_SAFE_PASSTHROUGH_STDIO": "1"},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if run.returncode:
        raise SystemExit("\n".join(run.stdout.splitlines()[-15:]))
    samples = []
    for line in run.stdout.splitlines():
        if not line.startswith("sample "):
            continue
        row = dict(field.split("=", 1) for field in line.split()[1:])
        if (int(row["index"]), int(row["prefill_tokens"]), int(row["decode_tokens"])) != (len(samples), count, 8):
            raise ValueError(f"Unexpected sample from {exe}: {line}")
        sample = float(row["prefill_ms"]), float(row["decode_ms"])
        if not all(math.isfinite(ms) and ms > 0 for ms in sample):
            raise ValueError(f"Invalid timing from {exe}: {line}")
        samples.append(sample)
    if len(samples) != args.repeat:
        raise ValueError(f"Expected {args.repeat} samples from {exe}, received {len(samples)}")
    prefill, decode = zip(*samples)
    return min(prefill), statistics.median(prefill), statistics.median(decode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--native", type=Path, default=ROOT / "build/dory2")
    parser.add_argument("--lengths", nargs="+", type=int, default=[16, 28, 32, 64, 128, 256])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 1 or not all(1 <= n <= 4088 for n in args.lengths):
        parser.error("Use positive repetitions and warmups, with prompt lengths in 1..4088")
    print("tokens native_min_ms native_median_ms ref_min_ms ref_median_ms speedup "
          "native_decode8_ms ref_decode8_ms native_pp_tps ref_pp_tps native_gen_tps ref_gen_tps", flush=True)
    for i, count in enumerate(args.lengths):
        # Alternate process order between lengths. State resets precede timing.
        engines = [args.native, args.reference]
        if i % 2:
            engines.reverse()
        results = [measure(exe.resolve(), args, count) for exe in engines]
        native, ref = reversed(results) if i % 2 else results
        print(f"{count} {native[0]:.3f} {native[1]:.3f} {ref[0]:.3f} {ref[1]:.3f} "
              f"{ref[1] / native[1]:.3f} {native[2]:.3f} {ref[2]:.3f} "
              f"{count * 1000 / native[1]:.2f} {count * 1000 / ref[1]:.2f} "
              f"{8000 / native[2]:.2f} {8000 / ref[2]:.2f}", flush=True)


if __name__ == "__main__":
    main()
