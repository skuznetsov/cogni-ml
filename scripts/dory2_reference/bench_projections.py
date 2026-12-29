#!/usr/bin/env python3
"""Time bit-checked Dory2 single-token projections at measured GPU frequencies."""

import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from bench_prefill import ROOT, gpu_preflight
import gpu_clock

G32_MODES = ("stripe", "six")


def order(single=None):
    for index in range(4):
        for arm in (("candidate", "base") if index % 2 else ("base", "candidate")):
            if single is None or arm == single:
                yield f"round={index} arm={arm}"


def best_samples(rows, samples, single=None, mode=None):
    """Validate the complete series before ranking either arm."""
    per_command, commands = (480, 25) if mode in G32_MODES else (384, 32)
    expected = list(order(single))
    if not expected or len(rows) != len(expected):
        raise ValueError("Incomplete projection timing series")
    best = {}
    last_end = 0
    for key, line in zip(expected, rows):
        prefix = "sample " + key + " "
        if not line.startswith(prefix):
            raise ValueError("Unexpected projection timing order")
        match = re.fullmatch(r"calls=(\d+) gpu_ms=([0-9.eE+-]+) start_ns=(\d+) end_ns=(\d+)",
                             line[len(prefix):])
        if not match:
            raise ValueError("Malformed timing fields")
        calls, gpu_ms, start, end = match.groups()
        calls, gpu_ms, start, end = int(calls), float(gpu_ms), int(start), int(end)
        index, arm = key.split()
        warm = index == "round=0"
        if (calls != per_command * (1 if warm else commands) or not 0 < start < end or start < last_end or
                not 0 < gpu_ms <= 1.01 * (end - start) / 1e6 or not math.isfinite(gpu_ms)):
            raise ValueError("Invalid projection counts or timing bounds")
        last_end = end
        if warm:
            continue
        clock = gpu_clock.summarize(samples, start / 1e6, end / 1e6, include_utilization=True)
        if clock is None or clock[0] < 1370 or clock[2] < .70 or clock[3] < 70:
            print(f"# excluded {key} clock={clock}", file=sys.stderr)
            continue
        name = arm.split("=")[1]
        us = 1000 * gpu_ms / calls
        if name not in best or us < best[name][0]:
            best[name] = (us, clock[0], clock[3], clock[2], index)
    return best


def collect(command, mode, single, *, diagnostic=None):
    expected = r"validated [0-9a-f]{64}" if single else "validated"
    if diagnostic is not None:
        if mode != "six" or single != "candidate" or diagnostic not in ("original", "identity", "tiled"):
            raise ValueError("Invalid Six diagnostic configuration")
        expected = "diagnostic " + diagnostic + r" [0-9a-f]{64}"
    rows = []
    gpu_preflight(mode, 1, 10)
    env = dict(os.environ, RUN_SAFE_PASSTHROUGH_STDIO="1")
    with gpu_clock.observe() as samples, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as process:
        for key in order(single):
            if process.stdout.readline().strip() != "await_idle " + key:
                raise ValueError("Missing or out-of-order idle request")
            gpu_preflight(mode, 1, 10)
            print("go", file=process.stdin, flush=True)
            line = process.stdout.readline().strip()
            if not line.startswith("sample " + key + " "):
                raise ValueError(f"Projection runner failed to validate {key}")
            print(line, file=sys.stderr)
            rows.append(line)
        process.stdin.close()
        footer = process.stdout.read().strip()
        if process.wait() != 0 or not re.fullmatch(expected, footer):
            raise ValueError("Output validation failed or incomplete")
    return rows, samples, footer


def run(command, mode, isolated=False):
    if not isolated:
        rows, samples, _ = collect(command, mode, None)
        return best_samples(rows, samples, mode=mode)

    # Never keep the other pipeline or its weights resident. Compare all
    # warmup bits across processes before considering either set of times.
    base = collect([*command, "base"], mode, "base")
    candidate = collect([*command, "candidate"], mode, "candidate")
    if base[2] != candidate[2]:
        raise ValueError("Different FP32 projection outputs")
    print(f"# {base[2]}", file=sys.stderr)
    return {**best_samples(*base[:2], "base", mode), **best_samples(*candidate[:2], "candidate", mode)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("mode", choices=("up", "q4", "q6", *G32_MODES))
    parser.add_argument("candidate", type=Path,
                        help="Replacement GDP file or kernels directory, or a complete Stripe or Six MSL source")
    parser.add_argument("--isolated", action="store_true",
                        help="Run each arm in a fresh process and check the FP32 digest before ranking")
    parser.add_argument("--stripe-data", nargs=2, type=Path, metavar=("TRIAL", "CAPTURES"),
                        help="Validated G32 directory and captured routes.txt/x.bin for Stripe or Six")
    args = parser.parse_args()
    if (args.mode in G32_MODES) != bool(args.stripe_data):
        parser.error("--stripe-data TRIAL CAPTURES is required only for stripe or six")
    command = [ROOT / "scripts/run_safe.sh", args.runner.resolve(strict=True), "240", "16384",
               args.mode, ROOT, args.candidate.resolve(strict=True)]
    if args.stripe_data:
        command.extend(p.resolve(strict=True) for p in args.stripe_data)
    try:
        best = run(command, args.mode, args.isolated or args.mode in G32_MODES)
    except (ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    if len(best) != 2:
        raise SystemExit("No eligible comparison at 1370 MHz or above")
    for arm, (us, mhz, busy, coverage, index) in best.items():
        print(f"{args.mode} {arm} {index} us={us:.3f} MHz={mhz:.2f} busy={busy:.1f}% coverage={coverage:.3f}")


if __name__ == "__main__":
    main()
