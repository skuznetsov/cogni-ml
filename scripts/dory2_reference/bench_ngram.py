#!/usr/bin/env python3
"""Compare free-running Dory2 greedy and alternate decoders at active GPU clocks >= 1370 MHz."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

from bench_prefill import ROOT, gpu_preflight, read_ids
import gpu_clock


MIN_GPU_MHZ = 1370.0
TIMEOUT_SECONDS = 300
MAX_CONTEXT = 262144


def parse_ids(value):
    ids = [part.strip() for part in value.split(",")]
    if not all(part.isascii() and part.isdecimal() and 0 <= int(part) < 131072 for part in ids):
        raise argparse.ArgumentTypeError("Expected comma-separated Dory2 token IDs in 0..131071")
    return ids


def samples_from_output(output, args, prompt_size):
    """Validate pairing, decode windows, and counts before attributing GPU samples."""
    drafter = args.drafter
    samples = {"serial": [], drafter: []}
    previous_end = 0
    steps = None
    seen = 0
    for line in output.splitlines():
        if not line.startswith(("sample ", "warmup ")):
            continue
        fields = dict(field.split("=", 1) for field in line.split()[1:])
        index = int(fields["index"])
        mode = fields["mode"]
        if mode not in samples or not -args.warmup <= index < args.repeat:
            raise ValueError(f"Unexpected benchmark row: {line}")
        expected_mode = ("serial" if index % 2 == 0 else drafter)
        expected_index = -args.warmup + seen // 2
        if seen % 2:
            expected_mode = drafter if expected_mode == "serial" else "serial"
        if index != expected_index or mode != expected_mode or line.startswith("warmup ") != (index < 0):
            raise ValueError(f"Unexpected benchmark order: {line}")
        generated = int(fields["generated_tokens"])
        count = int(fields["decode_steps"])
        start, end = int(fields["start_ns"]), int(fields["end_ns"])
        ms = float(fields["decode_ms"])
        if (not 2 <= generated <= args.tokens or count != generated - 1 or
                int(fields["position"]) != prompt_size + count or
                start <= 0 or start < previous_end or end <= start or
                not math.isfinite(ms) or ms <= 0 or abs((end - start) / 1e6 - ms) > 0.001):
            raise ValueError(f"Invalid decode counts or clock boundaries: {line}")
        counts = tuple(int(fields[key]) for key in ("blocks", "proposed", "accepted", "rollbacks"))
        blocks, proposed, accepted, rollbacks = counts
        if (min(counts) < 0 or (mode in ("serial", "queued") and any(counts)) or
                not rollbacks <= blocks <= proposed <= (args.max_rows - 1) * blocks or
                accepted + blocks > count or accepted + rollbacks > proposed or
                (accepted == proposed) != (rollbacks == 0)):
            raise ValueError(f"Invalid {drafter} counts: {line}")
        if steps is not None and count != steps:
            raise ValueError("Generated length changed between repetitions")
        steps = count
        previous_end = end
        if index >= 0:
            samples[mode].append((index, ms, count, start, end, counts))
        seen += 1
    if any(len(rows) != args.repeat for rows in samples.values()):
        raise ValueError(f"Expected {args.repeat} measured repetitions per mode")
    # Even an absent warmup must not pass as a complete run.
    if seen != 2 * (args.warmup + args.repeat):
        raise ValueError("Incomplete benchmark output")
    return samples


def warn_inactive(samples, args):
    """A short run or a proposed stop can leave no nonempty draft to verify."""
    if args.drafter == "first-pass" and args.max_rows > 1:
        for index, _, count, _, _, (blocks, _, _, _) in samples["first-pass"]:
            if count >= 2 and blocks == 0:
                print(f"# warning mode=first-pass index={index} no nonempty draft was verified", file=sys.stderr)


def best_samples(samples, clock):
    """Rank only repetitions with sufficient clock coverage and active MHz."""
    best = {}
    for mode, rows in samples.items():
        eligible = []
        for row in rows:
            index, ms, count, start, end, counts = row
            summary = gpu_clock.summarize(clock, start / 1e6, end / 1e6, include_utilization=True)
            if summary is None:
                print(f"# mode={mode} index={index} gpu_mhz=unknown eligible=false", file=sys.stderr)
                continue
            mhz, intervals, coverage, busy = summary
            valid = mhz >= MIN_GPU_MHZ
            print(f"# mode={mode} index={index} decode_ms={ms:.3f} steps={count} "
                  f"gpu_mhz={mhz:.1f} busy_pct={busy:.1f} intervals={intervals} coverage={coverage:.3f} "
                  f"eligible={str(valid).lower()}", file=sys.stderr)
            if valid:
                eligible.append((row, summary))
        if not eligible:
            raise ValueError(f"No {mode} repetition has valid GPU clock coverage at >= {MIN_GPU_MHZ:g} MHz")
        best[mode] = min(eligible, key=lambda item: item[0][1])
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Dory 2.0 GGUF")
    parser.add_argument("--native", type=Path, default=ROOT / "build/dory2_ngram_bench")
    ids = parser.add_mutually_exclusive_group(required=True)
    ids.add_argument("--ids", type=parse_ids, help="Comma-separated prompt IDs")
    ids.add_argument("--ids-file", type=Path, help="File containing comma-separated prompt IDs")
    parser.add_argument("--loops", type=int, default=2)
    parser.add_argument("--drafter", choices=("ngram", "first-pass", "queued"), default="ngram",
                        help="Decoder to compare against serial greedy")
    parser.add_argument("--fixed-window", action="store_true",
                        help="Disable adaptive window sizing for the first-pass drafter")
    parser.add_argument("--tokens", type=int, default=256, help="Maximum generated tokens including EOS")
    parser.add_argument("--ctx", type=int, help="KV capacity, defaults to prompt length plus tokens minus one")
    parser.add_argument("--max-rows", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rest-ms", type=int, default=0,
                        help="Untimed pause before each mode, including warmup (default 0)")
    parser.add_argument("--max-gpu-pct", type=int, default=10,
                        help="Require three consecutive preflight GPU readings at or below this percentage")
    args = parser.parse_args()
    if args.ids_file:
        try:
            args.ids = read_ids(args.ids_file, parser)
        except OSError as error:
            parser.error(str(error))
    context = args.ctx if args.ctx is not None else len(args.ids) + args.tokens - 1
    if not (1 <= args.loops <= 4 and 1 <= args.max_rows <= 8 and args.warmup >= 0 and
            args.repeat > 0 and args.tokens >= 2 and
            len(args.ids) + args.tokens - 1 <= context <= MAX_CONTEXT and 0 <= args.max_gpu_pct <= 100):
        parser.error("Invalid loops, rows, repetitions, tokens, context, or GPU percentage")
    if args.drafter == "first-pass" and args.loops < 2:
        parser.error("The first-pass drafter requires at least two loops")
    if args.fixed_window and args.drafter != "first-pass":
        parser.error("--fixed-window requires --drafter first-pass")
    if args.rest_ms < 0 or 2 * (args.warmup + args.repeat) * args.rest_ms >= TIMEOUT_SECONDS * 1000:
        parser.error("Pauses must be nonnegative and fit within the benchmark timeout")

    prompt = ["--ids-file", args.ids_file] if args.ids_file else ["--ids", ",".join(args.ids)]
    cmd = [ROOT / "scripts/run_safe.sh", args.native.resolve(), str(TIMEOUT_SECONDS), "16384",
           "--model", args.model, *prompt, "--loops", str(args.loops),
           "--tokens", str(args.tokens), "--ctx", str(context), "--max-rows", str(args.max_rows),
           "--drafter", args.drafter, "--warmup", str(args.warmup), "--repeat", str(args.repeat)]
    if args.fixed_window:
        cmd.append("--fixed-window")
    if args.rest_ms:
        cmd.extend(["--rest-ms", str(args.rest_ms)])
        print(f"# rest_ms={args.rest_ms} before each mode including warmup", file=sys.stderr)
    gpu_preflight(f"serial+{args.drafter}", len(args.ids), args.max_gpu_pct)
    with gpu_clock.observe() as clock:
        run = subprocess.run(cmd, env={**os.environ, "RUN_SAFE_PASSTHROUGH_STDIO": "1"},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if run.returncode:
        raise SystemExit("\n".join(run.stdout.splitlines()[-20:]))
    try:
        samples = samples_from_output(run.stdout, args, len(args.ids))
        warn_inactive(samples, args)
        best = best_samples(samples, clock)
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Invalid benchmark result: {error}") from error

    for mode in ("serial", args.drafter):
        row, (mhz, intervals, coverage, busy) = best[mode]
        index, ms, count, _, _, (blocks, proposed, accepted, rollbacks) = row
        print(f"best mode={mode} index={index} decode_ms={ms:.3f} steps={count} "
              f"tok_per_sec={count * 1000 / ms:.2f} gpu_mhz={mhz:.1f} "
              f"busy_pct={busy:.1f} intervals={intervals} coverage={coverage:.3f} blocks={blocks} "
              f"proposed={proposed} accepted={accepted} rollbacks={rollbacks}")
    print(f"speedup={best['serial'][0][1] / best[args.drafter][0][1]:.3f}")


if __name__ == "__main__":
    main()
