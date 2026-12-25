#!/usr/bin/env python3
"""Profile one production Dory2 attention phase per process with GPU clock filtering."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from bench_prefill import gpu_preflight
import gpu_clock

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIZES = "4096,16384,65536,131072,262144"


def parse_samples(output, phase, size, rows, reps):
    """Validate every result and its timing denominator before consulting clocks."""
    samples = []
    for line in output.splitlines():
        if not line.startswith("sample "):
            continue
        try:
            fields = [field.split("=", 1) for field in line.split()[1:]]
            data = dict(fields)
            if len(data) != len(fields):
                raise ValueError("duplicate fields")
            shape = data["phase"], int(data["size"]), int(data["rows"]), int(data["rep"])
            calls = int(data["calls"])
            query_rows = int(data["query_rows"])
            pairs = int(data["pairs_per_head"])
            heads = int(data["heads"])
            start, end, gpu, wall = (float(data[k]) for k in ("start_ms", "end_ms", "gpu_ms", "wall_ms"))
            checksum = data["checksum"]
            if shape != (phase, size, rows, len(samples) + 1) or calls <= 0:
                raise ValueError("unexpected shape or repetition")
            expected_pairs = rows * size - rows * (rows - 1) // 2
            if query_rows != rows * calls or pairs != expected_pairs * calls or heads != 24:
                raise ValueError("inconsistent work denominator")
            if not all(math.isfinite(x) and x > 0 for x in (start, end, gpu, wall)) or end <= start:
                raise ValueError("invalid timing")
            if abs((end - start) - wall) > 0.002 or gpu > wall + max(1.0, wall * 0.01):
                raise ValueError("inconsistent timing boundaries")
            if not 1 <= len(checksum) <= 16 or any(c not in "0123456789abcdef" for c in checksum):
                raise ValueError("invalid checksum")
            if samples and (start < samples[-1]["end"] or checksum != samples[0]["checksum"]):
                raise ValueError("overlapping windows or changed output")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid profiler sample: {line} ({exc})") from exc
        samples.append(dict(rep=shape[3], calls=calls, start=start, end=end, gpu=gpu, checksum=checksum))
    if len(samples) != reps:
        raise ValueError(f"Expected {reps} samples, received {len(samples)}")
    return samples


def select_sample(samples, clock, min_mhz):
    """Return the fastest GPU time per invocation with a valid clock at the floor."""
    eligible = []
    for sample in samples:
        summary = gpu_clock.summarize(clock, sample["start"], sample["end"], include_utilization=True)
        if summary is None:
            continue
        mhz, intervals, coverage, busy = summary
        if (not all(math.isfinite(x) for x in (mhz, coverage, busy)) or
                mhz < min_mhz or intervals < 1 or not 0 < coverage <= 1 or not 0 < busy <= 100 + 1e-5):
            continue
        eligible.append((sample, mhz, intervals, coverage, min(busy, 100.0)))
    if not eligible:
        return None, 0
    return min(eligible, key=lambda result: result[0]["gpu"] / result[0]["calls"]), len(eligible)


def make_hook(directory, phase, size, limit):
    """Create an executable, argument-free launcher for the Crystal Process.run hook."""
    hook = Path(directory) / "preflight"
    log = Path(directory) / "preflight.log"
    module_dir = str(Path(__file__).resolve().parent)
    source = (
        f"#!{sys.executable}\n"
        "import contextlib, sys\n"
        "sys.dont_write_bytecode = True\n"
        f"sys.path.insert(0, {module_dir!r})\n"
        "from bench_prefill import gpu_preflight\n"
        f"with open({str(log)!r}, 'a', encoding='utf-8') as log:\n"
        "    with contextlib.redirect_stderr(log):\n"
        f"        gpu_preflight('attention_{phase}', {size}, {limit})\n"
        "    print('hook_ok', file=log, flush=True)\n"
    )
    hook.write_text(source, encoding="utf-8")
    hook.chmod(0o700)
    return hook, log


def measure(binary, model, phase, size, rows, reps, min_mhz, max_gpu_pct):
    # Each process owns one phase and one context size. The hook also requires
    # fresh idle readings before every timed repetition after calibration.
    gpu_preflight(f"attention_{phase}", size, max_gpu_pct)
    with tempfile.TemporaryDirectory(prefix="dory2-attention-") as directory:
        hook, log = make_hook(directory, phase, size, max_gpu_pct)
        cmd = [str(ROOT / "scripts/run_safe.sh"), str(binary), "300", "16384",
               "--model", str(model), "--phase", phase, "--sizes", str(size),
               "--rows", str(rows if phase == "pp" else 32), "--reps", str(reps), "--hook", str(hook)]
        with gpu_clock.observe() as clock:
            run = subprocess.run(cmd, env={**os.environ, "RUN_SAFE_PASSTHROUGH_STDIO": "1"},
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding="utf-8", errors="replace")
        hook_log = log.read_text(encoding="utf-8") if log.exists() else ""
        preflights = (line.partition("device_pct=")[2] for line in hook_log.splitlines()
                      if line.startswith("# gpu_before ") and "device_pct=" in line)
        for rep, readings in enumerate(preflights, 1):
            print(f"# preflight phase={phase} size={size} rep={rep} device_pct={readings}",
                  file=sys.stderr, flush=True)
        if run.returncode:
            raise RuntimeError(f"Profiler exited {run.returncode}:\n{hook_log}\n" +
                               "\n".join(run.stdout.splitlines()[-20:]))
        if hook_log.splitlines().count("hook_ok") != reps:
            raise ValueError(f"Expected {reps} successful GPU preflights: {hook_log}")
        samples = parse_samples(run.stdout, phase, size, rows if phase == "pp" else 1, reps)
        return select_sample(samples, clock, min_mhz), samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/dory2_profile_attention")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--phase", choices=("pp", "tg"), required=True)
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help="Comma-separated context lengths")
    parser.add_argument("--rows", type=int, default=128, help="PP rows, a multiple of 32 in 32..2048")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--min-mhz", type=float, default=1370)
    parser.add_argument("--max-gpu-pct", type=int, default=12)
    args = parser.parse_args()
    try:
        sizes = [int(n) for n in args.sizes.split(",")]
    except ValueError:
        parser.error("--sizes must be comma-separated integers")
    if not 32 <= args.rows <= 2048 or args.rows % 32:
        parser.error("--rows must be a multiple of 32 in 32..2048")
    min_size = max(128, args.rows) if args.phase == "pp" else 128
    if not sizes or sizes != sorted(set(sizes)) or not all(min_size <= n <= 262144 for n in sizes):
        parser.error(f"--sizes must be increasing and in {min_size}..262144")
    if not 1 <= args.reps <= 100 or not 0 <= args.max_gpu_pct <= 100:
        parser.error("--reps must be 1..100 and --max-gpu-pct must be 0..100")
    if not math.isfinite(args.min_mhz) or args.min_mhz <= 0:
        parser.error("--min-mhz must be positive and finite")

    missing = False
    for size in sizes:
        try:
            (best, eligible), samples = measure(args.binary.resolve(), args.model.resolve(), args.phase,
                                               size, args.rows, args.reps, args.min_mhz, args.max_gpu_pct)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        if best is None:
            print(f"# no eligible clock phase={args.phase} size={size} min_mhz={args.min_mhz:g}",
                  file=sys.stderr, flush=True)
            missing = True
            continue
        sample, mhz, intervals, coverage, busy = best
        rows = args.rows if args.phase == "pp" else 1
        ms = sample["gpu"] / sample["calls"]
        print(f"phase={args.phase} size={size} rows={rows} rep={sample['rep']} calls={sample['calls']} "
              f"gpu_ms_per_call={ms:.6f} query_rows_per_s={rows * 1000 / ms:.2f} "
              f"gpu_mhz={mhz:.1f} gpu_busy_pct={busy:.1f} intervals={intervals} coverage={coverage:.3f} "
              f"eligible={eligible}/{len(samples)} checksum={sample['checksum']}", flush=True)
    return int(missing)


if __name__ == "__main__":
    sys.exit(main())
