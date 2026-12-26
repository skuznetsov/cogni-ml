#!/usr/bin/env python3
"""Profile Dory2 attention with GPU clock filtering and optional paired P8 decode."""

import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from bench_prefill import gpu_preflight
import gpu_clock

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIZES = "4096,16384,65536,131072,262144"

SAMPLE_FIELDS = {"phase", "size", "rows", "rep", "calls", "query_rows", "pairs_per_head",
                 "heads", "start_ms", "end_ms", "gpu_ms", "wall_ms", "checksum"}
DECIMAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def decimal_value(value):
    if not DECIMAL.fullmatch(value):
        raise ValueError("invalid decimal")
    return float(value)


def phases_for(phase, size, p8_hot, refine=False, *, wide=False):
    """Return the native series order for one context length."""
    if p8_hot is None:
        if wide:
            raise ValueError("--p8-wide requires --p8-hot")
        if refine:
            raise ValueError("--p8-refine requires --p8-hot")
        return (phase,)
    if phase != "tg" or size < 129 or not 0 <= p8_hot <= size - 2:
        raise ValueError("--p8-hot requires --phase tg, a smallest size >=129, and 0 <= N <= smallest size - 2")
    label = "tg-p8-wide" if wide else "tg-p8"
    return ("tg", label + "-refined" if refine else label)


def parse_series(output, phases, size, rows, reps):
    """Validate complete, ordered series before consulting clocks.

    Checksums must be stable within each phase. P8 reconstruction can change
    the output relative to FP16, so each phase has its own checksum.
    """
    samples = {phase: [] for phase in phases}
    count = 0
    last_end = None
    for line in output.splitlines():
        if not line.lstrip().startswith("sample"):
            continue
        try:
            if not line.startswith("sample "):
                raise ValueError("malformed sample marker")
            fields = [field.split("=", 1) for field in line.split()[1:]]
            data = dict(fields)
            if len(data) != len(fields) or data.keys() != SAMPLE_FIELDS:
                raise ValueError("duplicate, missing or unexpected fields")
            for key in ("size", "rows", "rep", "calls", "query_rows", "pairs_per_head", "heads"):
                if not data[key].isascii() or not data[key].isdecimal():
                    raise ValueError(f"invalid integer {key}")
            shape = data["phase"], int(data["size"]), int(data["rows"]), int(data["rep"])
            calls = int(data["calls"])
            query_rows = int(data["query_rows"])
            pairs = int(data["pairs_per_head"])
            heads = int(data["heads"])
            start, end, gpu, wall = (decimal_value(data[k]) for k in ("start_ms", "end_ms", "gpu_ms", "wall_ms"))
            checksum = data["checksum"]
            if (count >= len(phases) * reps or
                    shape != (phases[count // reps], size, rows, count % reps + 1) or calls <= 0):
                raise ValueError("unexpected shape or repetition")
            expected_pairs = rows * size - rows * (rows - 1) // 2
            if query_rows != rows * calls or pairs != expected_pairs * calls or heads != 24:
                raise ValueError("inconsistent work denominator")
            if not all(math.isfinite(x) and x > 0 for x in (start, end, gpu, wall)) or end <= start:
                raise ValueError("invalid timing")
            if abs((end - start) - wall) > 0.002 or gpu > wall + max(1.0, wall * 0.01):
                raise ValueError("inconsistent timing boundaries")
            if (not 1 <= len(checksum) <= 16 or any(c not in "0123456789abcdef" for c in checksum) or
                    (len(checksum) > 1 and checksum[0] == "0")):
                raise ValueError("invalid checksum")
            series = samples[shape[0]]
            if ((last_end is not None and start < last_end) or
                    (series and checksum != series[0]["checksum"])):
                raise ValueError("overlapping windows or changed output")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid profiler sample: {line} ({exc})") from exc
        series.append(dict(rep=shape[3], calls=calls, start=start, end=end, gpu=gpu, checksum=checksum))
        last_end = end
        count += 1
    if count != reps * len(phases):
        raise ValueError(f"Expected {reps * len(phases)} samples, received {count}")
    return samples


def parse_samples(output, phase, size, rows, reps):
    """Validate a single native series."""
    return parse_series(output, (phase,), size, rows, reps)[phase]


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


def make_hook(directory, phase, size, limit, *, rest_seconds=0):
    """Create an executable, argument-free launcher for the Crystal Process.run hook."""
    hook = Path(directory) / "preflight"
    log = Path(directory) / "preflight.log"
    module_dir = str(Path(__file__).resolve().parent)
    source = (
        f"#!{sys.executable}\n"
        "import contextlib, sys, time\n"
        "sys.dont_write_bytecode = True\n"
        f"sys.path.insert(0, {module_dir!r})\n"
        "from bench_prefill import gpu_preflight\n"
        f"time.sleep({rest_seconds!r})\n"
        f"with open({str(log)!r}, 'a', encoding='utf-8') as log:\n"
        "    with contextlib.redirect_stderr(log):\n"
        f"        gpu_preflight('attention_{phase}', {size}, {limit})\n"
        "    print('hook_ok', file=log, flush=True)\n"
    )
    hook.write_text(source, encoding="utf-8")
    hook.chmod(0o700)
    return hook, log


def validate_hooks(log, phase, size, limit, phases, reps):
    """Require one successful, fresh idle check for every measured sample."""
    lines = log.splitlines()
    expected = len(phases) * reps
    if len(lines) != 2 * expected:
        raise ValueError(f"Expected {expected} successful GPU preflights: {log}")
    prefix = f"# gpu_before engine=attention_{phase} tokens={size} device_pct="
    results = []
    for i in range(expected):
        line, status = lines[2 * i:2 * i + 2]
        if not line.startswith(prefix) or status != "hook_ok":
            raise ValueError(f"Invalid GPU preflight hook: {line} / {status}")
        readings = line[len(prefix):].split(",")
        if not 3 <= len(readings) <= 6 or any(
                value != "unknown" and (not value.isascii() or not value.isdecimal() or int(value) > 100)
                for value in readings):
            raise ValueError(f"Invalid GPU preflight readings: {line}")
        idle = [value != "unknown" and int(value) <= limit for value in readings]
        if not all(idle[-3:]) or any(all(idle[j:j + 3]) for j in range(len(idle) - 3)):
            raise ValueError(f"GPU preflight did not end at the first idle streak: {line}")
        results.append((phases[i // reps], i % reps + 1, ",".join(readings)))
    return results


def validate_p8_setup(output, size, hot, *, wide=False):
    """Confirm the native process packed the requested prefix once."""
    lines = [line for line in output.splitlines() if line.lstrip().startswith("p8_hot")]
    if len(lines) != 1:
        raise ValueError("Expected one P8 setup record")
    try:
        fields = [field.split("=", 1) for field in lines[0].split()]
        data = dict(fields)
        if len(data) != len(fields) or data.keys() != {"p8_hot", "packed_bytes", "pack_ms"}:
            raise ValueError("invalid fields")
        if (not data["p8_hot"].isascii() or not data["p8_hot"].isdecimal() or
                not data["packed_bytes"].isascii() or not data["packed_bytes"].isdecimal() or
                int(data["p8_hot"]) != hot or int(data["packed_bytes"]) != (size - 1 - hot) * (2560 if wide else 2304) or
                not math.isfinite(decimal_value(data["pack_ms"]))):
            raise ValueError("inconsistent prefix size or packing time")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid P8 setup: {lines[0]} ({exc})") from exc


def measure_series(binary, model, phase, size, rows, reps, min_mhz, max_gpu_pct, p8_hot=None, *, refine=False, wide=False):
    # Each process owns one context length. The hook requires fresh idle
    # readings before every timed repetition, including both paired phases.
    phases = phases_for(phase, size, p8_hot, refine, wide=wide)
    gpu_preflight(f"attention_{phase}", size, max_gpu_pct)
    with tempfile.TemporaryDirectory(prefix="dory2-attention-") as directory:
        hook, log = make_hook(directory, phase, size, max_gpu_pct)
        cmd = [str(ROOT / "scripts/run_safe.sh"), str(binary), "300", "16384",
               "--model", str(model), "--phase", phase, "--sizes", str(size),
               "--rows", str(rows if phase == "pp" else 32), "--reps", str(reps), "--hook", str(hook)]
        if p8_hot is not None:
            cmd.extend(["--p8-hot", str(p8_hot)])
        if refine:
            cmd.append("--p8-refine")
        if wide:
            cmd.append("--p8-wide")
        with gpu_clock.observe() as clock:
            run = subprocess.run(cmd, env={**os.environ, "RUN_SAFE_PASSTHROUGH_STDIO": "1"},
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding="utf-8", errors="replace")
        hook_log = log.read_text(encoding="utf-8") if log.exists() else ""
        if run.returncode:
            raise RuntimeError(f"Profiler exited {run.returncode}:\n{hook_log}\n" +
                               "\n".join(run.stdout.splitlines()[-20:]))
        hooks = validate_hooks(hook_log, phase, size, max_gpu_pct, phases, reps)
        if p8_hot is not None:
            validate_p8_setup(run.stdout, size, p8_hot, wide=wide)
        samples = parse_series(run.stdout, phases, size, rows if phase == "pp" else 1, reps)
        for label, rep, readings in hooks:
            print(f"# preflight phase={label} size={size} rep={rep} device_pct={readings}",
                  file=sys.stderr, flush=True)
        return {label: (select_sample(samples[label], clock, min_mhz), samples[label]) for label in phases}


def measure(binary, model, phase, size, rows, reps, min_mhz, max_gpu_pct):
    """Measure a single phase, preserving the original return shape."""
    return measure_series(binary, model, phase, size, rows, reps, min_mhz, max_gpu_pct)[phase]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/dory2_profile_attention")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--phase", choices=("pp", "tg"), required=True)
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help="Comma-separated context lengths")
    parser.add_argument("--p8-hot", type=int, metavar="N",
                        help="Pair TG with P8 cold prefix and N preceding FP16 rows")
    parser.add_argument("--p8-refine", action="store_true",
                        help="Use spare P8 exception records for large rounding errors")
    parser.add_argument("--p8-wide", action="store_true",
                        help="Force the 160-byte P8 head layout on the same input")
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
    try:
        phases_for(args.phase, sizes[0], args.p8_hot, args.p8_refine, wide=args.p8_wide)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.reps <= 100 or not 0 <= args.max_gpu_pct <= 100:
        parser.error("--reps must be 1..100 and --max-gpu-pct must be 0..100")
    if not math.isfinite(args.min_mhz) or args.min_mhz <= 0:
        parser.error("--min-mhz must be positive and finite")

    missing = False
    for size in sizes:
        try:
            series = measure_series(args.binary.resolve(), args.model.resolve(), args.phase,
                                    size, args.rows, args.reps, args.min_mhz, args.max_gpu_pct, args.p8_hot,
                                    refine=args.p8_refine, wide=args.p8_wide)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        for phase, ((best, eligible), samples) in series.items():
            if best is None:
                print(f"# no eligible clock phase={phase} size={size} min_mhz={args.min_mhz:g}",
                      file=sys.stderr, flush=True)
                missing = True
                continue
            sample, mhz, intervals, coverage, busy = best
            rows = args.rows if phase == "pp" else 1
            ms = sample["gpu"] / sample["calls"]
            hot = f" p8_hot={args.p8_hot}" if phase.startswith("tg-p8") else ""
            print(f"phase={phase} size={size} rows={rows} rep={sample['rep']} calls={sample['calls']} "
                  f"gpu_ms_per_call={ms:.6f} query_rows_per_s={rows * 1000 / ms:.2f} "
                  f"gpu_mhz={mhz:.1f} gpu_busy_pct={busy:.1f} intervals={intervals} coverage={coverage:.3f} "
                  f"eligible={eligible}/{len(samples)} checksum={sample['checksum']}{hot}", flush=True)
    return int(missing)


if __name__ == "__main__":
    sys.exit(main())
