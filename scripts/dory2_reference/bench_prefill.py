#!/usr/bin/env python3
"""Compare warm Dory2 prefill on matching GGUF weights and token IDs, one process at a time."""

import argparse
import contextlib
import math
import os
from pathlib import Path
import plistlib
import statistics
import subprocess
import sys
import time
from xml.parsers.expat import ExpatError

ROOT = Path(__file__).resolve().parents[2]
PROMPT = ("10,25708,1010,11,1010,10,3263,1010,88427,2342,1593,3403,10693,1058,"
          "35858,119685,1152,1138,30549,11449,11,1010,10,1503,19464,1010,12,13").split(",")
DECODE = "3173,1102,1337,119685,1152,1138,30549,11449"


def read_ids(path, parser):
    ids = [x.strip() for x in path.read_text().split(",")]
    if not all(x.isascii() and x.isdecimal() and 0 <= int(x) < 131072 for x in ids):
        parser.error(f"Expected comma-separated Dory2 token IDs in 0..131071 in {path}")
    return ids


def gpu_utilization():
    """Read the Apple GPU's device-wide busy percentage, if available."""
    try:
        data = subprocess.check_output(
            ["/usr/sbin/ioreg", "-a", "-r", "-c", "AGXAccelerator", "-d", "1"],
            stderr=subprocess.DEVNULL, timeout=3)
        device, = plistlib.loads(data)
        pct = device["PerformanceStatistics"]["Device Utilization %"]
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException,
            ExpatError, KeyError, TypeError, ValueError):
        return None
    return pct if type(pct) is int and 0 <= pct <= 100 else None


def gpu_preflight(engine, count, limit):
    # The first counter after process exit can still include the preceding
    # engine's final decode. Require a fresh streak, even after a busy sample.
    readings = []
    streak = 0
    for _ in range(6):
        if readings:
            time.sleep(1)
        pct = gpu_utilization()
        readings.append(pct)
        if limit is not None and (pct is None or pct > limit):
            streak = 0
        else:
            streak += 1
        if streak == 3:
            break
    values = ",".join("unknown" if n is None else str(n) for n in readings)
    print(f"# gpu_before engine={engine} tokens={count} device_pct={values}", file=sys.stderr, flush=True)
    if streak < 3:
        raise SystemExit(f"Skipping {engine} launch: expected three GPU readings at or below {limit}%")


def phase_stamps(row, sample):
    try:
        ns = tuple(int(row[key]) for key in ("start_ns", "split_ns", "end_ns"))
    except (KeyError, ValueError) as err:
        raise ValueError("Missing GPU clock boundaries. Rebuild both benchmark runners.") from err
    if ns[0] < 0 or any(b <= a or abs((b - a) / 1e6 - ms) > 0.001
                        for a, b, ms in zip(ns, ns[1:], sample)):
        raise ValueError("GPU clock boundaries disagree with the reported phase times")
    return ns


def measure(exe, args, count, decode, *, engine, flash=False, prompt=None):
    ids = ",".join(prompt[:count] if prompt else (PROMPT[i % len(PROMPT)] for i in range(count)))
    cmd = [ROOT / "scripts/run_safe.sh", exe, "300", "16384", "--model", args.model,
           "--loops", "2", "--ids", ids, "--bench", "--decode-ids", ",".join(decode),
           "--warmup", str(args.warmup), "--repeat", str(args.repeat)]
    if flash:
        cmd.extend(["--flash", "1"])
    gpu_preflight(engine, count, args.max_gpu_pct)
    if args.gpu_clock:
        import gpu_clock
    with gpu_clock.observe() if args.gpu_clock else contextlib.nullcontext() as clock:
        # The reference logs raw token bytes alongside ASCII timing rows.
        run = subprocess.run(cmd, env={**os.environ, "RUN_SAFE_PASSTHROUGH_STDIO": "1"},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if run.returncode:
        raise SystemExit("\n".join(run.stdout.splitlines()[-15:]))
    if flash and not any(line.split() == ["llama_context:", "flash_attn", "=", "enabled"]
                         for line in run.stdout.splitlines()):
        raise ValueError("The reference did not confirm Flash Attention")
    samples = []
    stamps = []
    for line in run.stdout.splitlines():
        if not line.startswith("sample "):
            continue
        row = dict(field.split("=", 1) for field in line.split()[1:])
        if (int(row["index"]), int(row["prefill_tokens"]), int(row["decode_tokens"])) != (len(samples), count, len(decode)):
            raise ValueError(f"Unexpected sample from {exe}: {line}")
        sample = float(row["prefill_ms"]), float(row["decode_ms"])
        if not all(math.isfinite(ms) and ms > 0 for ms in sample):
            raise ValueError(f"Invalid timing from {exe}: {line}")
        if args.gpu_clock:
            ns = phase_stamps(row, sample)
            if stamps and ns[0] < stamps[-1][-1]:
                raise ValueError("Overlapping GPU clock windows")
            stamps.append(ns)
        samples.append(sample)
    if len(samples) != args.repeat:
        raise ValueError(f"Expected {args.repeat} samples from {exe}, received {len(samples)}")

    def phase_clock(index, phase_index):
        start, end = stamps[index][phase_index:phase_index + 2]
        return gpu_clock.summarize(clock, start / 1e6, end / 1e6)

    results = []
    for i, (phase, length) in enumerate((("prefill", count), ("decode", len(decode)))):
        eligible = range(len(samples))
        if args.min_gpu_mhz is not None:
            clocks = [phase_clock(k, i) for k in eligible]
            eligible = [k for k, summary in enumerate(clocks)
                        if summary is not None and summary[0] >= args.min_gpu_mhz]
            if not eligible:
                raise SystemExit(f"No eligible repetition for engine={engine} tokens={count} phase={phase} "
                                 f"at or above {args.min_gpu_mhz:g} MHz")
        index = min(eligible, key=lambda k: samples[k][i])
        ms = samples[index][i]
        results.extend((ms, statistics.median(samples[k][i] for k in eligible)))
        info = f"# best engine={engine} tokens={count} phase={phase} index={index} ms={ms:.3f} tps={1000 * length / ms:.2f}"
        if args.gpu_clock:
            summary = clocks[index] if args.min_gpu_mhz is not None else phase_clock(index, i)
            if summary is None:
                info += " gpu_mhz=unknown"
            else:
                mhz, intervals, coverage = summary
                info += f" gpu_mhz={mhz:.1f} intervals={intervals} coverage={coverage:.3f}"
            if args.min_gpu_mhz is not None:
                info += f" eligible={len(eligible)}/{len(samples)} min_gpu_mhz={args.min_gpu_mhz:g}"
        print(info, file=sys.stderr, flush=True)
    return tuple(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--native", type=Path, default=ROOT / "build/dory2")
    parser.add_argument("--reference-flash", action="store_true",
                        help="Require Flash Attention in the pinned llama.cpp reference")
    parser.add_argument("--ids-file", type=Path,
                        help="Take prefixes of comma-separated token IDs without repeating them")
    parser.add_argument("--decode-ids-file", type=Path,
                        help="Force this comma-separated continuation on both engines (default 8 IDs)")
    parser.add_argument("--lengths", nargs="+", type=int, default=[16, 28, 32, 64, 128, 256])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--max-gpu-pct", type=int,
                        help="Require three consecutive GPU readings at or below this percentage in six attempts")
    parser.add_argument("--gpu-clock", action="store_true",
                        help="Sample active MHz for the fastest phases via noninteractive sudo powermetrics on macOS")
    parser.add_argument("--min-gpu-mhz", type=float,
                        help="Exclude phases below this active GPU frequency or without valid coverage (requires --gpu-clock)")
    args = parser.parse_args()
    if args.max_gpu_pct is not None and not 0 <= args.max_gpu_pct <= 100:
        parser.error("--max-gpu-pct must be between 0 and 100")
    if args.min_gpu_mhz is not None:
        if not args.gpu_clock:
            parser.error("--min-gpu-mhz requires --gpu-clock")
        if not math.isfinite(args.min_gpu_mhz) or args.min_gpu_mhz <= 0:
            parser.error("--min-gpu-mhz must be positive and finite")
    decode = read_ids(args.decode_ids_file, parser) if args.decode_ids_file else DECODE.split(",")
    n = len(decode)
    if args.repeat < 1 or args.warmup < 1 or not all(1 <= length <= 4096 - n for length in args.lengths):
        parser.error("Use positive repetitions, warmups and lengths, with prompt + decode <= 4096")
    prompt = read_ids(args.ids_file, parser) if args.ids_file else None
    if prompt and len(prompt) < max(args.lengths):
        parser.error("Too few prompt token IDs for the requested lengths")
    if args.reference_flash:
        print("# llama.cpp reference with Flash Attention enabled", flush=True)
    print("tokens native_min_ms native_median_ms ref_min_ms ref_median_ms best_pp_speedup "
          f"native_decode{n}_min_ms ref_decode{n}_min_ms native_best_pp_tps ref_best_pp_tps "
          f"native_best_gen_tps ref_best_gen_tps native_decode{n}_median_ms ref_decode{n}_median_ms", flush=True)
    for i, count in enumerate(args.lengths):
        # Alternate process order between lengths. State resets precede timing.
        engines = [("native", args.native, False), ("reference", args.reference, args.reference_flash)]
        if i % 2:
            engines.reverse()
        results = [measure(exe.resolve(), args, count, decode, engine=engine, flash=flash, prompt=prompt)
                   for engine, exe, flash in engines]
        native, ref = reversed(results) if i % 2 else results
        print(f"{count} {native[0]:.3f} {native[1]:.3f} {ref[0]:.3f} {ref[1]:.3f} "
              f"{ref[0] / native[0]:.3f} {native[2]:.3f} {ref[2]:.3f} "
              f"{count * 1000 / native[0]:.2f} {count * 1000 / ref[0]:.2f} "
              f"{n * 1000 / native[2]:.2f} {n * 1000 / ref[2]:.2f} {native[3]:.3f} {ref[3]:.3f}", flush=True)


if __name__ == "__main__":
    main()
