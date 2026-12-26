#!/usr/bin/env python3
"""Rank complete free-greedy Dory2 decode windows after a real prefill."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from bench_attention import decimal_value, make_hook, validate_hooks
from bench_prefill import ROOT, gpu_preflight, read_ids
import gpu_clock

MIN_MHZ = 1370
SAMPLE = {"phase", "size", "rows", "rep", "calls", "start_ms", "end_ms", "wall_ms", "checksum"}


def fields(line, marker, expected):
    parts = line.split()
    data = dict(item.split("=", 1) for item in parts[1:])
    if parts[0] != marker or len(data) != len(parts) - 1 or data.keys() != expected:
        raise ValueError(f"Invalid {marker} record")
    return data


def token(value):
    if not value.isascii() or not value.isdecimal() or int(value) >= 131072:
        raise ValueError("Invalid greedy token")
    return int(value)


def validate_cache(text, mode, size, steps, hot, protect, wide_from_cold_rows=None):
    if wide_from_cold_rows is not None and (mode != "p8" or not 1 <= wide_from_cold_rows < 262144):
        raise ValueError("Invalid P8 wide prefix cutoff")
    plans = [s for s in text.splitlines() if s.lstrip().startswith("p8_metal")]
    if len(plans) != int(mode == "p8"):
        raise ValueError("Missing or unexpected P8 cache plan")
    if not plans:
        return
    expected = {
        "p8_metal", "refined", "gpu_pack", "cold_rows", "freeze_ms",
        "allocated_kv_bytes", "dense_kv_bytes", "fp16_slots", "compact_slots"}
    if wide_from_cold_rows is not None:
        expected.add("wide_from_cold_rows")
    plan = fields("cache " + plans[0], "cache", expected)
    frozen = decimal_value(plan["freeze_ms"])
    cold = size - hot
    if (any(plan[key] != "true" for key in ("p8_metal", "refined", "gpu_pack")) or
            plan["cold_rows"] != str(cold) or not math.isfinite(frozen) or frozen <= 0):
        raise ValueError("Unexpected P8 packing mode or prefix")
    dense, compact = (plan[key].split(",") if plan[key] else []
                      for key in ("fp16_slots", "compact_slots"))
    if wide_from_cold_rows is not None and (
            plan["wide_from_cold_rows"] != str(wide_from_cold_rows) or
            (cold >= wide_from_cold_rows and compact)):
        raise ValueError("P8 storage differs from the requested wide prefix cutoff")
    # Two-loop Dory has nine KV slots. A slot is dense, compact or wide.
    slots = dense + compact
    if (len(dense) != protect or len(set(slots)) != len(slots) or
            any(len(x) != 1 or x not in "012345678" for x in slots)):
        raise ValueError("Invalid Dory2 KV slot map")
    dense_bytes = 9 * (size + steps) * 4096
    # Replace only the cold rows and include the shared 256-entry FP32 LUT.
    saved = cold * ((4096 - 2304) * len(compact) + (4096 - 2560) * (9 - len(slots)))
    if (plan["dense_kv_bytes"] != str(dense_bytes) or
            plan["allocated_kv_bytes"] != str(dense_bytes - saved + 1024)):
        raise ValueError("KV allocation differs from the recorded P8 slot map")


def parse_series(text, mode, size, steps, reps, hot, protect, *, wide_from_cold_rows=None):
    """Validate counts, raw-clock boundaries and every generated ID before ranking."""
    validate_cache(text, mode, size, steps, hot, protect, wide_from_cold_rows)
    lines = [s for s in text.splitlines() if s.lstrip().startswith(("prefill_tokens", "sample", "output"))]
    if len(lines) != 1 + 2 * reps or not lines[0].startswith("prefill_tokens="):
        raise ValueError("Missing or duplicate decode records")
    setup = fields("setup " + lines[0], "setup", {"prefill_tokens", "phase", "seed", "hot", "protect"})
    if (setup["phase"], setup["prefill_tokens"], setup["hot"], setup["protect"]) != (
            mode, str(size), str(hot), str(protect)):
        raise ValueError("Wrong decode setup")
    seed = token(setup["seed"])
    samples, reference = [], None
    for rep in range(1, reps + 1):
        row = fields(lines[2 * rep - 1], "sample", SAMPLE)
        output = fields(lines[2 * rep], "output", {"rep", "seed", "ids", "checksum"})
        if ((row["phase"], row["size"], row["rows"], row["rep"], row["calls"]) !=
                (mode, str(size), "1", str(rep), str(steps)) or
                output["rep"] != str(rep) or token(output["seed"]) != seed):
            raise ValueError("Unexpected decode work or repetition")
        start, end, wall = (decimal_value(row[key]) for key in ("start_ms", "end_ms", "wall_ms"))
        if (not all(math.isfinite(x) and x > 0 for x in (start, end, wall)) or end <= start or
                abs(end - start - wall) > 0.002 or (samples and start < samples[-1]["end"])):
            raise ValueError("Invalid decode window")
        ids = [token(x) for x in output["ids"].split(",")]
        if seed in (2, 11) or any(x in (2, 11) for x in ids[:-1]):
            raise ValueError("Decode window continued past EOS, reduce --steps or change the prompt")
        checksum = 0
        for value in ids:
            checksum = ((checksum * 1000003) ^ value) & ((1 << 64) - 1)
        if (len(ids) != steps or str(checksum) != row["checksum"] or output["checksum"] != row["checksum"]
                or (reference is not None and reference != ids)):
            raise ValueError("Changed or incomplete free-greedy continuation")
        reference = ids
        samples.append(dict(rep=rep, start=start, end=end, wall=wall))
    return samples, [seed, *reference]


def rank(samples, clocks):
    eligible = []
    for sample in samples:
        data = gpu_clock.summarize(clocks, sample["start"], sample["end"], include_utilization=True)
        if data is None:
            continue
        mhz, intervals, coverage, busy = data
        if (math.isfinite(mhz) and mhz >= MIN_MHZ and intervals > 0 and
                0 < coverage <= 1 and 0 < busy <= 100 + 1e-5):
            eligible.append((sample, mhz, min(100.0, busy), coverage))
    return min(eligible, key=lambda entry: entry[0]["wall"], default=None), len(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/dory2_profile_p8_decode")
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--mode", choices=("p8", "dense"), default="p8")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--hot", type=int, default=1024)
    parser.add_argument("--protect", type=int, default=2)
    parser.add_argument("--wide-from-cold-rows", type=int,
                        help="Use wide P8 for every converted slot at or above this frozen prefix length")
    parser.add_argument("--rest-seconds", type=int, default=9, help="Untimed pause before each idle check")
    parser.add_argument("--max-gpu-pct", type=int, default=12)
    args = parser.parse_args()
    prompt = read_ids(args.ids_file, parser)
    size = len(prompt)
    cutoff = args.wide_from_cold_rows
    if cutoff is not None and (args.mode != "p8" or not 1 <= cutoff < 262144):
        parser.error("--wide-from-cold-rows requires P8 and a cutoff in 1..262143")
    if (not 1 <= args.steps <= 262144 - size or not 1 <= args.reps <= 100 or
            not 0 <= args.max_gpu_pct <= 100 or not 0 <= args.rest_seconds <= 60 or
            args.reps * (args.rest_seconds + 2) >= 300 or
            not 0 <= args.protect < 9 or not 0 <= args.hot <= 262144 or
            (args.mode == "p8" and (size < 128 or args.hot >= size))):
        parser.error("Invalid prompt, decode length, repetitions, P8 plan or idle check")

    # Fingerprint the actual work before starting the sampler. Equal-length
    # prompts and checkpoint filenames alone cannot identify paired runs.
    prompt_bytes = (",".join(str(int(x)) for x in prompt) + "\n").encode("ascii")
    with args.model.open("rb") as model:
        model_sha = hashlib.file_digest(model, "sha256").hexdigest()
    print(f"model_sha256={model_sha} prompt_sha256={hashlib.sha256(prompt_bytes).hexdigest()}", flush=True)
    gpu_preflight("decode", size, args.max_gpu_pct)
    with tempfile.TemporaryDirectory(prefix="dory2-decode-") as directory:
        ids_file = Path(directory) / "prompt.ids"
        ids_file.write_bytes(prompt_bytes)
        hook, log = make_hook(directory, "decode", size, args.max_gpu_pct, rest_seconds=args.rest_seconds)
        cmd = [ROOT / "scripts/run_safe.sh", args.binary.resolve(), "300", "22000", args.model.resolve(),
               ids_file, args.mode, str(args.steps), str(args.reps), str(args.hot),
               str(args.protect), hook]
        if cutoff is not None:
            cmd.append(str(cutoff))
        with gpu_clock.observe() as clocks:
            run = subprocess.run(cmd, env={**os.environ, "RUN_SAFE_PASSTHROUGH_STDIO": "1"},
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode:
            raise SystemExit("\n".join(run.stdout.splitlines()[-12:]))
        hooks = validate_hooks(log.read_text(), "decode", size, args.max_gpu_pct, [args.mode], args.reps)
        for mode, rep, readings in hooks:
            print(f"# preflight mode={mode} rep={rep} device_pct={readings}", file=sys.stderr)
    samples, ids = parse_series(run.stdout, args.mode, size, args.steps, args.reps, args.hot, args.protect,
                                wide_from_cold_rows=cutoff)
    for line in run.stdout.splitlines():
        if line.startswith("p8_metal="):
            print(line)
    digest = hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()
    print(f"mode={args.mode} prompt={size} steps={args.steps} seed_and_output_sha256={digest}")
    best, count = rank(samples, clocks)
    if not best:
        raise SystemExit(f"No eligible {args.mode} window at >= {MIN_MHZ} MHz")
    row, mhz, busy, coverage = best
    print(f"best rep={row['rep']} tok_per_sec={1000 * args.steps / row['wall']:.3f} "
          f"wall_ms={row['wall']:.3f} gpu_mhz={mhz:.1f} gpu_busy_pct={busy:.1f} "
          f"coverage={coverage:.3f} eligible={count}/{args.reps}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from error
