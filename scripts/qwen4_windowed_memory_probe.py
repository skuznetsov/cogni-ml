#!/usr/bin/env python3
"""Run the Qwen4 fixture in both windowed staging modes on Apple Silicon."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

from qwen_memory_sample import command_text, parse_free_percent


PROMPT_WORDS = "one and two in red with blue from Paris through London over water near land before time after night under light".split()
PROMPT_HASH = "7a1f3fdb4f13a2e89afedca00f7b3fb056957356bfc73a8a707126e5414cba75"
EXPECTED_IDS = [11751, 13, 561, 6511]
EXPECTED_BYTES = b" Paris. The capital\n"
SYSCTL = "/usr/sbin/sysctl"


def sample():
    swap, pressure = command_text([
        SYSCTL, "-n", "vm.swapusage", "kern.memorystatus_vm_pressure_level"
    ]).splitlines()
    used = re.search(r"\bused\s*=\s*(\d+(?:\.\d+)?)([BKMGT])", swap)
    if used is None:
        raise ValueError(f"Could not parse swap used: {swap}")
    vm_stats = command_text(["/usr/bin/vm_stat"])
    swapouts = re.search(r"^Swapouts:\s+(\d+)\.", vm_stats, re.MULTILINE)
    if swapouts is None:
        raise ValueError("vm_stat did not report swapouts")
    return {
        "monotonic_s": time.monotonic(),
        "free_pct": parse_free_percent(command_text(["/usr/bin/memory_pressure", "-Q"])),
        "pressure_level": int(pressure),
        "swap_used_mib": round(float(used[1]) * 1024 ** ("BKMGT".index(used[2]) - 2), 3),
        "swapouts_pages": int(swapouts[1]),
    }


def read_trace(log, field):
    value = re.search(rf"^{field}=(\[.*\])$", log, re.MULTILINE)
    return json.loads(value[1]) if value else None


def run_mode(runner, output, mode, arguments):
    command = [str(runner), "/usr/bin/time", "180", "0", "-l", *arguments]
    if mode == "pread":
        command.append("--staging-pread")
    env = dict(os.environ, RUN_SAFE_PASSTHROUGH_STDIO="1", LC_ALL="C")
    stdout_path = output / f"{mode}.stdout"
    stderr_path = output / f"{mode}.stderr"
    samples = []
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr, \
            (output / f"{mode}.memory.jsonl").open("w") as telemetry:
        def record(phase):
            row = dict(sample(), phase=phase)
            samples.append(row)
            print(json.dumps(row), file=telemetry, flush=True)

        record("before")
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr)
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    record("running")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
        record("after")

    log = stderr_path.read_text(errors="replace")
    prompt_ids = read_trace(log, "prompt_ids")
    generated_ids = read_trace(log, "generated_ids")
    prompt_hash = hashlib.sha256(json.dumps(prompt_ids, separators=(",", ":")).encode()).hexdigest()
    rss = re.search(r"^\s*(\d+)\s+maximum resident set size$", log, re.MULTILINE)
    elapsed = re.search(r"^\s*(\d+(?:\.\d+)?)\s+real\s+", log, re.MULTILINE)
    return {
        "staging": mode,
        "exit_code": process.returncode,
        "fixture_match": prompt_hash == PROMPT_HASH and generated_ids == EXPECTED_IDS
        and stdout_path.read_bytes() == EXPECTED_BYTES,
        "generated_ids": generated_ids,
        "process_seconds": float(elapsed[1]) if elapsed else None,
        "peak_rss_bytes": int(rss[1]) if rss else None,
        "running_samples": sum(row["phase"] == "running" for row in samples),
        "min_free_pct": min(row["free_pct"] for row in samples),
        "pressure_levels": sorted({row["pressure_level"] for row in samples}),
        "swap_start_mib": samples[0]["swap_used_mib"],
        "swap_peak_mib": max(row["swap_used_mib"] for row in samples),
        "swap_end_mib": samples[-1]["swap_used_mib"],
        "swapouts_pages_delta": samples[-1]["swapouts_pages"] - samples[0]["swapouts_pages"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="built qwen4-generate CLI")
    parser.add_argument("shard_prefix", help="GGUF path prefix before -00001-of-00002.gguf")
    parser.add_argument("output", type=Path, help="new directory for trace and memory logs")
    parser.add_argument("--first", choices=("mmap", "pread"), default="mmap")
    parser.add_argument("--cache-dense-weights", action="store_true", help="retain dense Metal views in both runs")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("the probe requires an Apple Silicon Mac")
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        parser.error("binary must be an executable qwen4-generate")
    backbone = Path(args.shard_prefix + "-00001-of-00002.gguf")
    ple = Path(args.shard_prefix + "-00002-of-00002.gguf")
    if not backbone.is_file() or not ple.is_file():
        parser.error("both GGUF shards must exist")

    args.output.mkdir(parents=True)
    host = {
        "hardware_memory_bytes": int(command_text([SYSCTL, "-n", "hw.memsize"])),
        "chip": command_text([SYSCTL, "-n", "machdep.cpu.brand_string"]).strip(),
        "macos": platform.mac_ver()[0],
        "prefill_batch": 128,
        "cache_dense_weights": args.cache_dense_weights,
    }
    prompt = " " + " ".join(PROMPT_WORDS[i % len(PROMPT_WORDS)] for i in range(2047)) + " The capital of France is"
    arguments = [str(args.binary.resolve()), "--backbone", str(backbone), "--ple", str(ple),
                 "--prompt", prompt, "--context", "2056", "--tokens", "4", "--trace",
                 "--metal-graph", "--prefill-batch", "128"]
    if args.cache_dense_weights:
        arguments.append("--cache-dense-weights")
    runner = Path(__file__).resolve().with_name("run_safe.sh")
    modes = (args.first, "pread" if args.first == "mmap" else "mmap")
    report = {"host": host, "runs": []}
    for mode in modes:
        report["runs"].append(run_mode(runner, args.output, mode, arguments))
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if all(run["exit_code"] == 0 and run["fixture_match"] and run["running_samples"]
                    and run["peak_rss_bytes"] and run["process_seconds"] for run in report["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
