#!/usr/bin/env python3
"""Run or compare the fixed cogni-ml Apple Silicon benchmark suites."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
TOKEN_FIELDS = ("inputs", "prefix", "outputs", "prompt_sha256", "output_sha256")
BUILD_DIR = "build/macos-benchmark-native"
RUNNER = f"{BUILD_DIR}/macos_benchmark"
PROFILES = {
    "qwen4": {
        "weights": "resident",
        "kv": "fp16",
        "prefill_batch": 2048,
        "generation_prefill_batch": 1536,
        "mtp": "fixed",
    },
    "inkling2": {
        "weights": "resident",
        "kv": "fp32",
        "passes": 3,
        "prefill": "fast",
        "generation": "greedy",
    },
}
KERNEL_PROFILE_CASES = {
    "prose-w1": {"width": 1, "position": 96, "prompt_case": "prose-greedy"},
    "prose-w2": {"width": 2, "position": 96, "prompt_case": "prose-greedy"},
    "pp-w2048": {"width": 2048, "position": 0, "prompt_case": "pp-2048"},
}
ENV = {
    **{key: os.environ[key] for key in ("PATH", "HOME", "TMPDIR", "DEVELOPER_DIR") if key in os.environ},
    "LC_ALL": "C",
}


def capture(*args):
    return subprocess.check_output(args, cwd=ROOT, env=ENV, text=True).strip()


def mac_hardware():
    displays = json.loads(capture("system_profiler", "SPDisplaysDataType", "-json"))
    gpu = displays["SPDisplaysDataType"][0]
    cores = gpu.get("sppci_cores")
    return {
        "chip": capture("sysctl", "-n", "machdep.cpu.brand_string"),
        "cpu_cores": int(capture("sysctl", "-n", "hw.ncpu")),
        "gpu_cores": int(cores) if cores is not None else None,
        "memory_bytes": int(capture("sysctl", "-n", "hw.memsize")),
        "macos": capture("sw_vers", "-productVersion"),
        "macos_build": capture("sw_vers", "-buildVersion"),
        "crystal": capture("crystal", "--version"),
        "clang": capture("xcrun", "clang", "--version").splitlines()[0],
        "macos_sdk": capture("xcrun", "--sdk", "macosx", "--show-sdk-version"),
    }


def power_state():
    source = capture("pmset", "-g", "batt").splitlines()[0]
    settings = (line.split() for line in capture("pmset", "-g").splitlines())
    mode = next((parts[1] for parts in settings if parts[:1] == ["powermode"]), None)
    return {"source": source, "mode": mode}


def file_state(path):
    state = path.stat()
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


def model_identity(path, before):
    print(f"Fingerprinting {path.name} outside benchmark timings", file=sys.stderr)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if before != file_state(path):
        raise ValueError(f"Model file changed during the benchmark: {path.name}")
    return {"bytes": before[2], "sha256": digest.hexdigest()}


def summarize_samples(samples, repeats):
    cases = {}
    for name, records in samples.items():
        if len(records) != repeats + 1:
            raise ValueError(f"{name}: expected one warmup and {repeats} samples")
        warmup, *measured = records
        if "warmup_profile" not in warmup or any("warmup_profile" in record for record in measured):
            raise ValueError(f"{name}: expected a warmup profile on the first sample only")
        identity = {key: warmup[key] for key in TOKEN_FIELDS}
        metrics = {}
        for record in measured:
            if any(record[key] != value for key, value in identity.items()):
                raise ValueError(f"{name}: token counts or IDs changed across samples")
            if record["metrics"].keys() != warmup["metrics"].keys():
                raise ValueError(f"{name}: metric names changed across samples")
        for key in warmup["metrics"]:
            values = [record["metrics"][key] for record in measured]
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"{name}: invalid {key}")
            metrics[key] = {
                "median": statistics.median(values), "min": min(values),
                "max": max(values), "samples": values,
            }
        cases[name] = {**identity, "metrics": metrics, "warmup_profile": warmup["warmup_profile"]}
    return cases


def ingest_runner_record(record, samples, kernel_profiles):
    if not isinstance(record, dict):
        raise ValueError("The native runner returned a non-object JSON record")
    if "kernel_profile" in record:
        profile = record["kernel_profile"]
        if not isinstance(profile, dict):
            raise ValueError("The native runner returned a malformed kernel profile")
        name = profile.get("case")
        if not isinstance(name, str) or not name:
            raise ValueError("The native runner returned a kernel profile without a case name")
        if name in kernel_profiles:
            raise ValueError(f"{name}: duplicate kernel profile")
        kernel_profiles[name] = profile
        return "kernel_profile", name, len(kernel_profiles)

    name = record.get("case")
    if not isinstance(name, str) or not name:
        raise ValueError("The native runner returned a scored record without a case name")
    records = samples.setdefault(name, [])
    records.append(record)
    return "sample", name, len(records) - 1


def validate_kernel_profiles(kernel_profiles, suite, cases):
    if suite != "qwen4":
        if kernel_profiles:
            raise ValueError("Kernel profiles are supported for Qwen4 only")
        return {}

    expected = KERNEL_PROFILE_CASES.keys()
    if kernel_profiles.keys() != expected:
        raise ValueError("Qwen4: expected exactly the three kernel profile cases")

    for name, spec in KERNEL_PROFILE_CASES.items():
        profile = kernel_profiles[name]
        if not isinstance(profile, dict) or profile.get("case") != name:
            raise ValueError(f"{name}: invalid kernel profile case")
        for field in ("width", "position"):
            if type(profile.get(field)) is not int or profile[field] != spec[field]:
                raise ValueError(f"{name}: invalid kernel profile {field}")
        if not isinstance(profile.get("prompt_sha256"), str):
            raise ValueError(f"{name}: invalid kernel profile prompt_sha256")
        prompt_case = cases.get(spec["prompt_case"])
        if not isinstance(prompt_case, dict) or not isinstance(prompt_case.get("prompt_sha256"), str):
            raise ValueError(f"{name}: missing {spec['prompt_case']} prompt_sha256")
        if profile["prompt_sha256"] != prompt_case["prompt_sha256"]:
            raise ValueError(f"{name}: kernel profile prompt_sha256 differs from {spec['prompt_case']}")
        if type(profile.get("output_id")) is not int or profile["output_id"] < 0:
            raise ValueError(f"{name}: invalid kernel profile output_id")
        kernels = profile.get("kernels")
        if not isinstance(kernels, list) or not kernels:
            raise ValueError(f"{name}: invalid kernel profile kernels")
        launch_count = 0
        for kernel in kernels:
            if not isinstance(kernel, dict):
                raise ValueError(f"{name}: invalid kernel profile dispatch counts")
            launches = kernel.get("launches")
            timed_launches = kernel.get("timed_launches")
            if type(launches) is not int or launches <= 0:
                raise ValueError(f"{name}: invalid kernel profile dispatch counts")
            if type(timed_launches) is not int or not 0 <= timed_launches <= launches:
                raise ValueError(f"{name}: invalid kernel profile sampled counts")
            launch_count += launches

        dispatches = profile.get("dispatches")
        omitted_dispatches = profile.get("omitted_dispatches")
        if type(dispatches) is not int or dispatches <= 0:
            raise ValueError(f"{name}: invalid kernel profile dispatch count")
        if type(omitted_dispatches) is not int or omitted_dispatches < 0:
            raise ValueError(f"{name}: invalid kernel profile omitted dispatch count")
        if launch_count + omitted_dispatches != dispatches:
            raise ValueError(f"{name}: inconsistent kernel profile dispatch counts")

    if kernel_profiles["prose-w1"]["output_id"] != kernel_profiles["prose-w2"]["output_id"]:
        raise ValueError("prose-w1 and prose-w2: different output_id")
    return kernel_profiles


def measure(args):
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("The run command requires native Apple Silicon macOS")
    if not 1 <= args.repeats <= 30:
        raise ValueError("--repeats must be between 1 and 30")
    if (args.suite == "qwen4") != (args.ple is not None):
        raise ValueError("Supply --ple for the Qwen4 suite only")
    revision = capture("git", "rev-parse", "HEAD")
    if capture("git", "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Commit or move tracked edits before generating a comparable report")
    models = {"backbone": args.model.resolve(strict=True)}
    if args.ple is not None:
        models["ple"] = args.ple.resolve(strict=True)
    if any(not path.is_file() for path in models.values()):
        raise ValueError("Every model shard must be a regular file")
    output = args.output.resolve()
    if output in models.values() or output.suffix != ".json":
        raise ValueError("--output must be a separate .json report path")
    model_states = {role: file_state(path) for role, path in models.items()}
    hardware = mac_hardware()
    subprocess.run(["make", "-B", f"BUILD_DIR={BUILD_DIR}", RUNNER],
                   cwd=ROOT, env=ENV, check=True, stdout=sys.stderr)
    if capture("git", "rev-parse", "HEAD") != revision or capture(
        "git", "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Tracked source changed during the build")

    started_at = datetime.now(timezone.utc).isoformat()
    before = power_state()
    samples = defaultdict(list)
    kernel_profiles = {}
    command = [str(ROOT / RUNNER), args.suite, str(args.repeats), str(models["backbone"]),
               str(models.get("ple", ""))]
    with subprocess.Popen(command, cwd=ROOT, env=ENV, stdout=subprocess.PIPE, text=True) as process:
        try:
            for line in process.stdout:
                record = json.loads(line)
                kind, name, index = ingest_runner_record(record, samples, kernel_profiles)
                if kind == "kernel_profile":
                    print(f"{name} (kernel profile)", file=sys.stderr)
                else:
                    label = "warmup" if index == 0 else f"{index}/{args.repeats}"
                    print(f"{name} ({label})", file=sys.stderr)
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise
        if process.wait():
            raise ValueError(f"Native runner exited with status {process.returncode}")
    after = power_state()
    if before != after:
        print("Power source or mode changed during the run", file=sys.stderr)

    expected = {"pp-2048", "pp-8192", "pp-2048-after-2048", "code-greedy", "prose-greedy"}
    if args.suite == "qwen4":
        expected.update(("code-mtp", "prose-mtp"))
    if samples.keys() != expected:
        raise ValueError("The native runner did not return the complete suite")
    cases = summarize_samples(samples, args.repeats)
    kernel_profiles = validate_kernel_profiles(kernel_profiles, args.suite, cases)
    if args.suite == "qwen4":
        for fixture in ("code", "prose"):
            for field in ("prompt_sha256", "output_sha256"):
                if cases[f"{fixture}-greedy"][field] != cases[f"{fixture}-mtp"][field]:
                    raise ValueError(f"{fixture}: MTP differs from greedy ({field})")

    identities = {role: model_identity(path, model_states[role]) for role, path in models.items()}
    report = {
        "contract": {
            "schema": SCHEMA, "revision": revision, "suite": args.suite,
            "profile": PROFILES[args.suite], "repeats": args.repeats, "models": identities,
        },
        "host": {**hardware, "power_start": before, "power_end": after},
        "started_at_utc": started_at, "cases": cases,
    }
    if args.suite == "qwen4":
        report["kernel_profiles"] = kernel_profiles
    return report


def compare_reports(baseline, candidate, selected=None):
    left = baseline["contract"]
    right = candidate["contract"]
    different = sorted(key for key in left.keys() | right.keys() if left.get(key) != right.get(key))
    if different:
        raise ValueError("Different benchmark contract fields: " + ", ".join(different))
    if left.get("schema") != SCHEMA:
        raise ValueError("Unsupported report schema")
    left_cases, right_cases = baseline["cases"], candidate["cases"]
    if not left_cases or left_cases.keys() != right_cases.keys():
        raise ValueError("Reports contain different case names")
    if selected and not set(selected) <= left_cases.keys():
        raise ValueError("Unknown case in --case")
    rows = []
    for name in left_cases:
        if selected and name not in selected:
            continue
        a, b = left_cases[name], right_cases[name]
        for field in TOKEN_FIELDS:
            if a[field] != b[field]:
                raise ValueError(f"{name}: different {field}")
        if a["metrics"].keys() != b["metrics"].keys():
            raise ValueError(f"{name}: different metrics")
        for metric in a["metrics"]:
            old_stats, new_stats = a["metrics"][metric], b["metrics"][metric]
            old_median, new_median = old_stats["median"], new_stats["median"]
            if metric.endswith("_tps"):
                old_best, new_best = old_stats["max"], new_stats["max"]
                median_speedup, best_speedup = new_median / old_median, new_best / old_best
            else:
                old_best, new_best = old_stats["min"], new_stats["min"]
                median_speedup, best_speedup = old_median / new_median, old_best / new_best
            rows.append((name, metric, old_median, new_median, median_speedup,
                         old_best, new_best, best_speedup))
    return rows


def read_report(path):
    with path.open() as stream:
        return json.load(stream)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def print_report(report):
    host = report["host"]
    print(f"{host['chip']} | {host['gpu_cores']} GPU cores | "
          f"{host['memory_bytes'] / 2**30:g} GiB | macOS {host['macos']} ({host['macos_build']})")
    print(f"{'Case':<20} {'Metric':<16} {'Median':>10} {'Min':>10} {'Max':>10}")
    for name, case in report["cases"].items():
        for metric, stats in case["metrics"].items():
            print(f"{name:<20} {metric:<16} {stats['median']:>10.2f} "
                  f"{stats['min']:>10.2f} {stats['max']:>10.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="build Release and measure one suite")
    run.add_argument("suite", choices=PROFILES)
    run.add_argument("--model", type=Path, required=True, help="GGUF or Qwen4 backbone shard")
    run.add_argument("--ple", type=Path, help="Qwen4 PLE shard")
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare", help="compare compatible JSON reports")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--case", action="append", help="compare only this matching case (repeatable)")
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = measure(args)
            write_report(args.output, report)
            print_report(report)
            print(f"Report: {args.output}")
        else:
            baseline, candidate = read_report(args.baseline), read_report(args.candidate)
            rows = compare_reports(baseline, candidate, args.case)
            print(f"{baseline['host']['chip']} → {candidate['host']['chip']}")
            if baseline["host"]["power_end"] != candidate["host"]["power_end"]:
                print("The reported power configurations differ", file=sys.stderr)
            print(f"{'Case':<20} {'Metric':<16} {'Base median':>12} {'New median':>11} "
                  f"{'Median x':>9} {'Base best':>10} {'New best':>10} {'Best x':>9}")
            for name, metric, old_median, new_median, median_speedup, old_best, new_best, best_speedup in rows:
                print(f"{name:<20} {metric:<16} {old_median:>12.2f} {new_median:>11.2f} "
                      f"{median_speedup:>8.3f}x {old_best:>10.2f} {new_best:>10.2f} {best_speedup:>8.3f}x")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"macos_benchmark: {error}\n")


if __name__ == "__main__":
    main()
