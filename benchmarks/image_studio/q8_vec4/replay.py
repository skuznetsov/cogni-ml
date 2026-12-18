"""Replay frozen Qwen Image Q8 projections without touching the serving shaders."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
from statistics import fmean, median
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHADER = ROOT / "src/ml/metal/kernels/qwen_image21/qwen_image21.metal"
DEFINES = "#define QI21_Q8_STATIC_SLOTS 1\n#define QI21_Q8_STATIC_8_ROWS 1\n"


def build(out):
    source = SHADER.read_text()
    if "#ifdef QI21_Q8_VEC4" not in source:
        raise ValueError("Missing Qwen Q8 four-channel specialization")
    (out / "vec4.metal").write_text(DEFINES + "#define QI21_Q8_VEC4 1\n" + source)
    (out / "baseline.metal").write_text(DEFINES + source)
    shutil.copyfile(HERE / "probe.cr", out / "probe.cr")
    shutil.copyfile(SHADER.with_name("q8_pack.metal"), out / "pack.metal")
    env = os.environ.copy()
    paths = subprocess.check_output(["crystal", "env", "CRYSTAL_PATH"], text=True).strip()
    env["CRYSTAL_PATH"] = str(ROOT) + os.pathsep + paths
    env["SDKROOT"] = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    bridge = shlex.quote(str(ROOT / "build/bridge.o"))
    flags = f"-fuse-ld=/usr/bin/ld {bridge} -framework Metal -framework Foundation -lc++"
    subprocess.run(["crystal", "build", "--release", "--threads", "2", "probe.cr",
                    "-o", "probe", "--link-flags=" + flags], cwd=out, env=env, check=True)


def summarize(log):
    events = [json.loads(s) for s in log.read_text().splitlines() if s.startswith("{")]
    a, b, wins, drift, packs = [], [], [], [], []
    for row in events:
        if row["event"] == "pack":
            packs.append(median(row["warm_ms"]))
        if row["event"] != "projection" or row["cycle"] == 0:
            continue
        order, times = row["order"], row["gpu_ms"]
        if len(times) != 4 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("Invalid GPU time")
        control = fmean(t for arm, t in zip(order, times) if arm == "A")
        other = fmean(t for arm, t in zip(order, times) if arm != "A")
        if order in ("ABBA", "BAAB"):
            a.append(control)
            b.append(other)
            wins.append(other < control)
        elif order in ("ACCA", "CAAC"):
            drift.append(abs(other / control - 1))
    completed = [row["compared"] for row in events if row["event"] == "completed"]
    if completed != [234] or (len(a), len(drift), len(packs)) != (36, 18, 9):
        raise ValueError("Incomplete Q8 replay")
    return dict(stock_ms=fmean(a), vec4_ms=fmean(b), time_delta_pct=100 * (sum(b) / sum(a) - 1),
                wins=sum(wins), groups=len(a), aa_median_abs_pct=100 * median(drift),
                pack_ms=median(packs), compared=completed[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path, help="New directory for binaries, logs and outputs")
    parser.add_argument("fixtures", nargs="+", type=Path, help="Directories with manifest.json")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    build(out)
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG", "HOME", "USER", "LOGNAME")
           if k in os.environ}
    options = json.loads((HERE.parent / "baseline-env.json").read_text())
    env.update({k: v for k, v in options.items() if k.startswith(("COGNI_RUN_SAFE_", "RUN_SAFE_"))
                or k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    env["COGNI_METAL_PIPELINE_PROFILE"] = "1"
    for index, fixture in enumerate(args.fixtures):
        case = out / f"case-{index:02}"
        case.mkdir()
        log = case / "measure.log"
        with log.open("x") as stream:
            subprocess.run([ROOT / "scripts/run_safe.sh", out / "probe", "210", "22000",
                            args.weights.resolve(), fixture.resolve(), case / "vec4"],
                           cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        for layer in ("00", "15", "31"):
            for op in ("q", "k", "out"):
                name = f"layer-{layer}-{op}-output.f32"
                subprocess.run(["/usr/bin/cmp", fixture / name, case / "vec4" / name], check=True)
        result = dict(fixture=str(fixture.resolve()), **summarize(log))
        (case / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
