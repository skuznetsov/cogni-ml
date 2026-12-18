"""Compare Qwen Image MM128 gate/up loaders with frozen Q5_K inputs on M2 Max."""
import argparse
from collections import Counter
from hashlib import sha256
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
KERNELS = ROOT / "src/ml/metal/kernels"
SOURCE = KERNELS / "shared/gemm_mm.metal"
# Re-audit the loader boundary, thread geometry and order before changing this pin.
SOURCE_SHA = "b0128d8346c30500af18f289f2c5514c1b84265984ba6bf1e4c34f2b7099b6ba"
FLAGS = "#define MM_Q56_F32OUT_128 1\n#define MM_Q5_MM128_INPUT_FIRST 1\n"
LAYERS = ("layer-00", "layer-15", "layer-31")


def shaders(out, loaders):
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Recheck MM128 staging and K order against the new production source")
    src = raw.decode()
    start = src.index("static inline void stage_f32out_q5_weights(")
    end = src.index("kernel void MM_F32OUT_Q5_KERNEL(", start)
    # Only change how the weight panel is filled. Keep all MMA and activation
    # loads, double buffering, barriers and final rounding in the shared code.
    stage = (HERE / "stage.metal").read_text()
    candidate = src[:start] + f"#define Q5_LOADERS {loaders}\n" + stage + "\n" + src[end:]
    for panel, step, count in (("sa", "0", 1), ("sa_n", "iter + 1", 2)):
        old = f"stage_f32out_q5_weights({panel}, xw, il, il0, tiitg);"
        new = f"stage_f32out_q5_weights({panel}, w_raw, tgpig.y, {step}, tiitg);"
        if candidate.count(old) != count:
            raise ValueError("Unexpected Q5_K stage calls")
        candidate = candidate.replace(old, new)
    (out / "baseline.metal").write_text(FLAGS + src)
    (out / "vec4.metal").write_text(FLAGS + candidate)
    shutil.copyfile(HERE / "pack.metal", out / "pack.metal")
    shutil.copyfile(KERNELS / "qwen35/ffn_qwen35.metal", out / "convert.metal")


def build(out, loaders):
    shaders(out, loaders)
    compile_probe(out, HERE / "probe.cr")


def compile_probe(out, probe):
    shutil.copyfile(probe, out / "probe.cr")
    shutil.copyfile(HERE / "common.cr", out / "common.cr")
    env = os.environ.copy()
    paths = subprocess.check_output(["crystal", "env", "CRYSTAL_PATH"], text=True).strip()
    env["CRYSTAL_PATH"] = str(ROOT) + os.pathsep + paths
    env["SDKROOT"] = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    bridge = shlex.quote(str(ROOT / "build/bridge.o"))
    flags = f"-fuse-ld=/usr/bin/ld {bridge} -framework Metal -framework Foundation -lc++"
    subprocess.run(["crystal", "build", "--release", "--threads", "2", "probe.cr",
                    "-o", "probe", "--link-flags=" + flags], cwd=out, env=env, check=True)


def compare(pairs):
    control = fmean(a for a, b in pairs)
    other = fmean(b for a, b in pairs)
    return dict(stock_ms=control, candidate_ms=other, delta_pct=100 * (other / control - 1),
                wins=sum(b < a for a, b in pairs), groups=len(pairs))


def summarize(log):
    events = [json.loads(s) for s in log.read_text().splitlines() if s.startswith("{")]
    packed, inclusive, drift, packs, layers = [], [], [], [], {}
    for layer in LAYERS:
        rows = [e for e in events if e.get("layer") == layer]
        fresh, = [e for e in rows if e["event"] == "fresh_pack"]
        if fresh["verified_bytes"] != 384 * 2**20:
            raise ValueError("Incomplete fresh pack comparison")
        pack, = [e for e in rows if e["event"] == "pack"]
        times = pack["warm_ms"]
        if (pack["bytes"] != 66 * 2**20 or len(times) != 4
                or not all(math.isfinite(t) and t > 0 for t in times)):
            raise ValueError("Invalid weight pack")
        packs.append(median(times))
        projections = [r for r in rows if r["event"] == "projection"]
        if [r["cycle"] for r in projections] != list(range(9)):
            raise ValueError("Missing projection cycle")
        counts = Counter(r["order"] for r in projections[1:])
        if counts != Counter(ABBA=2, BAAB=2, ACCA=1, CAAC=1, APPA=1, PAAP=1):
            raise ValueError("Unbalanced replay")
        for r in projections:
            order, times = r["order"], r["gpu_ms"]
            if (len(times) != len(order) or r["verified_bytes_per_dispatch"] != 384 * 2**20
                    or not all(math.isfinite(t) and t > 0 for t in times)):
                raise ValueError("Invalid projection timing or output size")
            if r["cycle"] == 0:
                if order not in ("AB", "BA"):
                    raise ValueError("Incomplete warm-up")
                continue
            a = fmean(t for c, t in zip(order, times) if c == "A")
            b = fmean(t for c, t in zip(order, times) if c != "A")
            if "C" in order:
                drift.append(abs(b / a - 1))
            else:
                (inclusive if "P" in order else packed).append((a, b))
        layers[layer] = dict(prepacked=compare(packed[-4:]), with_pack=compare(inclusive[-2:]))
    completed = [e["compared"] for e in events if e["event"] == "completed"]
    controls = [e["cases"] for e in events if e["event"] == "rejected_corruption"]
    if completed != [105] or controls != [["d", "dmin", "scales", "qh", "qs", "last_output_bit"]]:
        raise ValueError("Incomplete Q5_K byte checks")
    return dict(prepacked=compare(packed), with_pack=compare(inclusive),
                aa_median_abs_pct=100 * median(drift), pack_ms=median(packs),
                compared=completed[0], layers=layers)


def safe_env():
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG", "HOME", "USER", "LOGNAME")
           if k in os.environ}
    options = json.loads((HERE.parent / "baseline-env.json").read_text())
    env.update({k: v for k, v in options.items() if k.startswith(("COGNI_RUN_SAFE_", "RUN_SAFE_"))
                or k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    env["COGNI_METAL_PIPELINE_PROFILE"] = "1"
    return env


def measure(out, weights, fixture, index):
    case = out / f"case-{index:02}"
    case.mkdir()
    env = safe_env()
    log = case / "measure.log"
    with log.open("x") as stream:
        subprocess.run([ROOT / "scripts/run_safe.sh", out / "probe", "240", "22000",
                        weights.resolve(), fixture.resolve(), case / "vec4"],
                       cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    for layer in LAYERS:
        name = layer + "-output.f32"
        subprocess.run(["/usr/bin/cmp", fixture / name, case / "vec4" / name], check=True)
    loaders = next(int(s.split()[-1]) for s in (out / "vec4.metal").read_text().splitlines()
                   if s.startswith("#define Q5_LOADERS "))
    result = dict(fixture=str(fixture.resolve()), loaders=loaders, **summarize(log))
    (case / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path, help="New directory for binaries, logs and outputs")
    parser.add_argument("fixtures", nargs="+", type=Path, help="Directories with manifest.json")
    parser.add_argument("--loaders", type=int, choices=(64, 128, 256), default=128,
                        help="Threads staging Q5_K weights per 256-thread group")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    build(out, args.loaders)
    for index, fixture in enumerate(args.fixtures):
        measure(out, args.weights, fixture, index)


if __name__ == "__main__":
    main()
