"""Matched Q5_K MM128 GPU timings on saved Qwen Image gate/up projections."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from statistics import fmean, median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from q5k_mm128 import geometry
from q5k_vec4 import replay

DIAGNOSTICS = ("mma_half", "mma_extra", "raw_bytes", "reuse_two")
REMOVE = {"no_first": {0}, "no_middle": {1}, "no_last": {2}, "no_simd": {0, 1, 2}}
ARMS = ("control", *DIAGNOSTICS, *REMOVE, "extra_tg", "interleave", "bits")
FOLLOWUP = ("control", "early_x", "early_w", "early_both", "by_weight", "middle_only")
HANDOFF = ("control", "half_output")
PANELS = {"components": ARMS, "schedule": FOLLOWUP, "handoff": HANDOFF,
          "geometry": ("control", *geometry.LAYOUTS)}
SWIGLU_SHA = "3c4d0bfe41199ddec9a3c28306be507d1519fa2a5381ae1fb67c6cdecf73ae88"
SIMD = "            simdgroup_barrier(mem_flags::mem_none);\n"
GROUP = "threadgroup_barrier(mem_flags::mem_threadgroup);"
SIZE = 384 * 2**20


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected source around " + old[:60])
    return text.replace(old, new)


def variant(src, name):
    # The flags select only MM128 input-first. Never patch other kernel bodies.
    start = src.index("kernel void MM_F32OUT_Q5_KERNEL(")
    end = src.index("kernel void MM_F32OUT_Q6_KERNEL(", start)
    prefix, q5 = src[:start], src[start:end]
    if name in geometry.LAYOUTS:
        q5 = geometry.reshape(q5, name)
        if name == "c64_t16":
            prefix = "#define MM_Q5_MM128_C64T16 1\n" + prefix
    elif name == "half_output":
        q5 = once(q5, "device       float*   output", "device       half*    output")
        store = "float(half(temp[j * MM_NR0 + i]))"
        if q5.count(store) != 2:
            raise ValueError("Unexpected output rounding")
        q5 = q5.replace(store, "half(temp[j * MM_NR0 + i])")
    elif name in ("early_x", "early_w", "early_both"):
        # The previous publish barrier retires all reads from the other
        # buffer. Fill that buffer before the current MMAs and leave the
        # cursor advances and the next publish barrier in their stock slots.
        guard = "        if (iter + 1 < n_iter) {"
        loop = "        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {"
        start_next = q5.index(guard)
        end_next = q5.index("            il = (il + 2", start_next)
        weight = "            stage_f32out_q5_weights(sa_n, xw, il, il0, tiitg);\n"
        activation = q5[q5.index("            {\n", start_next):q5.index(
            "#if defined(MM_Q5_MM128_INPUT_FIRST)", start_next)]
        sa = "            threadgroup half * sa_n = sa_buf[nxt];\n" + weight
        sb = "            threadgroup half * sb_n = sb_buf[nxt];\n" + activation
        early = (sb if name != "early_w" else "") + (sa if name != "early_x" else "")
        late = {"early_x": sa, "early_w": sb, "early_both": ""}[name]
        q5 = q5[:start_next] + guard + "\n" + late + q5[end_next:]
        q5 = once(q5, loop, guard + "\n" + early + "        }\n" + loop)
    elif name == "by_weight":
        # Visit independent accumulators in column-major order. Keep
        # the K loop and each accumulator's update order unchanged.
        for bank in ("", "_upper"):
            op = f"simdgroup_multiply_accumulate(mc{bank}[i], mb{bank}[i/channel_frags], ma[i%channel_frags], mc{bank}[i]);"
            q5 = once(q5, op, "{ short j = 4*(i%2) + i/2; " + op.replace("[i", "[j") + " }")
    elif name in REMOVE or name == "middle_only":
        omit = {0, 2} if name == "middle_only" else REMOVE[name]
        parts = q5.split(SIMD)
        if len(parts) != 4:
            raise ValueError("Unexpected SIMD barrier count")
        q5 = parts[0] + "".join(("" if i in omit else SIMD) + s
                                for i, s in enumerate(parts[1:]))
    elif name == "extra_tg":
        head = "        if (iter + 1 < n_iter) {"
        q5 = once(q5, head, "        " + GROUP + "\n" + head)
    elif name == "reuse_two":
        # Keep the first two ping-pong panels, still alternate and publish on every K32.
        call = "stage_f32out_q5_weights(sa_n, xw, il, il0, tiitg);"
        if q5.count(call) != 2:
            raise ValueError("Unexpected panel calls")
        q5 = q5.replace(call, "if (iter == 0) " + call)
    elif name in ("mma_half", "mma_extra", "interleave"):
        lo = "simdgroup_multiply_accumulate(mc[i], mb[i/channel_frags], ma[i%channel_frags], mc[i]);"
        hi = lo.replace("mc[", "mc_upper[").replace("mb[", "mb_upper[")
        if name == "interleave":
            line = "            FOR_UNROLL for (short i = 0; i < 8; i++) " + lo + "\n"
            q5 = once(once(q5, line, ""), hi, lo + "\n                " + hi)
        else:
            for op in (lo, hi):
                # Checkerboard keeps all four ma and both pairs of mb fragments live.
                condition = "((i/4 + i%4) & 1)"
                block = ("if (!" + condition + ") " + op if name == "mma_half"
                         else "{ " + op + " if (" + condition + ") " + op + " }")
                q5 = once(q5, op, block)
    elif name in ("raw_bytes", "bits"):
        expr = "dl * ((q[i] & mask) + (qh[i] & ul ? qh_val : 0)) - ml"
        if name == "raw_bytes":
            # Same two byte streams and stores, no scales, masks or affine decode.
            prefix = once(prefix, expr, "(float(q[i]) - float(qh[i])) * (1.f / 256.f)")
        else:
            prefix = once(prefix, "uint8_t ul = 1 << (il/2);", "const uint bit = il/2;")
            prefix = once(prefix, "const float d = il < 2 ? xb->d : xb->d / 16.f;",
                          "const float d = xb->d;")
            a = prefix.index("    const ushort mask  = il<2")
            b = prefix.index("    for (int i = 0; i < 16;", a)
            prefix = prefix[:a] + "    const uint shift = (il & 2) * 2;\n" + prefix[b:]
            prefix = once(prefix, expr, "dl * float(((q[i] >> shift) & 15u) | "
                          "(((qh[i] >> bit) & 1u) << 4)) - ml")
    else:
        raise ValueError(name)
    if q5.count(GROUP) != 5 + int(name == "extra_tg"):
        raise ValueError("Unexpected cross-group synchronization")
    return prefix + q5 + src[end:]


def shaders(out, arms):
    raw = replay.SOURCE.read_bytes()
    if sha256(raw).hexdigest() != replay.SOURCE_SHA:
        raise ValueError("Review changed MM128 kernel before profiling")
    src = raw.decode()
    (out / "stock.metal").write_text(replay.FLAGS + src)
    for name in arms:
        if name != "control":
            (out / (name + ".metal")).write_text(replay.FLAGS + variant(src, name))
    if arms == HANDOFF:
        original = (replay.KERNELS / "qwen_image21/qwen_image21.metal").read_bytes()
        if sha256(original).hexdigest() != SWIGLU_SHA:
            raise ValueError("Recheck the SwiGLU consumer")
        text = original.decode()
        start = text.index("kernel void qi21_swiglu(")
        end = text.index("kernel void qi21_residual_gate_add(", start)
        body = once(text[start:end], "device const float* fused", "device const half* fused")
        (out / "swiglu.metal").write_text(text)
        (out / "swiglu_half.metal").write_text(text[:start] + body + text[end:])
    shutil.copyfile(replay.KERNELS / "qwen35/ffn_qwen35.metal", out / "convert.metal")


def measure(out, weights, fixture, arms, rounds, index):
    case = out / f"case-{index:02}"
    case.mkdir()
    log = case / "measure.log"
    with log.open("x") as stream:
        subprocess.run([replay.ROOT / "scripts/run_safe.sh", out / "probe", "300", "22000",
                        weights.resolve(), fixture.resolve(), str(rounds), ",".join(arms)],
                       cwd=out, env=replay.safe_env(), stdout=stream, stderr=subprocess.STDOUT,
                       check=True)
    return log


def read_groups(log, arms, rounds, step):
    events = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    layers = list(replay.LAYERS)
    if step != 7:
        layers.reverse()
    finished = [e for e in events if e["event"] == "completed"]
    expected = dict(event="completed", step=step, layers=[int(x[-2:]) for x in layers],
                    rounds=rounds, names=list(arms))
    if finished != [expected]:
        raise ValueError("Incomplete replay")
    builds = Counter(e["function"] for e in events if e["event"] == "metal_pipeline_profile"
                     and e["stage"] == "pipeline" and e["success"])
    kernel = "simd_mm_q5k_f32out_wide128_input_first"
    c64 = int("c64_t16" in arms)
    if builds[kernel] != len(arms) - c64 or builds[kernel + "_c64t16"] != c64:
        raise ValueError("Unexpected stock/variant pipeline count")
    if arms == HANDOFF and builds["qi21_swiglu"] != 2:
        raise ValueError("Missing SwiGLU pipelines")
    records = [e for e in events if e["event"] in ("stock", "warm", "group")]
    if arms == HANDOFF and any(e["swiglu_bytes"] != SIZE // 2 for e in records):
        raise ValueError("Partial activation")
    if any(e["bytes"] != SIZE for e in records):
        raise ValueError("Partial tensor")
    if [e["layer"] for e in records if e["event"] == "stock"] != layers:
        raise ValueError("Missing stock validation")
    if len(records) != len(layers) * (1 + len(arms) * (1 + rounds)):
        raise ValueError("Unexpected number of records")
    groups = []
    for index, layer in enumerate(layers):
        offset = (index * 3) % len(arms)
        sequence = list(arms[offset:] + arms[:offset])
        if step != 7:
            sequence.reverse()
        actual = [e["name"] for e in records if e["layer"] == layer and e["event"] == "warm"]
        if actual != sequence:
            raise ValueError("Unexpected variant order")
        for position, arm in enumerate(sequence):
            rows = [e for e in records if e["layer"] == layer and e.get("name") == arm]
            if (not rows or rows[0]["event"] != "warm"
                    or rows[0]["exact"] is not (arm not in DIAGNOSTICS)):
                raise ValueError("Missing or misclassified warm-up")
            paired = rows[1:]
            first_b = bool((position + index) % 2) != (step != 7)
            orders = ["BAAB" if first_b != bool(r % 2) else "ABBA" for r in range(rounds)]
            if ([e["round"] for e in paired] != list(range(rounds))
                    or [e["order"] for e in paired] != orders):
                raise ValueError("Unbalanced A/B groups")
            for e in paired:
                times = e["gpu_ms"]
                if len(times) != 4 or not all(math.isfinite(t) and t > 0 for t in times):
                    raise ValueError("Invalid GPU time")
                a, b = (fmean(t for c, t in zip(e["order"], times) if c == k) for k in "AB")
                groups.append(dict(step=step, layer=layer, arm=arm, order=e["order"],
                                   stock_ms=a, variant_ms=b, delta_pct=100 * (b / a - 1)))
    return groups


def summarize(groups, arms):
    summary = {}
    for arm in arms:
        paired = [g for g in groups if g["arm"] == arm]
        deltas = [g["delta_pct"] for g in paired]
        a = fmean(g["stock_ms"] for g in paired)
        b = fmean(g["variant_ms"] for g in paired)
        summary[arm] = dict(exact=arm not in DIAGNOSTICS, groups=len(paired),
                            faster=sum(d < 0 for d in deltas), stock_ms=a, variant_ms=b,
                            delta_pct=100 * (b / a - 1), median_pct=median(deltas),
                            median_abs_pct=median(abs(d) for d in deltas))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the release binary and results")
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--panel", choices=PANELS, default="components")
    parser.add_argument("--rounds", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    arms = PANELS[args.panel]
    shaders(out, arms)
    replay.compile_probe(out, HERE / ("handoff.cr" if arms == HANDOFF else "probe.cr"))
    groups = []
    for i, fixture in enumerate(args.fixtures):
        step = json.loads((fixture / "manifest.json").read_text())["step_1_based"]
        log = measure(out, args.weights, fixture, arms, args.rounds, i)
        rows = read_groups(log, arms, args.rounds, step)
        groups.extend(rows)
        case = dict(fixture=str(fixture.resolve()), summary=summarize(rows, arms), groups=rows)
        (log.parent / "summary.json").write_text(json.dumps(case, indent=2) + "\n")
    result = json.dumps(summarize(groups, arms), indent=2)
    (out / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
