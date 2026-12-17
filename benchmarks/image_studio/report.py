#!/usr/bin/env python3
"""Verify a complete warmed Studio panel and report device-wide GPU energy."""
import argparse
from collections import Counter
import csv
import json
import math
import statistics
from pathlib import Path

from capture import png_size
from energy import integrate_gpu

HERE = Path(__file__).resolve().parent
CASES = {x["id"]: x for x in json.loads((HERE / "cases.json").read_text())["cases"]}
MODELS = {"q": "qwen-image21", "i": "ideogram46"}
ORDER = ("q-A01", "q-B01", "q-B23", "q-A23", "i-B01", "i-A01", "i-A23", "i-B23")
PROMPTS = {"01": ("scene", "type", "layout"), "23": ("type", "materials", "scene")}
STEPS = [f"steps/step-{i:03d}.bin" for i in range(12)]
METRICS = ("seconds_per_frame", "gpu_joules_per_frame", "sustained_frames_per_hour")


def check(value, reason):
    if not value:
        raise ValueError(reason)


def equal(a, b):
    data = a.read_bytes()
    check(data and data == b.read_bytes(), f"Empty or different files: {a}, {b}")


def validate_block(group, summary):
    model, arm = MODELS[group[0]], group[2]
    warm = summary["warmup"]
    check(warm and summary["model"] == model and summary["arm"] == arm and
          len(summary["results"]) == 2, f"Incomplete or mislabeled block: {group}")
    rows = [warm, *summary["results"]]
    check(len({r["job_id"] for r in rows}) == 3, f"Repeated job: {group}")
    previous = 0
    for index, (row, case) in enumerate(zip(rows, PROMPTS[group[-2:]])):
        label = f"{group} {case}"
        check(row["model"] == model and row["arm"] == arm and row["prompt_id"] == case
              and row["case"] == (case if index else "warmup")
              and row["warmup"] is (index == 0), f"Slot mismatch: {label}")
        start, end = row["start_monotonic_s"], row["end_monotonic_s"]
        check(previous <= start < end and math.isfinite(end)
              and math.isclose(end-start, row["wall_s"], abs_tol=1e-5),
              f"Overlapping or invalid job clock: {label}")
        previous = end
        for key in ("studio_pid", "conditioning_pid"):
            check(row[key] and row[key] == warm[key], f"Worker restart: {label} {key}")
        if model == "qwen-image21":
            check(row["generation_pid"] and row["generation_pid"] == warm["generation_pid"]
                  and row["vae_cache_hit"] is (index != 0), f"Invalid VAE reuse: {label}")
    return rows


def validate_request(directory, model, prompt_id):
    case = CASES[prompt_id]
    expected = dict(model=model, prompt=case["prompt"], seed=case["seed"],
                    width=1024, height=1024, steps=12)
    check(json.loads((directory/"request.json").read_text()) == expected,
          f"Wrong request: {directory}")


def validate_route(directory, rows, direct):
    if rows[0]["model"] == "qwen-image21":
        # The resident worker accumulates counts across all three requests.
        dispatches = Counter()
        for line in (directory/"qwen-worker-metal.log").read_text().splitlines():
            if line.startswith("qwen_image21_attention_dispatch "):
                fields = dict(pair.split("=", 1) for pair in line.split()[1:])
                if fields["query_tokens"] == "4096":
                    dispatches[fields["kernel"]] += int(fields["dispatches"])
        expected = ({"qi21_block_causal_attention_direct": 384} if direct else
                    {"qi21_block_causal_attention_cached_uniform": 352,
                     "qi21_block_causal_attention_tiled_vector_query16_k16_dense_suffix": 32})
        check(dispatches == {k: v*len(rows) for k, v in expected.items()},
              f"Unexpected Qwen attention dispatches: {directory}")
    else:
        target = "ideogram46_attention_querypair16" + ("_direct" if direct else "") + "_f32"
        for row in rows:
            pipelines = set()
            for line in (directory/row["job_id"]/"native.log").read_text().splitlines():
                if line.startswith("{") and "ideogram46_attention_querypair16" in line:
                    item = json.loads(line)
                    if item["stage"] == "pipeline" and item["success"]:
                        pipelines.add(item["function"])
            check(pipelines == {target}, f"Unexpected Ideogram attention pipeline: {directory}")


def artifacts(directory, model):
    qwen = model == "qwen-image21"
    conditioning = "conditioning.bin" if qwen else "conditioning.safetensors"
    size = 1024**2 * (1 if qwen else 2)
    check(sorted((directory/"steps").glob("*.bin")) == [directory/x for x in STEPS]
          and all((directory/x).stat().st_size == size for x in STEPS),
          f"Missing, extra or truncated latent: {directory}")
    equal(directory/STEPS[-1], directory/"latents.bin")
    equal(directory/"native.png", directory/"studio.png")
    check(png_size((directory/"studio.png").read_bytes()) == (1024, 1024),
          f"Wrong PNG: {directory}")
    log = (directory/"native.log").read_text()
    check(log and "fallback=true" not in log and "worker_failure=" not in log,
          f"Missing log or worker fallback: {directory}")
    return [directory/name for name in (conditioning, *STEPS, "latents.bin", "studio.png")]


def frame(group, row, samples):
    start, end = row["start_monotonic_s"], row["end_monotonic_s"]
    gpu = integrate_gpu(samples, start, end)
    timing = {k: row["timing"][k] for k in ("conditioning_s", "denoise_s", "vae_decode_s")}
    check(all(math.isfinite(v) and v > 0 for v in timing.values()), "Invalid stage timing")
    return dict(block=group, model=row["model"], arm=row["arm"], case=row["prompt_id"],
                warmup=row["warmup"], job_id=row["job_id"], start_monotonic_s=start,
                end_monotonic_s=end, seconds_per_frame=end-start,
                gpu_joules_per_frame=gpu.pop("gpu_joules"), **gpu, **timing,
                peak_gib=row["peak_physical_bytes"]/1024**3 if "peak_physical_bytes" in row else None)


def aggregate(rows):
    # Elapsed block time includes the small verification gap between jobs.
    # Sum spans to exclude server restarts and each separate warm-up.
    spans = []
    for block in sorted({x["block"] for x in rows}):
        pair = [x for x in rows if x["block"] == block]
        check(len(pair) == 2, f"Unpaired measurements: {block}")
        spans.append(pair[-1]["end_monotonic_s"] - pair[0]["start_monotonic_s"])
    means = {k: statistics.fmean(r[k] for r in rows)
             for k in ("seconds_per_frame", "gpu_joules_per_frame",
                       "conditioning_s", "denoise_s", "vae_decode_s")}
    covered = sum(r["coverage"]*r["seconds_per_frame"] for r in rows)
    return dict(frames=len(rows), **means, sustained_frames_per_hour=len(rows)*3600/sum(spans),
                sustained_frames_per_second=len(rows)/sum(spans),
                measured_span_s=sum(spans), min_coverage=min(r["coverage"] for r in rows),
                gpu_mean_w=sum(r["gpu_joules_per_frame"] for r in rows)/covered,
                peak_gib=max((r["peak_gib"] for r in rows if r["peak_gib"] is not None), default=None))


def analyze(root):
    runs = root/"runs"
    check({d.name for d in runs.iterdir() if d.is_dir()} == set(ORDER),
          "Expected exactly eight complete blocks")
    with (root/"thermal/power.jsonl").open() as f:
        power = [json.loads(line) for line in f]
    frames, paths, settings, last_end = [], {}, {}, 0
    for group in ORDER:
        d = runs/group
        flags = json.loads((d/"launch.json").read_text())["flags"]
        prefix = "QWEN_IMAGE21" if group[0] == "q" else "IDEOGRAM46"
        switch = "DIRECT" if group[0] == "q" else "LONG_DIRECT"
        check(flags[f"{prefix}_ATTENTION_{switch}"] == str(int(group[2] == "B"))
              and flags[f"{prefix}_ATTENTION_LONG_ORDERED"] == "1", f"Wrong arm: {group}")
        # Compare the actual settings independently of the acquisition defaults.
        ignored = {f"{prefix}_ATTENTION_{switch}", "COGNI_STUDIO_BENCH_EVIDENCE",
                   "QWEN_IMAGE21_STEP_LATENT_DIR", "IDEOGRAM46_STEP_LATENT_DIR"}
        fixed = {k: v for k, v in flags.items() if k not in ignored}
        check(fixed == settings.setdefault(prefix, fixed), f"Changed configuration: {group}")
        rows = validate_block(group, json.loads((d/"summary.json").read_text()))
        check(rows[0]["start_monotonic_s"] >= last_end, f"Wrong block order: {group}")
        last_end = rows[-1]["end_monotonic_s"]
        for row in rows:
            job = row["job_id"]
            check(job and job != ".." and Path(job).name == job and job not in paths,
                  f"Invalid job id: {job}")
            validate_request(d/job, row["model"], row["prompt_id"])
            paths[job] = artifacts(d/job, row["model"])
            frames.append(frame(group, row, power))
        validate_route(d, rows, group[2] == "B")
    measured = [r for r in frames if not r["warmup"]]
    # Each (model, case) has one A and one B. Also compare every warm-up
    # against its measured copy on the same arm.
    index = {(r["model"], r["case"], r["arm"]): r for r in measured}
    pairs = []
    for r in frames:
        if not r["warmup"] and r["arm"] == "A":
            continue
        other = index[r["model"], r["case"], r["arm"] if r["warmup"] else "A"]
        for a, b in zip(paths[other["job_id"]], paths[r["job_id"]]):
            equal(a, b)
        if not r["warmup"]:
            pairs.append(dict(model=r["model"], case=r["case"], a=other["job_id"], b=r["job_id"],
                              seconds_delta=r["seconds_per_frame"]-other["seconds_per_frame"],
                              gpu_joules_delta=r["gpu_joules_per_frame"]-other["gpu_joules_per_frame"]))
    result = {}
    for model in MODELS.values():
        data = {arm: aggregate([r for r in measured if r["model"] == model and r["arm"] == arm])
                for arm in "AB"}
        data["delta_pct"] = {key: (data["B"][key]/data["A"][key]-1)*100 for key in METRICS}
        result[model] = data
    return dict(models=result, pairs=pairs, frames=frames,
                blocks={g: aggregate([r for r in measured if r["block"] == g]) for g in ORDER})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    result = analyze(args.root)
    dest = args.root/"report"
    dest.mkdir(exist_ok=True)
    (dest/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for key in ("frames", "pairs"):
        with (dest/f"{key}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[key][0]))
            writer.writeheader()
            writer.writerows(result[key])
    print(json.dumps(result["models"], indent=2))


if __name__ == "__main__":
    main()
