"""Native edge-only transfer traces against a byte-matched v65 calibration."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_dot_probe import encode
from scene_pivot_trace import LAYERS, WIDTH, activations, digest, forward, job, read, save
from scene_print_occluded import FULL, HEADS, HIDDEN, SEEDS, cover, samples, source_fields
from scene_print_occluded_score import patches, pooled, records
from scene_print_transfer_fixtures import FAMILIES, PROTOCOL


def check_design(root, info, base):
    if info["protocol"] != PROTOCOL:
        raise ValueError("Changed protocol")
    cases = info["cases"]
    expected = {f"{f}_{k}" for f in FAMILIES for k in base["cases"]}
    if set(cases) != expected or set(info["groups"]) != set(base["groups"]):
        raise ValueError("Unpaired transfer design")
    records(info)
    for key, case in cases.items():
        old = base["cases"][case["origin"]]
        if key != f"{case['family']}_{case['origin']}" or any(
            old[k] != case[k] for k in ("layout", "tops", "skirts", "group", "truth")
        ):
            raise ValueError("Different task or target")
        # The choice of the second image must be computable from the first.
        with Image.open(root / case["frame"]) as observed, Image.open(
            root / "frames" / (case["group"] + ".png")
        ) as wide:
            if not np.array_equal(cover(np.asarray(observed), FULL), np.asarray(wide)):
                raise ValueError("Wide view is not an intervention on the observed image")


def novel(info):
    return [k for k, c in info["cases"].items() if c["family"] != "base"]


def rows_for(case):
    ids = patches(case)[1]
    if HIDDEN[ids].any() or len(np.unique(ids)) != 24:
        raise ValueError("Overlapping or hidden edge sites")
    return np.unique(ids).tolist()


def edge_pool(trace, rows, case):
    # Same mean and same pre-residual projection as the original v65 readout.
    return pooled(trace[1::4], rows, patches(case)[1:2])[:, 0]


def trace(root, kind, seed, base):
    info = read(root / "design.json")
    old = root / "calibration"
    ref = read(old / "design.json")
    check_design(root, info, ref)
    keys = novel(info)
    data = samples(source_fields(root, kind, info), seed)
    archive = old / kind / str(seed)
    prior = read(archive / "hashes.json")
    for key in ref["images"]:
        target = "base_" + key if key in ref["cases"] else key
        if data[target].tobytes() != (archive / (key + ".sample")).read_bytes():
            raise ValueError("New encoding failed to replay calibration input " + key)
    work = root / kind / str(seed)
    work.mkdir()
    jobs = []
    if kind == "qwen":
        jobs.append(job(work, "warmup", data["blank"]))
    control = "base_" + next(iter(ref["cases"]))
    for key in [control, *keys]:
        rows = rows_for(info["cases"][key])
        jobs.append(job(work, key, data[key], rows=rows, trace=str(work / (key + ".trace"))))
    jobs.append(job(work, "replay", data[keys[0]]))
    forward(base, work, kind, root / (kind + "-probe"), jobs, ideogram_noise_fraction=True)
    hashes = read(work / "hashes.json")
    if (
        hashes["replay"]["output"] != hashes[keys[0]]["output"]
        or hashes[control]["output"] != prior[info["cases"][control]["origin"]]["output"]
    ):
        raise ValueError("Replay or calibration mismatch")
    extract(root, kind, seed, data, info, control)


def extract(root, kind, seed, data, info, control):
    archive = root / "calibration" / kind / str(seed)
    work = root / kind / str(seed)
    keys = novel(info)
    hashes = read(work / "hashes.json")
    saved = read(archive / "extraction.json")
    blank = archive / "blank.trace"
    if (
        digest(blank) != read(archive / "hashes.json")["blank"]["trace"]
        or digest(archive / "edge.npy") != saved["files"]["edge"]
        or digest(archive / "hashes.json") != saved["native"]
    ):
        raise ValueError("Unverified calibration")
    blank_rows = next(j["rows"] for j in read(archive / "jobs.json") if j["id"] == "blank")
    ref_trace = activations(blank, kind, blank_rows)
    ref_edges = np.load(archive / "edge.npy", mmap_mode="r")
    features = np.lib.format.open_memmap(
        work / "edge.npy", mode="w+", dtype="<f4", shape=(LAYERS[kind], len(keys), 6, WIDTH[kind])
    )
    inputs = []
    for key in [control, *keys]:
        case = info["cases"][key]
        rows = rows_for(case)
        path = work / (key + ".trace")
        if (
            digest(path) != hashes[key]["trace"]
            or (work / (key + ".sample")).read_bytes() != data[key].tobytes()
        ):
            raise ValueError("Changed native trace")
        delta = edge_pool(activations(path, kind, rows), rows, case) - edge_pool(
            ref_trace, blank_rows, case
        )
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite attention")
        if key == control:
            if not np.array_equal(delta, ref_edges[:, saved["keys"].index(case["origin"])]):
                raise ValueError("Reduced tap set changed edge features")
        else:
            features[:, len(inputs)] = delta
            inputs.append(data[key][patches(case)[1]].mean(1))
    features.flush()
    np.save(work / "input.npy", np.asarray(inputs)[None])
    save(
        work / "extraction.json",
        dict(
            keys=keys,
            design=digest(root / "design.json"),
            calibration=digest(archive / "extraction.json"),
            native=digest(work / "hashes.json"),
            files={name: digest(work / (name + ".npy")) for name in ("edge", "input")},
        ),
    )
    print(kind, seed, "native and edge replays exact,", len(keys), "new scenes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("encode", "trace"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--kind", choices=tuple(HEADS), required=True)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    if args.stage == "encode":
        encode(args.root.resolve(), args.kind)
    elif args.seed and args.base:
        trace(args.root.resolve(), args.kind, args.seed, args.base.resolve())
    else:
        cli.error("Supply --seed and --base for trace")
