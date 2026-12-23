"""Opaque panel intervention on matched three-bodice scenes."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_dot_probe import encode
from scene_fabric_probe import field
from scene_pivot_trace import SIGMA, digest, forward, job, read, save
from scene_print_trio import HEADS, SEEDS, tile

PANEL = (192, 320)
FULL = (176, 336)
HIDDEN = np.isin(np.arange(1024) // 32, np.arange(12, 20))
PROTOCOL = dict(
    panel=list(PANEL),
    opaque=list(FULL),
    seeds=list(SEEDS),
    sigma=float(SIGMA),
    readout="other layout, other noise seeds, all blocks, free partial matching",
    branches=["attn", "ffn", "joint", "residual", "input", "wall", "edge", "visible"],
)


def cover(rgb, bounds):
    a, b = bounds
    out = rgb.copy()
    out[a:b] = [63, 89, 112]
    out[a : a + 3] = [118, 145, 163]
    out[b - 3 : b] = [29, 54, 71]
    return out


def fixtures(root, prior):
    source = read(prior / "design.json")
    for dest in ("frames", "clear", "opaque"):
        (root / dest).mkdir(parents=True)
    info = dict(protocol=PROTOCOL, cases={}, images={}, groups={}, clear={})

    def store(key, rgb):
        dest = root / "frames" / (key + ".png")
        Image.fromarray(rgb).save(dest)
        info["images"][key] = digest(dest)

    store("blank", cover(np.full((512, 512, 3), [214, 209, 205], dtype=np.uint8), PANEL))
    for key, c in source["cases"].items():
        path = prior / c["frame"]
        if digest(path) != source["images"][key]:
            raise ValueError("Changed source")
        clear = root / "clear" / path.name
        clear.write_bytes(path.read_bytes())
        info["clear"][key] = digest(clear)
        rgb = np.asarray(Image.open(clear).convert("RGB"))
        store(key, cover(rgb, PANEL))
        full = cover(rgb, FULL)
        opaque = root / "opaque" / path.name
        Image.fromarray(full).save(opaque)
        group = next(
            (old for old in info["groups"] if digest(opaque) == info["images"][old]),
            "blind" + str(len(info["groups"])),
        )
        if group not in info["groups"]:
            store(group, full)
            info["groups"][group] = []
        info["groups"][group].append(key)
        info["cases"][key] = dict(
            c, clear="clear/" + path.name, opaque="opaque/" + path.name, group=group
        )
    if (
        len(info["cases"]) != 18
        or sorted(map(len, info["groups"].values())) != [3, 3, 6, 6]
        or len(set(info["images"].values())) != 23
        or any(
            len({tuple(info["cases"][k]["truth"]) for k in keys}) != len(keys)
            for keys in info["groups"].values()
        )
    ):
        raise ValueError("Unmatched occlusions")
    save(root / "design.json", info)


def windows(case):
    patches = {}
    for end, coords, levels in (
        ("top", case["tops"], (208, 176, 16)),
        ("hem", case["skirts"], (304, 336, 496)),
    ):
        for i, (x, _) in enumerate(coords):
            for prefix, y in zip(("", "outside_", "wall_"), levels):
                patches[f"{prefix}{end}{i}"] = tile(x, y)
    return patches


def sites(info, key):
    if key == "blank":
        cases = info["cases"].values()
    else:
        cases = [info["cases"][info["groups"].get(key, [key])[0]]]
    return sorted({r for c in cases for patch in windows(c).values() for r in patch})


def source_fields(root, kind, info):
    folder = root / kind / "encode"
    hashes = read(folder / "hashes.json")
    out = {}
    for key, expected in info["images"].items():
        p = folder / (key + ".f32")
        if digest(root / "frames" / (key + ".png")) != expected or digest(p) != hashes[key]:
            raise ValueError("Unverified encoding")
        out[key] = field(p)
    for key, c in info["cases"].items():
        if (
            digest(root / c["opaque"]) != info["images"][c["group"]]
            or digest(root / c["clear"]) != info["clear"][key]
        ):
            raise ValueError("Unverified control")
    return out


def samples(fields, seed):
    noise = np.random.default_rng(seed).standard_normal(fields["blank"].shape, dtype=np.float32)
    out = {}
    for key, z in fields.items():
        x = z.copy()
        x[HIDDEN] = fields["blank"][HIDDEN]
        out[key] = (1 - SIGMA) * x + SIGMA * noise
    if len({x[HIDDEN].tobytes() for x in out.values()}) != 1:
        raise ValueError("Panel leakage")
    return out


def trace(root, kind, base, seed):
    info = read(root / "design.json")
    if info["protocol"] != PROTOCOL or seed not in SEEDS:
        raise ValueError("Unexpected protocol")
    data = samples(source_fields(root, kind, info), seed)
    work = root / kind / str(seed)
    work.mkdir()
    jobs = []
    if kind == "qwen":
        jobs.append(job(work, "warmup", data["blank"]))
    for key, x in data.items():
        jobs.append(job(work, key, x, trace=str(work / (key + ".trace")), rows=sites(info, key)))
    first = next(iter(info["cases"]))
    jobs.append(job(work, "replay", data[first]))
    forward(base, work, kind, root / (kind + "-probe"), jobs, ideogram_noise_fraction=True)
    if (work / "replay.clean").read_bytes() != (work / (first + ".clean")).read_bytes():
        raise ValueError("Tracing changed native output")
    print(kind, seed, len(data), "frames, exact first replay", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fixtures", "encode", "trace"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--kind", choices=tuple(HEADS))
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    root = args.root.resolve()
    if args.stage == "fixtures" and args.prior:
        fixtures(root, args.prior.resolve())
    elif args.stage == "encode" and args.kind:
        encode(root, args.kind)
    elif args.stage == "trace" and args.kind and args.base and args.seed:
        trace(root, args.kind, args.base.resolve(), args.seed)
    else:
        cli.error("Missing stage parameters")
