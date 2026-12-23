"""Matched three-top ownership fixtures and selected-row native Q/K traces."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from PIL import Image

from scene_dot_probe import encode
from scene_fabric_probe import field
from scene_pivot_trace import SIGMA, digest, forward, job, read, save
from scene_print_links import HEADS, tile
from scene_print_probe import mask

SEEDS = (9017, 35161, 52489)
LAYOUTS = {
    "A": dict(
        source="l2",
        top=[96, 240, 400],
        hem=[112, 272, 416],
        y=144,
        bottom=352,
        absent=1,
        scale=0.39,
    ),
    "B": dict(
        source="l3",
        top=[112, 272, 416],
        hem=[80, 224, 400],
        y=160,
        bottom=384,
        absent=2,
        scale=0.42,
    ),
}
OUTER = (np.arange(1024) // 32 < 11) | (np.arange(1024) // 32 >= 21)
PROTOCOL = {
    "primary": {"qwen": "first_top8", "ideo": "minus_wall"},
    "assignment": "row-centered over supplied candidates, one distinct top per hem, zero for null",
    "negative_controls": ["distance", "wall", "all_heads"],
    "noise_fraction": float(SIGMA),
    "seeds": list(SEEDS),
}


def sites(case):
    coords = {"bar": tile(256, 256)}
    for i, (x, y) in enumerate(case["tops"]):
        coords[f"top{i}"] = tile(x, y)
        coords[f"upper{i}"] = tile(x, y - 48)
        coords[f"wall{i}"] = tile(x, 16)
    for i, (x, y) in enumerate(case["skirts"]):
        coords[f"hem{i}"] = tile(x, y)
    return coords


def routes(desc):
    slots = [-1 if i == desc["absent"] else i for i in range(3)]
    # Every top takes every role twice. Controls balance the three columns per row.
    controls = (
        [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        if desc["source"] == "l2"
        else [(2, 1, 0), (0, 2, 1), (1, 0, 2)]
    )
    return list(permutations(slots)) + controls


def frame(rgb, dress, desc, truth):
    """Keep all endpoints fixed. The unattached top ends before routes can cross."""
    y, x = np.indices(dress.shape)
    t = np.clip((y - 176) / 160, 0, 1)
    t = t * t * (3 - 2 * t)
    out = np.full_like(rgb, [214, 209, 205])
    for i in ((2, 1, 0) if desc["source"] == "l2" else (0, 1, 2)):
        col = truth[i]
        origin = desc["top"][i]
        end = desc["hem"][col] if col >= 0 else origin
        center = origin + (end - origin) * t
        u = np.clip(np.rint(256 + (x - center) / desc["scale"]).astype(int), 0, 511)
        active = dress[y, u]
        if desc["source"] == "l3":
            # Below the armpit only the bodice follows the routed strip.
            # Long sleeves remain at their original anchors even on a loose top.
            active &= ~((y >= 176) & (y < 245) & (np.abs(u - 256) > 72))
        if col == -1:
            active &= y < 205
        out[active] = rgb[y[active], u[active]]
    if desc["source"] == "l3":
        for origin in desc["top"]:
            u = np.clip(np.rint(256 + (x - origin) / desc["scale"]).astype(int), 0, 511)
            sleeve = (y >= 176) & (y < 245) & (np.abs(u - 256) > 72) & dress[y, u]
            out[sleeve] = rgb[y[sleeve], u[sleeve]]
    return out


def fixtures(root, prior):
    folder = root / "frames"
    folder.mkdir()
    design = read(prior / "design.json")
    info = dict(protocol=PROTOCOL, cases={}, images={}, sites={}, inputs={})
    for kind in HEADS:
        path = prior / "links" / kind / "selection.json"
        info["sites"][kind] = read(path)["sites"]
        info["inputs"][kind] = digest(path)
    for layout, desc in LAYOUTS.items():
        src = desc["source"]
        p = prior / "frames" / (src + "-source.png")
        m = prior / "masks" / (src + ".png")
        if digest(p) != design["images"][p.stem] or digest(m) != design["masks"][src]:
            raise ValueError("Changed prior dress")
        rgb = np.asarray(Image.open(p).convert("RGB"))
        dress = mask(m)
        refs = {}
        for j, truth in enumerate(routes(desc)):
            key = f"{layout.lower()}{j:02d}"
            case = dict(
                frame=f"frames/{key}.png",
                layout=layout,
                truth=list(truth),
                tops=[[x, desc["y"]] for x in desc["top"]],
                skirts=[[x, desc["bottom"]] for x in desc["hem"]],
            )
            out = frame(rgb, dress, desc, truth)
            outer = np.concatenate([out[:176], out[336:]]).tobytes()
            if refs.setdefault(-1 in truth, outer) != outer:
                raise ValueError("Unmatched endpoint regions")
            patches = [
                out[y - 16 : y + 16, x - 16 : x + 16]
                for i, (x, y) in enumerate(case["skirts"])
                if i in truth
            ]
            if len({a.tobytes() for a in patches}) != 1 or (patches[0][..., 0] < 215).all():
                raise ValueError("Different or empty candidate windows")
            path = root / case["frame"]
            Image.fromarray(out).save(path)
            info["cases"][key] = case
            info["images"][key] = digest(path)
    if len(set(info["images"].values())) != len(info["images"]):
        raise ValueError("Duplicate frame")
    save(root / "design.json", info)


def inputs(root, kind, info):
    folder = root / kind / "encode"
    hashes = read(folder / "hashes.json")
    groups = {}
    source = {}
    for key, c in info["cases"].items():
        path = folder / (key + ".f32")
        if digest(path) != hashes[key] or digest(root / c["frame"]) != info["images"][key]:
            raise ValueError("Unverified input")
        source[key] = field(path)
        groups.setdefault((c["layout"], -1 in c["truth"]), []).append(key)
    for keys in groups.values():
        common = np.mean([source[k][OUTER] for k in keys], axis=0, dtype=np.float64)
        for key in keys:
            source[key][OUTER] = common
    return source


def sample(z, case, seed):
    noise = np.random.default_rng(seed).standard_normal(z.shape, dtype=np.float32)
    x = (1 - SIGMA) * z + SIGMA * noise
    ids = sites(case)
    hem = [ids[f"hem{i}"] for i in range(3) if i in case["truth"]]
    x[hem] = x[hem].mean(axis=0)
    if len({x[r].tobytes() for r in hem}) != 1:
        raise ValueError("Unequal hem patches")
    return x


def trace(root, kind, base, seed):
    info = read(root / "design.json")
    if info["protocol"] != PROTOCOL or seed not in SEEDS:
        raise ValueError("Unexpected protocol")
    source = inputs(root, kind, info)
    work = root / kind / str(seed)
    work.mkdir()
    jobs = []
    refs = {}
    for key, case in info["cases"].items():
        x = sample(source[key], case, seed)
        group = (case["layout"], -1 in case["truth"])
        if refs.setdefault(group, x[OUTER].tobytes()) != x[OUTER].tobytes():
            raise ValueError("Exterior token mismatch")
        rows = sorted(sum(sites(case).values(), []))
        if len(set(rows)) != len(rows):
            raise ValueError("Overlapping taps")
        if not jobs and kind == "qwen":
            jobs.append(job(work, "warmup", x))
        jobs.append(job(work, key, x, trace=str(work / (key + ".trace")), rows=rows, qk_only=True))
    first = next(j for j in jobs if "trace" in j)
    jobs.append(job(work, "replay", Path(first["input"])))
    forward(base, work, kind, root / (kind + "-probe"), jobs, ideogram_noise_fraction=True)
    if (work / "replay.clean").read_bytes() != Path(first["output"]).read_bytes():
        raise ValueError("Tracing changed native output")
    print(kind, seed, len(source), "frames, exact first replay", flush=True)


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
        cli.error(
            "Supply --prior for fixtures, --kind for encoding, --kind --seed --base for trace"
        )
