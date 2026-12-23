"""Collect native VAE and attention features on a paired factorial design."""

import argparse
import itertools
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from scene_dot_controls import render, silhouette
from scene_fabric_probe import choose_rows, field
from scene_pivot_trace import SIGMA, activations, digest, forward, job, read, save

BITS = tuple(itertools.product((0, 1), repeat=4))
FACTORS = ("fabric", "ink", "radius", "density")
SITES = {"qwen": (18,), "ideo": (0, 5)}
SOURCE = (0, 0, 0, 1)


def key(layout, bits):
    return "l%d-" % layout + "".join(map(str, bits))


def cells(array, rows):
    a = array.reshape(32, 16, 32, 16, -1).transpose(0, 2, 1, 3, 4)
    return a.reshape(1024, 256, -1)[rows]


def histogram(pixels):
    return np.sort(np.ascontiguousarray(pixels).reshape(-1, 3).view("V3").ravel())


def fixtures(root, prior):
    masks = root / "masks"
    frames = root / "frames"
    masks.mkdir()
    frames.mkdir()
    original = np.asarray(Image.open(prior / "regions/masks/004.png")) == 255
    info = {"rows": {}, "images": {}, "areas": {}, "masks": {}}
    for layout in range(4):
        mask = silhouette(original, layout)
        rows = choose_rows(mask)
        info["rows"][str(layout)] = rows
        path = masks / f"l{layout}.png"
        Image.fromarray(mask).save(path)
        info["masks"][str(layout)] = digest(path)
        for bits in BITS:
            name = key(layout, bits)
            rgb, dots = render(mask, layout, *bits)
            if bits == BITS[0]:
                bg = rgb[~mask]
            elif not np.array_equal(bg, rgb[~mask]):
                raise ValueError("Unexpected background change")
            if bits[2:] == (0, 1):
                equal_area = rgb
            elif bits[2:] == (1, 0):
                for extract in (lambda x: x[mask], lambda x: cells(x, rows)):
                    if not np.array_equal(histogram(extract(rgb)), histogram(extract(equal_area))):
                        raise ValueError("Histogram leakage in area-matched controls")
            path = frames / f"{name}.png"
            Image.fromarray(rgb).save(path)
            if bits[:2] == (0, 0):
                Image.fromarray(dots).save(masks / f"{name}.png")
            info["images"][name] = digest(path)
            info["areas"][name] = [int(dots.sum()), int(cells(dots, rows).sum())]
    source = frames / "original.png"
    Image.open(prior / "generation/image.png").convert("RGB").save(source)
    info["images"]["original"] = digest(source)
    save(root / "design.json", info)


def layout_of(name):
    return 0 if name == "original" else int(name[1])


def encode(root, kind):
    info = read(root / "design.json")
    folder = root / kind / "encode"
    folder.mkdir(parents=True)
    jobs = []
    for name, expected in info["images"].items():
        p = root / "frames" / (name + ".png")
        if digest(p) != expected:
            raise ValueError("Frame changed")
        jobs.append(dict(id=name, image=str(p), output=str(folder / (name + ".f32"))))
    manifest = folder / "jobs.json"
    save(manifest, jobs)
    runner = root / (kind + "-probe")
    args = (
        ["encode", manifest, folder]
        if kind == "qwen"
        else ["encode-batch", os.environ["IDEO"], manifest]
    )
    subprocess.run([runner, *args], check=True)
    hashes = {}
    for item in jobs:
        p = Path(item["output"])
        if field(p).shape != (1024, 64 if kind == "qwen" else 128):
            raise ValueError("Unexpected packed dimensions")
        hashes[item["id"]] = digest(p)
    save(folder / "hashes.json", hashes)


def noisy(z, name):
    seed = 73180 if name == "original" else 84200 + layout_of(name)
    noise = np.random.default_rng(seed).standard_normal(z.shape, dtype=np.float32)
    return (1 - SIGMA) * z + SIGMA * noise


def trace(root, kind, base):
    folder = root / kind
    enc, work = folder / "encode", folder / "trace"
    info = read(root / "design.json")
    stamps = read(enc / "hashes.json")
    work.mkdir()
    jobs = []
    for name in info["images"]:
        path = enc / (name + ".f32")
        if digest(path) != stamps[name]:
            raise ValueError("Changed encoding")
        x = noisy(field(path), name)
        if kind == "qwen" and not jobs:
            jobs.append(job(work, "warmup", x))
        rows = info["rows"][str(layout_of(name))]
        jobs.append(job(work, name, x, trace=str(work / (name + ".trace")), rows=rows))
    jobs.append(job(work, "replay", work / "original.sample"))
    forward(base, work, kind, root / (kind + "-probe"), jobs, ideogram_noise_fraction=True)
    if digest(work / "replay.clean") != digest(work / "original.clean"):
        raise ValueError("Traced and untraced outputs differ")
    errors = {}
    for name in info["images"]:
        z = field(enc / (name + ".f32")).astype(float)
        a, b = [
            float(np.sqrt(np.mean((field(work / (name + ext)) - z) ** 2)))
            for ext in (".sample", ".clean")
        ]
        errors[name] = [a, b]
    save(folder / "clock.json", errors)
    if any(b >= a for a, b in errors.values()):
        raise ValueError("Flow step increased reconstruction error")


def pooled(root, kind, name, rows, attention):
    f = root / kind
    if attention:
        h = activations(f / "trace" / (name + ".trace"), kind, rows)
        data = {f"attn{i}": h[4 * i + 1] for i in SITES[kind]}
    else:
        z = field(f / "encode" / (name + ".f32"))
        rgb = np.asarray(Image.open(root / "frames" / (name + ".png")))
        data = {
            "vae": z[rows],
            "input": noisy(z, name)[rows],
            "rgb": cells(rgb, rows).reshape(-1, 3),
        }
    return {tag: np.asarray(x, float) for tag, x in data.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fixtures", "encode", "trace"))
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "base",
        type=Path,
        help="Prior dress root for fixtures or neutral conditioning for inference",
    )
    cli.add_argument("kind", choices=("qwen", "ideo"), nargs="?")
    args = cli.parse_args()
    root = args.root.resolve()
    if args.stage == "fixtures":
        fixtures(root, args.base)
    elif not args.kind:
        cli.error("Model required for native inference")
    elif args.stage == "encode":
        encode(root, args.kind)
    else:
        trace(root, args.kind, args.base.resolve())
