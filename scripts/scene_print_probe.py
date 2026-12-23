"""Reproduce the clipped-bag scene and obtain native spatial print controls."""

import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from scene_dot_probe import encode
from scene_pivot_trace import digest, read, save
from scene_print_controls import render

TRAIN = [f"l{i}-{mode}" for i in (0, 1) for mode in ("source", "larger", "denser")]
TEST = ["l2-source", "l3-source", "original"]


def mask(path):
    image = np.asarray(Image.open(path).convert("L"))
    if image.shape != (512, 512) or not np.isin(image, (0, 255)).all() or not image.any():
        raise ValueError(f"Invalid 512px mask: {path}")
    return image == 255


def silhouette(root, name):
    return mask(root / "masks" / (name.split("-")[0] + ".png"))


def fixtures(root, prior, clicks):
    frames, masks = root / "frames", root / "masks"
    frames.mkdir()
    masks.mkdir()
    original = mask(prior / "masks/l0.png")
    bag = mask(clicks / "regions/masks/009.png")
    if (bag & original).any() or not np.array_equal(
        original, mask(clicks / "regions/masks/004.png")
    ):
        raise ValueError("Masks no longer registered")
    Image.fromarray(original).save(masks / "original.png")
    Image.fromarray(bag).save(masks / "bag.png")
    photo = prior / "frames/original.png"
    if digest(photo) != read(prior / "design.json")["images"]["original"]:
        raise ValueError("Original changed")
    (frames / "original.png").write_bytes(photo.read_bytes())
    for layout in range(4):
        for mode in ("source", "larger", "denser", "flat"):
            name = f"l{layout}-{mode}.png"
            rgb, cloth, ink = render(original, layout, mode)
            if mode == "source":
                base = rgb[~cloth]
                Image.fromarray(cloth).save(masks / f"l{layout}.png")
            if not np.array_equal(base, rgb[~cloth]) or (ink & ~cloth).any():
                raise ValueError("Unregistered control")
            if mode != "flat":
                Image.fromarray(rgb).save(frames / name)
            Image.fromarray(ink).save(masks / name)
    save(
        root / "design.json",
        {
            "images": {p.stem: digest(p) for p in sorted(frames.glob("*.png"))},
            "masks": {p.stem: digest(p) for p in sorted(masks.glob("*.png"))},
            "source_latents": {
                k: read(prior / k / "encode/hashes.json")["original"] for k in ("qwen", "ideo")
            },
        },
    )


def weights(kind):
    return os.environ["QWEN_IMAGE21_MODEL_DIR" if kind == "qwen" else "IDEO"]


def extract(root, prior, kind):
    folder = root / kind
    stamps = read(folder / "encode/hashes.json")
    if stamps["original"] != read(root / "design.json")["source_latents"][kind]:
        raise ValueError("Native source is different from Scene Lab 62")
    clean = folder / "latent"
    clean.mkdir()
    for name, stamp in stamps.items():
        path = folder / "encode" / (name + ".f32")
        if digest(path) != stamp:
            raise ValueError("Stale native encoding")
        (clean / (name + ".clean")).write_bytes(path.read_bytes())
    subprocess.run(
        [
            root / "decode-probe",
            kind,
            weights(kind),
            folder / "baseline",
            *sorted(clean.glob("*.clean")),
        ],
        check=True,
    )
    selected = TRAIN + TEST
    subprocess.run(
        [
            root / "features",
            kind,
            weights(kind),
            "extract",
            folder / "features",
            *(clean / (n + ".clean") for n in selected),
        ],
        check=True,
    )
    hashes = {}
    for name in selected:
        base = digest(folder / "baseline" / (name + ".png"))
        if digest(folder / "features" / (name + ".png")) != base:
            raise ValueError("Feature extraction changed native PNG")
        if name == "original" and base != digest(prior / kind / "decoded/original.png"):
            raise ValueError("Different original reconstruction")
        hashes[name] = dict(png=base, features=digest(folder / "features" / (name + ".f32")))
    save(folder / "features.json", hashes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fixtures", "encode", "extract"))
    cli.add_argument("root", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("--clicks", type=Path)
    cli.add_argument("--kind", choices=("qwen", "ideo"))
    args = cli.parse_args()
    root, prior = args.root.resolve(), args.prior.resolve()
    if args.stage == "fixtures" and args.clicks:
        fixtures(root, prior, args.clicks)
    elif args.stage == "encode" and args.kind:
        encode(root, args.kind)
    elif args.stage == "extract" and args.kind:
        extract(root, prior, args.kind)
    else:
        cli.error("Provide --clicks for fixtures or --kind for native runs")
