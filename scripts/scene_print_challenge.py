"""A displaced bag overlapping the hem and a detached swatch of the same textile."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from scene_dot_probe import encode
from scene_pivot_trace import digest, read, save
from scene_print_controls import render
from scene_print_probe import mask, weights


def challenge(original):
    rgb, dress, ink = render(original, 2)
    bag = (rgb[..., 0] < 60) & (rgb[..., 2] > 60)
    y, x = np.nonzero(bag)
    cutout = rgb[bag].copy()
    rgb[bag] = rgb[y, 432]
    moved = np.zeros_like(bag)
    moved[y + 116, x - 135] = True
    rgb[moved] = cutout
    swatch = np.zeros_like(dress)
    swatch[195:283, 30:88] = True
    if np.any(dress & swatch) or not np.any(dress & moved) or not dress[255:343, 227:285].all():
        raise ValueError("Invalid distractor registration")
    rgb[swatch] = rgb[255:343, 227:285].reshape(-1, 3)
    return rgb, {
        "challenge": dress & ~moved,
        "challenge-ink": ink & ~moved,
        "challenge-bag": moved,
        "challenge-swatch": swatch,
    }


def run(root):
    rgb, masks = challenge(mask(root / "masks/original.png"))
    work = root / "stress"
    work.mkdir()
    p = work / "frames"
    p.mkdir()
    name = "challenge.png"
    Image.fromarray(rgb).save(p / name)
    (root / "frames" / name).write_bytes((p / name).read_bytes())
    for label, data in masks.items():
        Image.fromarray(data).save(root / "masks" / (label + ".png"))
    save(work / "design.json", {"images": {"challenge": digest(p / name)}})
    for kind in ("qwen", "ideo"):
        (work / (kind + "-probe")).symlink_to(root / (kind + "-probe"))
        encode(work, kind)
        path = work / kind / "challenge.clean"
        path.write_bytes((work / kind / "encode/challenge.f32").read_bytes())
        subprocess.run(
            [root / "features", kind, weights(kind), "extract", root / kind / "features", path],
            check=True,
        )
        item = root / kind / "features/challenge.f32"
        save(
            work / kind / "hashes.json",
            dict(
                input=read(work / kind / "encode/hashes.json")["challenge"], features=digest(item)
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root.resolve())
