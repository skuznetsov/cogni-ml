"""Decode a fixed visual audit panel with the original DCAE-V on MPS."""

import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from hy_box_probe import MOVES, read_sources
from hy_contact_decode import load_decoder


def decode(model, z):
    x = (
        torch.from_numpy(z)
        .permute(3, 0, 1, 2)[None]
        .to("mps", dtype=torch.float32)
        .contiguous()
    )
    y = model(x, {}, "decoder.")
    if tuple(y.shape) != (1, 3, 4 * len(z), 512, 512):
        raise ValueError(y.shape)
    a = y[0, :, -1].float().cpu().permute(1, 2, 0).numpy()
    if not np.isfinite(a).all():
        raise ValueError("Bad decoded frames")
    return np.rint(np.clip((a + 1) * 127.5, 0, 255)).astype(np.uint8)


def panels(root):
    _, z = read_sources(root)
    free = np.load(root / "sampler" / "step-8.npy")
    local, wide = np.split(np.load(root / "anchored" / "step-1.npy"), 2)
    # Use one appearance for the visual checks. All stills are scored in Z.
    for i in range(3):
        base = i * len(MOVES)
        np.testing.assert_array_equal(local[base], wide[base])
        yield f"wide-{i}-0", wide[base : base + 1]
    for j in (1, 2, 3):
        yield f"wide-0-{j}", wide[j : j + 1]
    outline = np.load(root / "outline" / "step-1.npy")
    np.testing.assert_array_equal(outline[::4], wide[::4])
    for i, j in (
        (0, 2),
        (1, 2),
        (2, 2),
        (2, 3),
        (0, 1),
        (1, 3),
        (0, 3),
        (1, 1),
        (2, 1),
    ):
        k = i * len(MOVES) + j
        yield f"outline-{i}-{j}", outline[k : k + 1]
    yield "single", z[:1]
    yield "repeat", np.stack((z[0], z[0]))
    yield "free", np.stack((z[0], free[0]))


@torch.inference_mode()
def reconstruct(root):
    folder = root / "audit"
    # Refuse a stale or incomplete audit from a different sampling run.
    folder.mkdir(exist_ok=False)
    model = load_decoder().float()
    start = time.monotonic()
    for tag, a in panels(root):
        name = folder / f"{tag}.png"
        out = decode(model, a)
        Image.fromarray(out).save(name)
        print(name.name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    reconstruct(parser.parse_args().root)
