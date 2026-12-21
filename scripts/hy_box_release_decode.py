"""Audit one matched appearance with the same pinned DCAE-V decoder as v39."""

import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch

from hy_box_decode import decode
from hy_contact_decode import load_decoder
from hy_box_probe import SHAPE


@torch.inference_mode()
def audit(runs):
    model = load_decoder().float()
    started = time.monotonic()
    for run in runs:
        frames = np.load(run / "final.npy")
        if frames.shape != (12, 4, *SHAPE) or not np.isfinite(frames).all():
            raise ValueError("Bad latent panel")
        folder = run / "audit"
        folder.mkdir()
        for j in (0, 2, 1, 3):
            for i in range(3):
                image = decode(model, frames[i, j : j + 1])
                name = folder / f"{i}-{j}.png"
                Image.fromarray(image).save(name)
                print(
                    run.name,
                    name.name,
                    round(time.monotonic() - started, 2),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    audit(p.parse_args().runs)
