"""Replay fixed-image runs, reading the trained head after attention and FFN."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import hy_box_i2v as model

CUTS = (7, 15, 23, 31, 39, 47)
KEYS = (
    "seed",
    "source",
    "history",
    "noise",
    "sigmas",
    "cache_sigma",
    "full_segment_attention",
    "first_action",
    "changed_token",
    "torch",
)


def baseline(root, receipt):
    path = root / f"seed{receipt['seed']}" / "run.json"
    previous = json.loads(path.read_text())
    for key in KEYS:
        if previous[key] != receipt[key]:
            raise ValueError(f"Reference mismatch: {key}")
    if previous["changed_token"] != 112 or len(previous["sigmas"]) != 9:
        raise ValueError("Expected the motion-first prompt and eight Euler steps")
    for name in ("left", "right"):
        arm = previous["arms"][name]
        z = np.load(path.parent / f"{name}.npy", allow_pickle=False)
        if (
            arm["noise"] != previous["noise"]
            or len(arm["steps"]) != 8
            or arm["sha256"] != arm["steps"][-1]["sha256"]
            or hashlib.sha256(z.tobytes()).hexdigest() != arm["sha256"]
        ):
            raise ValueError("Corrupt baseline")
    return previous


def save_state(folder, step, index, img):
    # Store exact BF16 words without a half-precision conversion.
    if img.dtype != torch.bfloat16:
        raise TypeError(f"Unexpected hidden dtype {img.dtype}")
    data = img.detach().cpu().contiguous().view(torch.int16).numpy()
    file = folder / f"s{step}-b{index:02d}.npy"
    with file.open("xb") as out:
        np.save(out, data, allow_pickle=False)
    return hashlib.sha256(data.tobytes()).hexdigest()


class Trace:
    def __init__(self, root):
        self.root = root

    def start(self, seed, dest, receipt):
        self.dest = dest
        self.previous = baseline(self.root, receipt)

    def begin(self, name, step, x, sigma):
        self.folder = self.dest / name
        if step == 1:
            self.folder.mkdir()
        self.step = step
        self.x = x.float()
        self.sigma = sigma
        self.expected = self.previous["arms"][name]["steps"][step - 1]["sha256"]
        self.states = {}
        self.readouts = []
        self.middle = []

    def before(self, block):
        self.hook = block.img_norm2.register_forward_pre_hook(
            lambda _mod, args: self.middle.append(args[0])
        )

    def after(self, i, img, vec, head, txt, advance):
        self.hook.remove()
        if len(self.middle) != 1 or i != len(self.readouts):
            raise ValueError("Missing or duplicated attention boundary")
        if self.step == 1 or i in CUTS:
            self.states[str(i)] = save_state(self.folder, self.step, i, img)
        self.readouts.append(
            torch.stack([head(z, vec).float() for z in (self.middle.pop(), img)])
        )
        return img

    def end(self, velocity, digest):
        if digest != self.expected:
            raise ValueError(
                f"Observer changed baseline at {self.folder}, step {self.step}"
            )
        if len(self.readouts) != 54 or not torch.equal(self.readouts[-1][1], velocity):
            raise ValueError("Terminal lens failed to reproduce actual model output")
        clean = (
            (self.x - self.sigma * torch.stack(self.readouts))
            .reshape(54, 2, *model.SHAPE)
            .cpu()
            .numpy()
        )
        if not np.isfinite(clean).all():
            raise ValueError("Nonfinite intermediate readout")
        tmp = self.folder / f".step{self.step}.npz"
        np.savez(tmp, clean=clean, sha256=digest, states=json.dumps(self.states))
        tmp.rename(self.folder / f"step{self.step}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=model.SEEDS)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model.run(args.baseline, args.seeds, output=args.output, probe=Trace(args.baseline))
