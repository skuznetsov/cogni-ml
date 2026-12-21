"""Trace joint and neighbor responses in a frozen HyNomas inpainting experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch

from hy_box_probe import (
    MOVES,
    SHAPE,
    denoiser,
    digest,
    inputs,
    outline,
    read_sources,
    schedule,
)
from hy_box_panel import JOINTS, render

NAMES = ("joint", "b", "bg", "a", "left", "right", "joint_rms", "b_rms", "bg_rms")
REGIONS = ((4, 6, 6, 10), (6, 10, 9, 12), (1, 3, 6, 12), (7, 10, 3, 7))


def region(sweep=False):
    mask = np.zeros((16, 16, 1), bool)
    mask[4:6, 6:10] = True
    mask[5:11, slice(7, 15) if sweep else slice(8, 13)] = True
    return mask


def drive(rows, z, sweep=False):
    eps, m, t = inputs(rows, z, outline)
    base = np.repeat(z, len(MOVES), axis=0)
    d = np.where(m & ~region(sweep), t, base)
    return (u.reshape(len(z), 4, *SHAPE) for u in (eps, d))


def calibration(z):
    """Isolated B-core copy controls. No joint type or A command selects a copy."""
    a = np.repeat(z[:, None], 4, axis=1)
    for j, lag in [(1, 2), (2, -1)]:
        a[:, j, 6:10, 9 + lag : 12 + lag] = z[:, 6:10, 9:12]
    return a


def move_control(z):
    """Erase the source and move the entire B rectangle for tracker validation."""
    a = np.repeat(z[:, None], 4, axis=1)
    for j, lag in [(1, 2), (2, -1)]:
        a[:, j, 5:11, 8:13] = z[:, 5:11, 14:15]
        a[:, j, 5:11, 8 + lag : 13 + lag] = z[:, 5:11, 8:13]
    return a


def readout(x):
    """Within-layer response relative to neutral and two spatial copy templates."""
    h = x.reshape(-1, 4, 16, 16, x.shape[-1])
    rms = []
    rel = []
    for top, end, left, right in REGIONS:
        patch = h[:, :, top:end, left:right].flatten(2)
        base = patch[:, :1]
        value = (patch[:, 1:] - base).square().mean(-1).sqrt()
        rel.append(value / base.square().mean(-1).sqrt().clamp_min(1e-8))
        rms.append(value)
    src = h[:, :1, 6:10, 9:12].flatten(2)
    projections = []
    for lag in (-1, 2):
        dest = h[:, :, 6:10, 9 + lag : 12 + lag].flatten(2)
        diff = dest[:, 1:] - dest[:, :1]
        direction = src - dest[:, :1]
        projections.append(
            (diff * direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-10)
        )
    return torch.stack(rel + projections + rms[:3], dim=-1)


class Trace:
    def __init__(self):
        self.states = []

    def __call__(self, index, before, middle, after):
        if index == 0:
            self.states.append(readout(before))
        if len(self.states) != 2 * index + 1:
            raise ValueError("Missing block")
        self.states.extend([readout(middle), readout(after)])

    def finish(self):
        if len(self.states) != 109:
            raise ValueError("Incomplete attention and FFN coverage")
        a = torch.stack(self.states).cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite trace")
        return a


def trial(folder, predict, owners, driver, eps, sigmas, *, control=False, sweep=False):
    folder.mkdir()
    carry = torch.from_numpy(region(sweep).reshape(1, 256, 1)).to(driver.device)
    traces = []
    x = None
    for n, (s, s2) in enumerate(zip(sigmas, sigmas[1:])):
        # Each step reimposes only the moving plate and surrounding context.
        # No source is reintroduced inside the released mask after initialization.
        xt = (1 - s) * driver + s * eps
        if x is not None:
            xt = torch.where(carry, x, xt)
        obs = Trace()
        x = predict(xt, owners, s, s2, obs)
        a = obs.finish()
        if control and np.any(a[:, :, 2]):
            raise ValueError("Matched null changed")
        if s == 1 and np.any(a):
            raise ValueError("Branch information leaked into the first step")
        traces.append(a)
        arr = x.reshape(-1, 4, *SHAPE).cpu().numpy()
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite prediction")
        np.save(folder / f"step-{n + 1}.npy", arr)
        np.save(folder / f"input-{n + 1}.npy", xt.reshape(-1, 4, *SHAPE).cpu().numpy())
        print(
            folder.name,
            n + 1,
            s,
            s2,
            round(float(arr.std()), 4),
            digest(arr),
            flush=True,
        )
    np.savez(folder / "trace.npz", states=np.stack(traces), sigmas=sigmas, names=NAMES)
    np.save(folder / "final.npy", arr)


@torch.inference_mode()
def run(previous, root, *, followup=False):
    rows, z = read_sources(previous)
    for i, r in enumerate(rows):
        if digest(render(i // 3, JOINTS[i % 3])) != r["image"]:
            raise ValueError("Wrong still")
    eps, drivers = drive(rows, z)
    with np.load(previous / "outline" / "inputs.npz") as data:
        np.testing.assert_array_equal(data["eps"], eps.reshape(-1, *SHAPE))
        np.testing.assert_array_equal(data["z"], z)
        old = np.where(data["mask"], data["target"], np.repeat(z, 4, axis=0))

    def tensor(a):
        return torch.from_numpy(a).reshape(-1, 256, 32).to("mps")

    folder = root / "release"
    owners = torch.arange(len(z), device="mps").repeat_interleave(4)
    eps = tensor(eps)
    if followup:
        np.testing.assert_array_equal(np.load(folder / "mask.npy"), region())
        if any((folder / m).exists() for m in ("shift", "soft", "sweep")):
            raise FileExistsError("Follow-up already started")
        np.save(folder / "sweep-mask.npy", region(True))
        with denoiser(z, keep=True) as predict:
            trial(
                folder / "shift",
                predict,
                owners,
                tensor(move_control(z)),
                eps,
                [0.35, 0.0],
                control=True,
            )
            for name in ("soft", "sweep"):
                sweep = name == "sweep"
                _, d = drive(rows, z, sweep)
                trial(
                    folder / name,
                    predict,
                    owners,
                    tensor(d),
                    eps,
                    [0.35, 0.175, 0.0],
                    sweep=sweep,
                )
        return
    folder.mkdir()
    np.save(folder / "mask.npy", region())
    sig = schedule()
    with denoiser(z, keep=True) as predict:
        # Cross-check the refactored loop against the previous captured result.
        x = predict(0.65 * tensor(old) + 0.35 * eps, owners, 0.35, 0)
        np.testing.assert_array_equal(
            x.reshape(-1, *SHAPE).cpu().numpy(),
            np.load(previous / "outline" / "step-1.npy"),
        )
        print("v39 replay exact", flush=True)
        trial(
            folder / "control",
            predict,
            owners,
            tensor(calibration(z)),
            eps,
            sig[-2:],
            control=True,
        )
        for name, steps in (("anchor", 1), ("partial", 2), ("full", 8)):
            trial(
                folder / name, predict, owners, tensor(drivers), eps, sig[-steps - 1 :]
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--followup", action="store_true")
    args = cli.parse_args()
    run(args.previous, args.root, followup=args.followup)
