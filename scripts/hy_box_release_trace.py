"""Audit captured Euler inputs and export matched 54-block medians and terminal Z."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from hy_box_panel import JOINTS
from hy_box_probe import MOVES, SHAPE, read_sources, schedule
from hy_box_release import NAMES, calibration, drive, move_control, readout, region
from hy_box_release_score import both_b, sites


def validate(folder, drivers, eps, sigmas, mask, *, control=False):
    with np.load(folder / "trace.npz") as trace:
        states = trace["states"]
        np.testing.assert_array_equal(trace["sigmas"], sigmas)
        np.testing.assert_array_equal(trace["names"], NAMES)
    if (
        states.shape != (len(sigmas) - 1, 109, 12, 3, len(NAMES))
        or not np.isfinite(states).all()
    ):
        raise ValueError("Incomplete or invalid trace")
    if control and np.any(states[:, :, :, 2]):
        raise ValueError("Nonzero null response")
    if sigmas[0] == 1 and np.any(states[0]):
        raise ValueError("First pass has no intervention")
    prev = None
    for n, sigma in enumerate(sigmas[:-1], 1):
        xt = np.load(folder / f"input-{n}.npy")
        after = np.load(folder / f"step-{n}.npy")
        for a in (xt, after):
            if (
                a.shape != (12, 4, *SHAPE)
                or a.dtype != np.float32
                or not np.isfinite(a).all()
            ):
                raise ValueError("Bad Euler grid")
            if control:
                np.testing.assert_array_equal(a[:, 3], a[:, 0])
            if sigma == 1:
                np.testing.assert_array_equal(a, np.repeat(a[:, :1], 4, axis=1))
        prescribed = (1 - sigma) * drivers + sigma * eps
        if prev is not None:
            # Exact comparison on the carried cells, including hardware.
            np.testing.assert_array_equal(
                xt[:, :, mask[..., 0]], prev[:, :, mask[..., 0]]
            )
            prescribed = np.where(mask, prev, prescribed)
        np.testing.assert_allclose(xt, prescribed, atol=1e-6, rtol=1e-6)
        prev = after
    np.testing.assert_array_equal(prev, np.load(folder / "final.npy"))
    return states, prev


def rows(mode, states, sigmas):
    # Only the four matched appearance/seed groups are replicates.
    med = np.median(states.reshape(len(states), -1, 4, 3, 3, len(NAMES)), axis=2)
    for step, values in enumerate(med):
        for idx, panel in enumerate(values):
            phase = "input" if idx == 0 else "attention" if idx % 2 else "ffn"
            for link, joint in enumerate(JOINTS):
                for j, dx in enumerate(MOVES[1:]):
                    yield [
                        mode,
                        step + 1,
                        sigmas[step],
                        (idx + 1) // 2,
                        phase,
                        joint,
                        dx,
                        *panel[link, j],
                    ]


def export(previous, root, followup):
    manifest, z = read_sources(previous)
    folder = root / "release"
    np.testing.assert_array_equal(np.load(folder / "mask.npy"), region())
    modes = {
        "control": schedule()[-2:],
        "anchor": schedule()[-2:],
        "partial": schedule()[-3:],
        "full": schedule(),
    }
    if followup:
        np.testing.assert_array_equal(np.load(folder / "sweep-mask.npy"), region(True))
        modes.update(
            shift=[0.35, 0.0], soft=[0.35, 0.175, 0.0], sweep=[0.35, 0.175, 0.0]
        )
    curves, terminals = [], []
    for mode, sigmas in modes.items():
        sweep = mode == "sweep"
        eps, drivers = drive(manifest, z, sweep)
        control = mode in ("control", "shift")
        if control:
            drivers = (calibration if mode == "control" else move_control)(z)
        states, final = validate(
            folder / mode, drivers, eps, sigmas, region(sweep), control=control
        )
        if mode == "full":
            first = np.load(folder / mode / "step-1.npy").reshape(-1, *SHAPE)
            np.testing.assert_array_equal(
                first, np.load(previous / "sampler" / "step-1.npy")
            )
        end = readout(torch.from_numpy(final).reshape(-1, 256, 32)).numpy()
        print(
            mode,
            "steps",
            len(states),
            "end Z median projection R, L",
            np.median(end[:, 0, 5]),
            np.median(end[:, 1, 4]),
        )
        if mode == "shift":
            for j, dx in [(1, 64), (2, -32)]:
                print(
                    "Recovered positive control",
                    dx,
                    sum(both_b(sites(f[0], f[j]), dx) for f in final),
                    "/ 12",
                )
        if control:
            continue
        curves.extend(rows(mode, states, sigmas))
        for i, panel in enumerate(end):
            for j, dx in enumerate(MOVES[1:]):
                terminals.append([mode, i // 3, JOINTS[i % 3], dx, *panel[j]])
    for name, header, data in (
        (
            "layers",
            ["mode", "step", "sigma", "block", "phase", "joint_type", "dx"],
            curves,
        ),
        ("terminal", ["mode", "layout", "joint_type", "dx"], terminals),
    ):
        with (root / f"{name}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([*header, *NAMES])
            writer.writerows(data)
        print(name, len(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--followup", action="store_true")
    args = cli.parse_args()
    export(args.previous, args.root, args.followup)
