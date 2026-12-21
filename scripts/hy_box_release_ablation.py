"""Test a specific path for transmitting the edit in the soft, wide-mask run."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from hy_box_probe import denoiser, read_sources
from hy_box_release import drive, region, trial
from hy_box_release_trace import validate

SIGMAS = [0.35, 0.175, 0.0]


def neutralize(top, device):
    """Reset future image states before attention without changing history or text."""
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[top : top + 2, 6:10] = True
    mask = mask.reshape(1, 1, 256, 1).to(device)

    def patch(f):
        h = f.reshape(-1, 4, 256, f.shape[-1])
        return torch.where(mask, h[:, :1], h).reshape_as(f)

    return patch


def compare(folder, drivers, eps):
    ref, baseline = validate(folder / "sweep", drivers, eps, SIGMAS, region(True))

    # Shape is [still, command]. Compare paired norms before pooling.
    def norm(x):
        return np.linalg.norm(x[:, 1:, 6:10, 9:12].reshape(len(x), 3, -1), axis=-1)

    response = norm(baseline - baseline[:, :1])
    changes = {}
    for mode in ("mute-joint", "mute-table"):
        states, final = validate(folder / mode, drivers, eps, SIGMAS, region(True))
        np.testing.assert_array_equal(final[:, 0], baseline[:, 0])
        for n in (1, 2):
            step = f"step-{n}.npy"
            np.testing.assert_array_equal(
                np.load(folder / mode / step)[:, 0],
                np.load(folder / "sweep" / step)[:, 0],
            )
        # On the first step the chosen cells start identical across the four branches.
        np.testing.assert_array_equal(states[0, :3], ref[0, :3])
        for layer in (25, 44, 54):
            a, b = [t[1, 2 * layer, :, 1, 1] for t in (ref, states)]
            print(
                mode,
                layer,
                "short pull B relative RMS, before and after",
                np.median(a),
                np.median(b),
                "paired median ratio",
                np.median(b / a),
            )
        changes[mode] = norm(final - baseline)
        if np.any(response == 0):
            raise ValueError("No baseline B response for normalization")
        print(
            mode,
            "median intervention norm / B response in Z for +64, -32, -80",
            np.median(changes[mode] / response, axis=0),
        )
    joint, table = changes["mute-joint"], changes["mute-table"]
    print("Larger joint effect than table in Z", (joint > table).sum(), "/", joint.size)
    if np.all(table > 0):
        print(
            "Median paired joint / table for +64, -32, -80",
            np.median(joint / table, axis=0),
        )


@torch.inference_mode()
def run(previous, root, audit):
    rows, z = read_sources(previous)
    eps, drivers = drive(rows, z, True)
    folder = root / "release"
    if not audit:
        validate(folder / "sweep", drivers, eps, SIGMAS, region(True))
        owners = torch.arange(len(z), device="mps").repeat_interleave(4)

        def tensor(a):
            return torch.from_numpy(a).reshape(-1, 256, 32).to("mps")

        with denoiser(z, keep=True) as predict:
            for mode, top in [("mute-joint", 4), ("mute-table", 1)]:
                step = partial(predict, patch=neutralize(top, "mps"))
                trial(
                    folder / mode,
                    step,
                    owners,
                    tensor(drivers),
                    tensor(eps),
                    SIGMAS,
                    sweep=True,
                )
    compare(folder, drivers, eps)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "--audit", action="store_true", help="Only compare existing captures"
    )
    args = cli.parse_args()
    run(args.previous, args.root, args.audit)
