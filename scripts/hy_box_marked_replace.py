"""Replace donor coordinates after block 39, checking the saved additive controls."""

import argparse
from pathlib import Path

import numpy as np
import torch

import hy_box_marked_transfer as transfer
from hy_box_marked_contrast import paired
from hy_box_marked_transfer import BLOCK, CHANNELS, RANK, model, read, read_state, write
from hy_box_motion_trace import KEYS
from hy_box_motion_transfer import projection, suffix

CONTROLS = {"replace": "projected", "replace_contrast": "contrastive"}


def replace(recipient, donor, basis):
    """Project only the difference, retaining the recipient outside the basis."""
    if recipient.shape != donor.shape:
        raise ValueError("Different token layouts")
    return recipient + transfer.subspace(donor - recipient, basis)


def check_step(initial, velocity, dt, expected):
    y = (initial.float() + dt * velocity).to(model.DTYPE)
    digest = model.tensor_hash(y)
    if digest != expected:
        raise ValueError("First-step replay differs from the saved control")
    return digest


def contrast_basis(root, seed):
    p = root / "contrastive" / f"seed{seed}"
    info = read(p / "probe.json")
    u = np.load(p / "basis.npy", allow_pickle=False)
    if (
        info["held_out"] != seed
        or info["block"] != BLOCK
        or info["rank"] != RANK
        or set(info["training"]) != {str(s) for s in transfer.split(seed)}
        or u.shape != (CHANNELS, RANK)
        or u.dtype != np.float32
        or model.digest(u.tobytes()) != info["sha256"]
        or not np.allclose(u.T @ u, np.eye(RANK), atol=1e-5)
    ):
        raise ValueError("Invalid appearance-penalized basis")
    return u, info


def prepare_inputs(root, seed):
    blue, red, a, b = paired(root, seed)
    r = read_state(red / "recipient", b["recipient"])
    donor = read_state(blue / "donor", a["donor"])
    anchor = read_state(blue / "anchor", a["anchor"])
    old = read(red / "probe.json")["diagnostic"]
    bases = [transfer.load_basis(root, seed), contrast_basis(root, seed)]
    if old["basis"] != bases[0][1]:
        raise ValueError("Wrong unmarked basis")
    replay, patches, info = {}, {}, {}
    for (name, previous), (u, record) in zip(CONTROLS.items(), bases, strict=True):
        recorded = old[previous] if previous == "projected" else record
        add = r + transfer.subspace(donor - anchor, u)
        replay[name] = torch.from_numpy(add).bfloat16()
        if model.tensor_hash(replay[name]) != recorded["injected_sha256"]:
            raise ValueError("Saved additive patch mismatch")
        y = replace(r, donor, u)
        patches[name] = torch.from_numpy(y).bfloat16()
        rounded = patches[name].float().numpy()
        norm = np.linalg.norm((donor - r) @ u)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Degenerate donor contrast")
        info[name] = dict(
            basis=record["sha256"],
            control=previous,
            injected_sha256=model.tensor_hash(patches[name]),
            relative_coordinate_error=float(
                np.linalg.norm((rounded - donor) @ u) / norm
            ),
            relative_rounding_error=float(np.linalg.norm(rounded - y) / norm),
        )
    return b["recipient"], replay, patches, info


class Replacement:
    def __init__(self, root):
        self.root = root

    def start(self, seed, dest, receipt):
        self.dest = dest
        self.red = read(self.root / "red" / dest.name / "run.json")
        other = read(self.root / "contrastive" / dest.name / "run.json")
        if any(ref[k] != receipt[k] for k in KEYS for ref in (self.red, other)):
            raise ValueError("Changed red conditioning")
        self.arms = {**self.red["arms"], **other["arms"]}
        self.expected, self.replay, self.patches, self.info = prepare_inputs(
            self.root, seed
        )
        self.target, self.opposite = transfer.directions(seed)
        self.dt = receipt["sigmas"][1] - receipt["sigmas"][0]
        return dict.fromkeys(CONTROLS, self.target)

    def prepare(self, forward, captions, initial):
        # Use the opposite red caption only to measure first-step velocity.
        self.step = 0
        self.oracle = (
            forward(initial.clone(), captions[self.opposite], 1.0, False).cpu().numpy()
        )

    def begin(self, name, step, x, sigma):
        self.name, self.step, self.initial = name, step, x

    def before(self, block):
        pass

    def after(self, i, img, vec, head, txt, advance):
        if self.step != 1 or i != BLOCK:
            return img
        if (
            img.dtype != torch.bfloat16
            or model.digest(img.cpu().contiguous().view(torch.int16).numpy().tobytes())
            != self.expected
        ):
            raise ValueError("Unmatched recipient at block 39")

        def replay(state, arm):
            vel = head(suffix(i, state, txt, advance), vec).float()
            sha = check_step(
                self.initial, vel, self.dt, self.arms[arm]["steps"][0]["sha256"]
            )
            return vel.cpu().numpy(), sha

        info = self.info[self.name]
        self.base, info["recipient_step"] = replay(img, "recipient")
        add, info["control_step"] = replay(
            self.replay[self.name].to(img.device), info["control"]
        )
        info["control_velocity"] = projection(self.base, self.oracle, add)
        return self.patches[self.name].to(img.device)

    def end(self, velocity, digest):
        if self.step == 1:
            row = self.info[self.name]
            row["first_step"] = digest
            row["velocity"] = projection(self.base, self.oracle, velocity.cpu().numpy())
            write(self.dest / f"{self.name}.json", row)
            print(self.name, row, flush=True)


def run(root, out, seeds):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    for label in ("red", "blue"):
        (out / label).symlink_to(root / label, target_is_directory=True)
    results = out / "replacement"
    results.mkdir()
    model.run(root / "red", seeds, output=results, probe=Replacement(root))
    for seed in seeds:
        case = out / f"seed{seed}"
        case.mkdir()
        for name in ("recipient", "donor", *CONTROLS.values()):
            (case / name).symlink_to(root / case.name / name, target_is_directory=True)
        transfer.publish_run(results / case.name, case, seed, "red")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--seeds", type=int, choices=model.SEEDS, nargs="+", default=model.SEEDS
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.baseline.resolve(strict=True), args.output.resolve(), args.seeds)
