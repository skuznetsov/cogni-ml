"""Test measured red target coordinates in the shifted block-39 experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch

import hy_box_context as context
import hy_box_marked_transfer as transfer
from hy_box_marked_transfer import BLOCK, SHAPE, model, read, write


def same_inputs(previous, replay):
    if {k: v for k, v in previous.items() if k != "arms"} != {
        k: v for k, v in replay.items() if k != "arms"
    }:
        raise ValueError("Changed rollout inputs or schedule")


def donor_prefix(previous, root, seed):
    folder = Path("blue") / f"seed{seed}"
    old, new = (read(base / folder / "run.json") for base in (previous, root))
    same_inputs(old, new)
    meta = read(root / folder / "states.json")
    arm = new["arms"]["donor"]
    original = old["arms"]["donor"]
    if (
        new["seed"] != seed
        or meta != read(previous / folder / "states.json")
        or meta["command"] != transfer.directions(seed)[1]
        or arm["noise"] != original["noise"]
        or arm["noise"] != new["noise"]
        or arm["prefix_steps"] != 3
        or len(original["steps"]) != 8
        or [s["sha256"] for s in arm["steps"]]
        != [s["sha256"] for s in original["steps"][:3]]
    ):
        raise ValueError("The blue trajectory did not replay")
    return new, meta


def measured_swap(live, donor, target, u):
    """Replace only the predictor output, preserving the old FP32 operation order."""
    if target.shape != live.shape or not np.isfinite(target).all():
        raise ValueError("Invalid red target")
    contrast = donor @ u - target @ u
    direct = (target - live) @ u
    size = context.norm(direct)
    if not 0 < size < np.inf:
        raise ValueError("No measured direction")
    error = context.norm(((donor - live) @ u - contrast) - direct) / size
    if not error <= 1e-4:
        raise ValueError("Unstable subtraction of measured contrast")
    edited, stats = context.scaled_swap(live, donor, u, contrast)
    stats["measured_norm"] = stats.pop("context_norm")
    stats["direction_error"] = error
    stats["unscaled_coordinate_norm"] = size
    return edited, stats


def check_match(stats, old):
    baseline = old["norm_match"]
    measured = stats["measured_norm"]
    if (
        stats["control_sha256"] != old["injections"]["plain"]["3"]["injected_sha256"]
        or stats["control_sha256"] != baseline["control_sha256"]
        or stats["plain_norm"] != baseline["plain_norm"]
        or not 0 < measured < np.inf
        or not 0 < baseline["context_norm"] < np.inf
        or not 0 < baseline["plain_norm"] < np.inf
        or max(abs(measured / baseline[k] - 1) for k in ("plain_norm", "context_norm"))
        > context.TOLERANCE
    ):
        raise ValueError("Unmatched third-step BF16 update")


class Measured(context.Recipient):
    arm = "measured"

    def __init__(self, root, basis_root, previous):
        super().__init__(root, basis_root)
        self.previous = previous

    def start(self, seed, dest, receipt):
        self.dest, self.seed = dest, seed
        self.original, self.desired = transfer.directions(seed)
        blue, meta = donor_prefix(self.previous, self.root, seed)
        transfer.match(blue, receipt)
        saved = self.previous / "red" / dest.name
        red = read(saved / "run.json")
        same_inputs(red, receipt)
        self.old = read(saved / "probe.json")
        self.sigma = receipt["sigmas"][2]
        self.u, record = transfer.load_basis(self.basis_root, seed)
        self.load_states(
            self.root / "blue" / dest.name,
            meta,
            blue["arms"]["donor"],
            record,
            (self.arm,),
        )
        if self.sigma != 0.9375 or any(
            self.stats[k] != self.old[k]
            for k in ("seed", "basis", "x3", "donor_states")
        ):
            raise ValueError("Changed basis, donor or sigma")
        for op in context.ARMS:
            arm = red["arms"][op]
            if arm["commands"] != [self.original] * 8 or any(
                arm["steps"][i - 1]["sha256"] != self.old["euler_prefix"][str(i)]
                for i in (1, 2)
            ):
                raise ValueError("Unpaired red controls")
        self.truth = None
        return {self.arm: (self.original,) * 8}

    def prepare(self, forward, captions, initial):
        self.name, self.step = "target", 3
        forward(self.x3, captions[self.desired], self.sigma, False)
        self.check_input()
        if self.truth is None or self.stats["target"] != self.old["target"]:
            raise ValueError("Measured red target differs from the blind diagnostic")
        self.stats["target_command"] = self.desired

    def after(self, i, img, vec, head, txt, advance):
        if i != BLOCK or self.step > 3:
            return img
        if self.name == "target" or self.step < 3:
            result = super().after(i, img, vec, head, txt, advance)
            if self.name == self.arm and any(
                self.edits[self.name][self.step]
                != self.old["injections"][op][str(self.step)]
                for op in context.ARMS
            ):
                raise ValueError("Changed red intervention prefix")
            return result
        if tuple(img.shape) != SHAPE or img.dtype != torch.bfloat16:
            raise ValueError("Unexpected visual tokens")
        live = img.float().cpu().numpy()[0]
        digest = model.digest(live.tobytes())
        if any(
            digest != self.old["injections"][op]["3"]["input_sha256"]
            for op in context.ARMS
        ):
            raise ValueError("Different live red input to the swap")
        edited, stats = self.swap(live)
        check_match(stats, self.old)
        self.stats["norm_match"] = stats
        self.edits[self.name][3] = dict(
            input_sha256=digest, injected_sha256=model.tensor_hash(edited)
        )
        print(self.seed, "matched", self.arm, "update", stats, flush=True)
        return edited.unsqueeze(0).to(img.device)

    def swap(self, live):
        return measured_swap(live, self.donors[3], self.truth, self.u)

    def end(self, velocity, digest):
        super().end(velocity, digest)
        if self.step < 3 and digest != self.old["euler_prefix"][str(self.step)]:
            raise ValueError("Red Euler prefix differs from the controls")

    def after_arms(self, query):
        self.stats["euler_prefix"] = self.prefix
        write(self.dest / "probe.json", self.stats)


def run(basis_root, previous, root, color, seeds):
    out = root / color
    out.mkdir(parents=True, exist_ok=True)
    if color == "blue":
        model.run(
            previous / color, seeds, output=out, probe=context.Donor(), prefix_steps=3
        )
        for seed in seeds:
            donor_prefix(previous, root, seed)
        return
    probe = Measured(root, basis_root, previous)
    model.run(previous / color, seeds, output=out, probe=probe)
    for seed in seeds:
        case = root / f"seed{seed}"
        case.mkdir()
        transfer.publish_run(
            out / case.name,
            case,
            seed,
            color,
            injections={"measured": (1, 2, 3)},
            third_strengths={"measured": context.STRENGTH},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("basis_root", "previous", "root"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--color", choices=("blue", "red"), required=True)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=model.SEEDS, default=model.SEEDS
    )
    args = parser.parse_args()
    run(args.basis_root, args.previous, args.root, args.color, args.seeds)
