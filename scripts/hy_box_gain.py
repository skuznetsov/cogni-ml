"""Isolate the gain of the live red block-39 edit at denoise step three."""

import argparse
from pathlib import Path

import numpy as np
import torch

from hy_box_live import Live, context, fixed, model, read, transfer


def unit_swap(x, donor, target, u, reference):
    """Replay the amplified change before applying its unscaled FP32 direction."""
    # Preserve the subtraction order of measured_swap and scaled_swap.
    contrast = donor @ u - target @ u
    direction = ((donor - x) @ u - contrast) @ u.T
    old = reference["norm_match"]
    gain = old["gain"]
    if not 1 < gain < np.inf or not np.isfinite(direction).all():
        raise ValueError("Invalid matched gain or direction")
    replay = torch.from_numpy(x + np.float32(gain) * direction).bfloat16()
    matched = dict(
        gain=gain,
        norm=context.norm(replay.float().numpy() - x),
        injected_sha256=model.tensor_hash(replay),
    )
    if (
        matched["injected_sha256"]
        != reference["injections"]["live"]["3"]["injected_sha256"]
        or matched["norm"] != old["measured_norm"]
    ):
        raise ValueError("Amplified edit did not replay")
    unit = torch.from_numpy(x + direction).bfloat16()
    size = context.norm(unit.float().numpy() - x)
    if not 0 < size < matched["norm"]:
        raise ValueError("Degenerate unit update")
    return unit, size, matched


class Gain(Live):
    arm = "unit"

    def __init__(self, root, basis_root, previous, measured, live):
        super().__init__(root, basis_root, previous, measured)
        self.live = live

    def start(self, seed, dest, receipt):
        plan = super().start(seed, dest, receipt)
        saved = self.live / "red" / dest.name
        fixed.same_inputs(read(saved / "run.json"), receipt)
        self.reference = read(saved / "probe.json")
        for key in ("seed", "basis", "x3", "donor_states", "euler_prefix"):
            if self.reference[key] != self.control[key]:
                raise ValueError("Changed live control")
        self.stats["updates"] = {}
        self.edits["zero"] = {}
        plan["zero"] = plan[self.arm]
        return plan

    def begin(self, name, step, x, sigma):
        if name == "zero":
            # The second arm shares the prefix. Do not run another target query.
            context.Recipient.begin(self, name, step, x, sigma)
            return
        super().begin(name, step, x, sigma)
        if step == 3 and any(
            self.stats[k] != self.reference[k]
            for k in ("live_x3", "fixed_target", "target", "target_command")
        ):
            raise ValueError("Changed live target")

    def after(self, i, img, vec, head, txt, advance):
        if i != transfer.BLOCK or self.step > 3:
            return img
        if self.name == "target" or self.step < 3:
            result = super().after(i, img, vec, head, txt, advance)
            if self.step < 3 and (
                self.edits[self.name][self.step]
                != self.reference["injections"]["live"][str(self.step)]
            ):
                raise ValueError("Changed red edits before gain sweep")
            return result
        if tuple(img.shape) != transfer.SHAPE or img.dtype != torch.bfloat16:
            raise ValueError("Unexpected gain input")
        digest = model.tensor_hash(img)
        if digest != self.reference["injections"]["live"]["3"]["input_sha256"]:
            raise ValueError("Unpaired input to gain sweep")
        if self.name == "unit":
            unit, size, matched = unit_swap(
                img.float().cpu().numpy()[0],
                self.donors[3],
                self.truth,
                self.u,
                self.reference,
            )
            self.stats["matched"] = matched
            self.stats["updates"]["unit"] = dict(gain=1.0, norm=size)
            result = unit.unsqueeze(0).to(img.device)
        elif self.name == "zero":
            self.stats["updates"]["zero"] = dict(gain=0.0, norm=0.0)
            result = img
        else:
            raise ValueError("Unknown gain")
        self.edits[self.name][3] = dict(
            input_sha256=digest, injected_sha256=model.tensor_hash(result)
        )
        print(self.seed, self.name, self.stats["updates"][self.name], flush=True)
        return result


def run(basis_root, previous, measured, live, root, seeds):
    if len({p.resolve() for p in (basis_root, previous, measured, live, root)}) != 5:
        raise ValueError("Use separate experiment roots")
    out = root / "red"
    out.mkdir(parents=True, exist_ok=True)
    probe = Gain(root, basis_root, previous, measured, live)
    model.run(previous / "red", seeds, output=out, probe=probe)
    for seed in seeds:
        case = root / f"seed{seed}"
        case.mkdir()
        transfer.publish_run(
            out / case.name,
            case,
            seed,
            "red",
            injections={"zero": (1, 2), "unit": (1, 2, 3)},
            third_strengths={"zero": 0.0, "unit": 1.0},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("basis_root", "previous", "measured", "live", "root"):
        parser.add_argument(path, type=Path)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=model.SEEDS, default=model.SEEDS
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected distinct seeds")
    run(args.basis_root, args.previous, args.measured, args.live, args.root, args.seeds)
