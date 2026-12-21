"""Counterfactual image-stream splices in a fixed-photo HyNomas continuation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import hy_box_i2v as model
from hy_box_motion_trace import CUTS, baseline

CUT = 31
SWEEP = (0, *CUTS, 53)
PLAN = {
    9017: {"flip": "left", "half_time": "right"},
    35161: {"contrast": "right"},
    52489: {"late_contrast": "right"},
}


def patch(name, recipient, opposite, donor=None, frames=30):
    """Replace only the signed paired contrast about the recipient midpoint."""
    if recipient.shape != opposite.shape or recipient.shape[1] % frames:
        raise ValueError("Incompatible image sequences")
    if name == "flip":
        return opposite
    original = recipient.float() - opposite.float()
    if name == "half_time":
        # Linear interpolation at t/2, keeping the recipient midpoint at t.
        delta = original.unflatten(1, (frames, -1))
        target = torch.stack(
            [(delta[:, t // 2] + delta[:, (t + 1) // 2]) * 0.5 for t in range(frames)],
            dim=1,
        ).flatten(1, 2)
    elif name in ("contrast", "late_contrast"):
        if donor is None or donor.shape != original.shape:
            raise ValueError("Need a paired donor contrast")
        target = donor.float()
    else:
        raise ValueError(name)
    result = (recipient.float() + 0.5 * (target - original)).to(recipient.dtype)
    if name == "late_contrast":
        n = (frames * 2 // 3) * (recipient.shape[1] // frames)
        result[:, :n] = recipient[:, :n]
    return result


def projection(a, b, hybrid):
    d, h = (np.asarray(t, dtype=np.float64) - a for t in (b, hybrid))
    norm = np.linalg.norm(d)
    if norm == 0 or not np.isfinite(d).all() or not np.isfinite(h).all():
        raise ValueError("Degenerate direction contrast")
    score = (h * d).sum() / (norm * norm)
    return dict(
        projection=float(score),
        off_axis=float(np.linalg.norm(h - score * d) / norm),
        distance_to_donor=float(np.linalg.norm(h - d) / norm),
    )


def suffix(index, img, txt, advance):
    for j in range(index + 1, 54):
        img, txt = advance(j, img, txt)
    return img


class Transfer:
    def __init__(self, root, traces, flip_block=None):
        self.root, self.traces = root, traces
        self.flip_block = flip_block
        self.records = {}

    def start(self, seed, dest, receipt):
        self.seed, self.dest = seed, dest
        ref = baseline(self.root, receipt)
        for src in {seed, 9017}:
            path = self.traces / f"seed{src}"
            checked = baseline(self.root, json.loads((path / "run.json").read_text()))
            for key in ("source", "changed_token", "sigmas", "torch"):
                if ref[key] != checked[key]:
                    raise ValueError(f"Different donor settings: {key}")
            for arm in ("left", "right"):
                with np.load(path / arm / "step1.npz") as f:
                    if str(f["sha256"]) != checked["arms"][arm]["steps"][0]["sha256"]:
                        raise ValueError("Trace does not match reference run")
                    self.records[src, arm] = (
                        json.loads(str(f["states"])),
                        f["clean"][-1, 1].copy(),
                    )
        return PLAN[seed] if self.flip_block is None else {"flip": "left"}

    def state(self, seed, arm, index, like):
        path = self.traces / f"seed{seed}" / arm / f"s1-b{index:02d}.npy"
        words = np.load(path, allow_pickle=False)
        if (
            words.dtype != np.int16
            or words.shape != tuple(like.shape)
            or model.digest(words.tobytes()) != self.records[seed, arm][0][str(index)]
        ):
            raise ValueError(f"Bad BF16 state at {path}")
        return torch.from_numpy(words).view(torch.bfloat16).to(like.device)

    def begin(self, name, step, x, sigma):
        self.name, self.step = name, step
        self.x, self.sigma = x.float(), sigma
        if step == 1:
            self.arm = PLAN[self.seed][name]
            self.other = "right" if self.arm == "left" else "left"
            self.estimates = []
            self.sweep = []
            self.hybrids = []
            self.patched = None

    def before(self, block):
        pass

    def after(self, i, img, vec, head, txt, advance):
        if self.step != 1:
            return img
        if self.flip_block is not None:
            if i != self.flip_block:
                return img
            if not torch.equal(img, self.state(self.seed, self.arm, i, img)):
                raise ValueError("Recipient diverged before confirmation splice")
            return self.state(self.seed, self.other, i, img)
        if i not in SWEEP:
            return img
        if self.name == "half_time" and i != CUT:
            return img
        if not torch.equal(img, self.state(self.seed, self.arm, i, img)):
            raise ValueError("Recipient diverged before intervention")
        other = self.state(self.seed, self.other, i, img)
        if self.name == "half_time":
            return patch(self.name, img, other)

        # Leave the running recipient untouched until all counterfactual
        # suffixes have been evaluated on its original per-cut text state.
        def clean(h):
            return (
                (self.x - self.sigma * head(h, vec).float())
                .reshape(model.SHAPE)
                .cpu()
                .numpy()
            )

        a, b = [self.records[self.seed, arm][1] for arm in (self.arm, self.other)]
        swapped = suffix(i, other, txt, advance)
        hybrid = clean(swapped)
        self.hybrids.append(hybrid)
        self.sweep.append(dict(block=i, **projection(a, b, hybrid)))
        print(self.seed, self.name, self.sweep[-1], flush=True)
        if i == CUT:
            if not np.array_equal(clean(suffix(i, img, txt, advance)), a):
                raise ValueError("Null suffix mismatch")
            if self.name == "flip":
                self.patched = swapped
            else:
                donor = (
                    self.state(9017, "right", i, img).float()
                    - self.state(9017, "left", i, img).float()
                )
                edited = patch(self.name, img, other, donor)
                self.patched = suffix(i, edited, txt, advance)
        if i == 53:
            if (
                not np.array_equal(clean(img), a)
                or not np.array_equal(hybrid, b)
                or self.patched is None
            ):
                raise ValueError("Unpatched or fully swapped endpoint mismatch")
            np.savez(
                self.dest / "sweep.npz", blocks=SWEEP, clean=np.stack(self.hybrids)
            )
            (self.dest / "sweep.json").write_text(
                json.dumps(
                    dict(recipient=self.arm, donor=self.other, results=self.sweep),
                    indent=2,
                )
                + "\n"
            )
            return self.patched
        return img

    def end(self, velocity, digest):
        estimate = (self.x - self.sigma * velocity).reshape(model.SHAPE).cpu().numpy()
        if not np.isfinite(estimate).all():
            raise ValueError("Nonfinite velocity")
        self.estimates.append(estimate)
        if self.step == 8:
            np.savez(
                self.dest / f"{self.name}-steps.npz",
                clean=np.stack(self.estimates),
                sha256=digest,
            )


def publish(dest, seed, flip_block=None):
    run = json.loads((dest / "run.json").read_text())
    for name, record in run["arms"].items():
        arm = PLAN[seed][name]
        source = dest / (name + ".npy")
        if (
            model.digest(np.load(source).tobytes()) != record["steps"][-1]["sha256"]
            or record["sha256"] != record["steps"][-1]["sha256"]
        ):
            raise ValueError("Final transfer hash mismatch")
        folder = dest / name
        folder.mkdir()
        (folder / "sample.npy").hardlink_to(source)
        case = dict(
            seed=seed,
            arm=arm,
            expected_direction="right",
            operation=name if flip_block is None else f"flip_b{flip_block}",
            block=CUT if flip_block is None else flip_block,
            step=1,
            donor_seed=9017,
            sha256=record["sha256"],
            **{k: run[k] for k in ("source", "noise", "history")},
        )
        (folder / "case.json").write_text(json.dumps(case, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("output", type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--seeds", type=int, nargs="+", choices=PLAN)
    selection.add_argument(
        "--flip-block",
        type=int,
        choices=range(54),
        help="Repeat the 9017 left-to-right splice alone at this block",
    )
    args = p.parse_args()
    seeds = (9017,) if args.flip_block is not None else (args.seeds or model.SEEDS)
    args.output.mkdir(parents=True, exist_ok=True)
    model.run(
        args.baseline,
        seeds,
        output=args.output,
        probe=Transfer(args.baseline, args.traces, args.flip_block),
    )
    for seed in seeds:
        publish(args.output / f"seed{seed}", seed, args.flip_block)
