"""Shifted HyNomas block-39 rollouts with a norm-matched learned inversion."""

import argparse
from pathlib import Path

import numpy as np
import torch

import hy_box_context_net as net
import hy_box_marked_transfer as transfer
from hy_box_marked_reject import STRENGTH
from hy_box_marked_transfer import BLOCK, SHAPE, model, read, write
from hy_box_motion_trace import save_state

ARMS = ("plain", "context")
TOLERANCE = 1e-4


def norm(x):
    return transfer.energy(x) ** 0.5


def scaled_swap(live, donor, u, prediction):
    """Match the realized BF16 norm to the unfiltered 7/8 intervention."""
    if live.shape != donor.shape or live.shape[-1] != u.shape[0]:
        raise ValueError("Mismatched token layout")
    raw = (donor - live) @ u
    if prediction.shape != raw.shape or not np.isfinite(prediction).all():
        raise ValueError("Bad predicted appearance contrast")
    initial = np.float32(STRENGTH) * (raw @ u.T)
    direction = (raw - prediction) @ u.T
    control = torch.from_numpy(live + initial).bfloat16()
    delta = control.float().numpy() - live
    target = norm(delta)
    direct, clean = norm(initial), norm(direction)
    if not all(0 < x < np.inf for x in (direct, clean, target)):
        raise ValueError("Degenerate update")
    gain = direct / clean
    for _ in range(5):
        proposed = np.float32(gain) * direction
        edited = torch.from_numpy(live + proposed).bfloat16()
        change = edited.float().numpy() - live
        actual = norm(change)
        if not 0 < actual < np.inf:
            raise ValueError("Degenerate rounded update")
        if abs(actual / target - 1) <= TOLERANCE:
            break
        gain *= target / actual
    else:
        raise ValueError("Cannot match realized BF16 norm")
    stats = dict(
        plain_norm=target,
        context_norm=actual,
        relative_gap=abs(actual / target - 1),
        gain=gain,
        fp32_gap=abs(norm(proposed) / direct - 1),
        relative_change=norm(change - delta) / target,
        cosine=float((change * delta).sum(dtype=np.float64) / (actual * target)),
        control_sha256=model.tensor_hash(control),
    )
    return edited, stats


def diagnose(donor, anchor, truth, predictions, u):
    """Only after both rollouts, ask for the target red caption at fixed x3."""
    contrast = donor - truth
    desired = truth @ u - anchor
    reference = donor @ u - truth @ u
    if min(norm(desired), norm(reference)) <= 0:
        raise ValueError("Empty diagnostic signal")
    # Copying the anchor can suppress the mark at the price of removing the
    # entire desired command. Include it as a control for feature accuracy.
    controls = {"zero": np.zeros_like(reference), "copy_anchor": donor @ u - anchor}
    results = {}
    for name, pred in {**controls, **predictions}.items():
        full_error = norm(contrast - pred @ u.T)
        command = controls["copy_anchor"] - pred
        results[name] = dict(
            **net.metrics(pred, reference),
            full_fraction_saved=1 - (full_error / norm(contrast)) ** 2,
            relative_command_error=norm(pred - reference) / norm(desired),
            command_gain=float(
                (command * desired).sum(dtype=np.float64) / norm(desired) ** 2
            ),
        )
    return results


class Donor:
    """Record the first three post-block states and the input to step three."""

    def start(self, seed, dest, receipt):
        self.dest, self.states = dest, {}
        self.command = transfer.directions(seed)[1]
        return {"donor": self.command}

    def before(self, block):
        pass

    def begin(self, name, step, x, sigma):
        self.step = step
        if step == 3:
            if model.tensor_hash(x) != self.digest:
                raise ValueError("Wrong donor x3")
            np.save(self.dest / "x3.npy", x.float().cpu().numpy(), allow_pickle=False)

    def after(self, i, img, vec, head, txt, advance):
        if i == BLOCK and self.step <= 3:
            self.states[self.step] = save_state(self.dest, self.step, i, img)
        return img

    def end(self, velocity, digest):
        self.digest = digest
        if self.step == 3:
            write(
                self.dest / "states.json",
                dict(command=self.command, states=self.states),
            )


class Recipient:
    def __init__(self, root, basis_root):
        self.root, self.basis_root = root, basis_root

    def start(self, seed, dest, receipt):
        self.dest, self.seed = dest, seed
        self.original, self.desired = transfer.directions(seed)
        source = self.root / "blue" / dest.name
        run = read(source / "run.json")
        transfer.match(run, receipt)
        meta = read(source / "states.json")
        arm = run["arms"]["donor"]
        self.sigma = receipt["sigmas"][2]
        if (
            meta["command"] != self.desired
            or self.sigma != 0.9375
            or len(arm["steps"]) != 8
            or arm["noise"] != receipt["noise"]
        ):
            raise ValueError("Incompatible donor schedule")
        self.u, record = transfer.load_basis(self.basis_root, seed)
        self.predictors = {
            name: net.load_predictor(self.root / "nets", seed, self.u, kind=name)
            for name in ("context", "pointwise")
        }
        self.load_states(source, meta, arm, record, ARMS)
        return dict.fromkeys(ARMS, (self.original,) * 8)

    def load_states(self, source, meta, arm, record, arms):
        self.donors = {
            s: transfer.read_state(source, meta["states"][str(s)], s)[0]
            for s in range(1, 4)
        }
        x = np.load(source / "x3.npy", allow_pickle=False)
        if (
            x.shape != (*SHAPE[:2], 32)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or model.digest(x.tobytes()) != arm["steps"][1]["sha256"]
        ):
            raise ValueError("Unmatched donor latent")
        self.x3 = torch.from_numpy(x).to(model.DEVICE, model.DTYPE)
        self.x_hash = arm["steps"][1]["sha256"]
        self.prefix, self.edits = {}, {k: {} for k in arms}
        self.stats = dict(
            seed=self.seed,
            basis=record["sha256"],
            x3=self.x_hash,
            donor_states=meta["states"],
            injections=self.edits,
        )

    def prepare(self, forward, captions, initial):
        self.name, self.step = "anchor", 3
        forward(self.x3, captions[self.original], self.sigma, False)
        self.check_input()
        self.prediction = self.predictors["context"](
            self.donors[3] @ self.u, self.anchor
        )

    def check_input(self):
        if model.tensor_hash(self.x3) != self.x_hash:
            raise ValueError("The diagnostic input changed")

    def before(self, block):
        pass

    def begin(self, name, step, x, sigma):
        self.name, self.step = name, step
        if step == 3 and (
            sigma != self.sigma or model.tensor_hash(x) != self.prefix[2]
        ):
            raise ValueError("Divergent red x3")

    def after(self, i, img, vec, head, txt, advance):
        if i != BLOCK or self.step > 3:
            return img
        if tuple(img.shape) != SHAPE or img.dtype != torch.bfloat16:
            raise ValueError("Unexpected visual tokens")
        live = img.float().cpu().numpy()[0]
        if self.name in ("anchor", "target"):
            self.stats[self.name] = model.digest(live.tobytes())
            if self.name == "anchor":
                self.anchor = live @ self.u
            else:
                self.truth = live
            return img
        step = self.step
        donor = self.donors[step]
        entry = dict(input_sha256=model.digest(live.tobytes()))
        if step == 3 and self.name == "context":
            edited, equal = scaled_swap(live, donor, self.u, self.prediction)
            plain = self.edits["plain"][3]
            if (
                entry["input_sha256"] != plain["input_sha256"]
                or equal["control_sha256"] != plain["injected_sha256"]
            ):
                raise ValueError("Plain intervention did not replay")
            self.stats["norm_match"] = equal
        else:
            strength = np.float32(STRENGTH if step == 3 else 1)
            change = transfer.subspace(donor - live, self.u)
            edited = torch.from_numpy(live + strength * change).bfloat16()
        entry["injected_sha256"] = model.tensor_hash(edited)
        if step < 3 and self.name == "context" and entry != self.edits["plain"][step]:
            raise ValueError("Mismatched intervention prefix")
        self.edits[self.name][step] = entry
        return edited.unsqueeze(0).to(img.device)

    def end(self, velocity, digest):
        if self.step < 3:
            if self.prefix.setdefault(self.step, digest) != digest:
                raise ValueError("Divergent red Euler prefix")
        if self.step == 8 and tuple(self.edits[self.name]) != (1, 2, 3):
            raise ValueError("Missing intervention")

    def after_arms(self, query):
        self.name, self.step = "target", 3
        query(self.x3, self.desired, self.sigma)
        self.check_input()
        predictions = dict(
            context=self.prediction,
            pointwise=self.predictors["pointwise"](
                self.donors[3] @ self.u, self.anchor
            ),
        )
        self.stats["shifted"] = diagnose(
            self.donors[3], self.anchor, self.truth, predictions, self.u
        )
        self.stats["euler_prefix"] = self.prefix
        write(self.dest / "probe.json", self.stats)
        print(self.seed, self.stats["norm_match"], self.stats["shifted"], flush=True)


def run(basis_root, root, seeds, color):
    for c in ("red", "blue"):
        for key in ("reference", "left", "right", "head"):
            filename = f"{key}.text.npy"
            if (root / c / filename).read_bytes() != (
                basis_root / "blue" / filename
            ).read_bytes():
                raise ValueError("Text conditioning changed")
        if (
            read(root / c / "reference.json")["image_sha256"]
            == read(basis_root / c / "reference.json")["image_sha256"]
        ):
            raise ValueError("Expected a shifted fixture")
    probe = Donor() if color == "blue" else Recipient(root, basis_root)
    model.run(root / color, seeds, probe=probe)
    for seed in seeds:
        case = root / f"seed{seed}"
        case.mkdir(exist_ok=True)
        options = (
            {}
            if color == "blue"
            else dict(
                injections=dict.fromkeys(ARMS, (1, 2, 3)),
                third_strengths=dict.fromkeys(ARMS, STRENGTH),
            )
        )
        transfer.publish_run(root / color / case.name, case, seed, color, **options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basis_root", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--color", choices=("blue", "red"), required=True)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=model.SEEDS, default=model.SEEDS
    )
    args = parser.parse_args()
    run(args.basis_root, args.root, args.seeds, args.color)
