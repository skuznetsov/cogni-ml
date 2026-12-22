"""Matched donor, caption and duration controls for block 39 motion transfer."""

import argparse
from pathlib import Path

import numpy as np
import torch

import hy_box_marked_transfer as transfer
from hy_box_marked_contrast import paired
from hy_box_marked_doses import FRACTIONS, UPPER_FRACTIONS
from hy_box_marked_replace import replace
from hy_box_marked_transfer import BLOCK, SHAPE, model, read, read_state, write
from hy_box_motion_trace import KEYS, save_state

PREFIX = 3


def matched(path, receipt):
    run = read(path / "run.json")
    if any(receipt[k] != run[k] for k in KEYS):
        raise ValueError(f"Conditioning mismatch in {path}")
    return run["arms"]


class Donor:
    """Verify a fresh prefix against the published eight-step blue rollout."""

    def __init__(self, root):
        self.root = root

    def start(self, seed, dest, receipt):
        blue, _, states, _ = paired(self.root, seed)
        self.dest, self.expected = dest, states["donor"]
        self.steps = matched(blue, receipt)["donor"]["steps"]
        self.states = {}
        return {"donor": transfer.directions(seed)[1]}

    def begin(self, name, step, x, sigma):
        self.step = step

    def before(self, block):
        pass

    def after(self, i, img, vec, head, txt, advance):
        if i == BLOCK:
            digest = save_state(self.dest, self.step, i, img)
            if self.step == 1 and digest != self.expected:
                raise ValueError("First blue block state changed")
            self.states[self.step] = digest
        return img

    def end(self, velocity, digest):
        if (
            self.step not in self.states
            or digest != self.steps[self.step - 1]["sha256"]
        ):
            raise ValueError(f"Blue replay mismatch at step {self.step}")
        if self.step == PREFIX:
            write(self.dest / "states.json", self.states)


def capture(root, out, seeds):
    dest = out / "donor_prefix"
    dest.mkdir()
    model.run(root / "blue", seeds, output=dest, probe=Donor(root), prefix_steps=PREFIX)


INJECTIONS = {
    "same_red": (1,),
    "aligned": (1,),
    "repeat3": tuple(range(1, PREFIX + 1)),
    "caption_only": (),
    "red_target": (),
}


def schedules(seed):
    original, desired = transfer.directions(seed)
    switch = (original,) + (desired,) * 7
    return {
        "same_red": (original,) * 8,
        "aligned": switch,
        "repeat3": (original,) * 8,
        "caption_only": switch,
        "red_target": (desired,) * 8,
    }


def blue_states(prefix, blue, expected):
    original = read(blue / "run.json")
    arm = matched(prefix, original)["donor"]
    hashes = read(prefix / "states.json")
    if (
        arm["prefix_steps"] != PREFIX
        or arm["noise"] != original["noise"]
        or hashes["1"] != expected
        or [s["sha256"] for s in arm["steps"]]
        != [s["sha256"] for s in original["arms"]["donor"]["steps"][:PREFIX]]
    ):
        raise ValueError("Donor prefix does not reproduce the blue trajectory")
    return {i: read_state(prefix, hashes[str(i)], i) for i in range(1, PREFIX + 1)}


class Trials:
    injections = INJECTIONS
    third_strengths = None

    def __init__(self, root, previous, out):
        self.root, self.previous, self.out = root, previous, out

    def start(self, seed, dest, receipt):
        self.dest = dest
        blue, red, a, self.red = paired(self.root, seed)
        baseline = matched(red, receipt)["recipient"]
        old = self.previous / "replacement" / dest.name
        previous = matched(old, receipt)["replace"]
        self.control = read(old / "replace.json")
        self.basis, record = transfer.load_basis(self.root, seed)
        if (
            record["sha256"] != self.control["basis"]
            or self.control["recipient_step"] != baseline["steps"][0]["sha256"]
            or self.control["first_step"] != previous["steps"][0]["sha256"]
        ):
            raise ValueError("Wrong replacement control")
        self.blue = blue_states(self.out / "donor_prefix" / dest.name, blue, a["donor"])
        self.oracle = read_state(red / "oracle", self.red["oracle"])
        return schedules(seed)

    def begin(self, name, step, x, sigma):
        self.name, self.step = name, step
        if step == 1:
            self.edits = {}
        self.seen = False

    def before(self, block):
        pass

    def after(self, i, img, vec, head, txt, advance):
        if i != BLOCK:
            return img
        if self.seen or tuple(img.shape) != SHAPE or img.dtype != torch.bfloat16:
            raise ValueError("Unexpected splice location or state")
        self.seen = True
        if self.step == 1:
            key = "oracle" if self.name == "red_target" else "recipient"
            words = img.cpu().contiguous().view(torch.int16).numpy()
            if model.digest(words.tobytes()) != self.red[key]:
                raise ValueError("Unmatched first-step input")
        if self.step not in self.injections[self.name]:
            return img
        same = self.name == "same_red"
        donor = self.oracle if same else self.blue[self.step]
        live = img.float().cpu().numpy()
        metadata = {}
        strength = 1.0
        if self.third_strengths is not None:
            if self.step == 3:
                strength = self.third_strengths[self.name]
            metadata["strength"] = strength
        if strength == 1.0:
            edited = torch.from_numpy(replace(live, donor, self.basis)).bfloat16()
            residual = (edited.float().numpy() - donor) @ self.basis
        else:
            delta = transfer.subspace(donor - live, self.basis)
            full = torch.from_numpy(live + delta).bfloat16()
            metadata["full_sha256"] = model.tensor_hash(full)
            if metadata["full_sha256"] != self.third_swap:
                raise ValueError("Third injection does not reproduce the full swap")
            metadata["input_sha256"] = model.tensor_hash(img.cpu())
            target = live + np.float32(strength) * delta
            edited = torch.from_numpy(target).bfloat16()
            residual = (edited.float().numpy() - live) @ self.basis
            residual -= np.float32(strength) * ((donor - live) @ self.basis)
        digest = model.tensor_hash(edited)
        if not same and self.step == 1 and digest != self.control["injected_sha256"]:
            raise ValueError("First swap differs from the previous replacement")
        norm = np.linalg.norm((donor - live) @ self.basis) * strength
        error = float(np.linalg.norm(residual) / norm) if norm > 0 else float("inf")
        if not np.isfinite(error) or error > 0.05:
            raise ValueError("Donor coefficients were not transferred")
        self.edits[self.step] = dict(
            donor="red_target" if same else "donor",
            injected_sha256=digest,
            relative_coordinate_error=error,
            **metadata,
        )
        return edited.to(img.device)

    def end(self, velocity, digest):
        if not self.seen:
            raise ValueError("Missing block 39")
        if self.step == 1:
            expected = {
                "aligned": "first_step",
                "repeat3": "first_step",
                "caption_only": "recipient_step",
            }.get(self.name)
            if expected and digest != self.control[expected]:
                raise ValueError("First Euler latent differs from the paired control")
        if self.step == 8:
            if tuple(self.edits) != self.injections[self.name]:
                raise ValueError("Wrong injection schedule")
            write(
                self.dest / f"{self.name}.json",
                dict(basis=self.control["basis"], injections=self.edits),
            )


class Timing(Trials):
    """Keep the first swap and the entire text schedule fixed. Vary only the second swap."""

    injections = {"step12": (1, 2), "step13": (1, 3)}

    def start(self, seed, dest, receipt):
        commands = super().start(seed, dest, receipt)["repeat3"]
        old = self.previous / "replacement" / dest.name
        one = matched(old, receipt)["replace"]
        previous = self.out / "trials" / dest.name
        three = matched(previous, receipt)["repeat3"]
        record = read(previous / "repeat3.json")
        edits = record["injections"]
        if (
            record["basis"] != self.control["basis"]
            or tuple(three["commands"]) != commands
            or set(edits) != {"1", "2", "3"}
            or any(e["donor"] != "donor" for e in edits.values())
            or edits["1"]["injected_sha256"] != self.control["injected_sha256"]
            or three["steps"][0]["sha256"] != self.control["first_step"]
        ):
            raise ValueError("Wrong three-swap control")
        self.second_swap = edits["2"]["injected_sha256"]
        self.third_swap = edits["3"]["injected_sha256"]
        self.second = {
            "step12": three["steps"][1]["sha256"],
            "step13": one["steps"][1]["sha256"],
        }
        return dict.fromkeys(self.injections, commands)

    def end(self, velocity, digest):
        super().end(velocity, digest)
        if self.step == 1 and digest != self.control["first_step"]:
            raise ValueError("First Euler prefix mismatch")
        if self.step == 2:
            if digest != self.second[self.name]:
                raise ValueError("Second Euler prefix mismatch")
            if (
                2 in self.injections[self.name]
                and self.edits[2]["injected_sha256"] != self.second_swap
            ):
                raise ValueError("Second injection differs from the three-swap control")


class Fraction(Timing):
    """Vary only the third projected update between two replayed endpoints."""

    third_strengths = FRACTIONS
    injections = dict.fromkeys(third_strengths, (1, 2, 3))

    def __init__(self, root, previous, out, timing=None):
        super().__init__(root, previous, out)
        self.timing = timing

    def start(self, seed, dest, receipt):
        plan = super().start(seed, dest, receipt)
        path = self.timing / "trials" / dest.name
        zero = matched(path, receipt)["step12"]
        record = read(path / "step12.json")
        edits = record["injections"]
        if (
            record["basis"] != self.control["basis"]
            or any(tuple(zero["commands"]) != commands for commands in plan.values())
            or set(edits) != {"1", "2"}
            or any(e["donor"] != "donor" for e in edits.values())
            or edits["1"]["injected_sha256"] != self.control["injected_sha256"]
            or edits["2"]["injected_sha256"] != self.second_swap
            or zero["steps"][0]["sha256"] != self.control["first_step"]
            or zero["steps"][1]["sha256"] != self.second["step12"]
        ):
            raise ValueError("Wrong two-swap control")
        self.second = dict.fromkeys(plan, self.second["step12"])
        return plan


class UpperFraction(Fraction):
    """Subdivide the interval between an intact 75% edit and the full swap."""

    third_strengths = UPPER_FRACTIONS
    injections = dict.fromkeys(third_strengths, (1, 2, 3))


def run(
    root,
    previous,
    out,
    seeds,
    *,
    timing_reference=None,
    fraction_reference=None,
    upper_reference=None,
):
    for key in ("reference", "left", "right", "head"):
        path = f"{key}.text.npy"
        if (root / "red" / path).read_bytes() != (root / "blue" / path).read_bytes():
            raise ValueError("Unmatched text conditions")
    for color in ("red", "blue"):
        (out / color).symlink_to(root / color, target_is_directory=True)
    results = out / "trials"
    results.mkdir()
    if fraction_reference is not None:
        cls = UpperFraction if upper_reference is not None else Fraction
        probe = cls(root, previous, timing_reference, fraction_reference)
    elif timing_reference is not None:
        probe = Timing(root, previous, timing_reference)
    else:
        probe = Trials(root, previous, out)
    model.run(root / "red", seeds, output=results, probe=probe)
    for seed in seeds:
        case = out / f"seed{seed}"
        case.mkdir()
        for op in ("recipient", "donor", "replace"):
            source = previous if op == "replace" else root
            (case / op).symlink_to(source / case.name / op, target_is_directory=True)
        if timing_reference is not None:
            (case / "repeat3").symlink_to(
                timing_reference / case.name / "repeat3", target_is_directory=True
            )
        if fraction_reference is not None:
            (case / "step12").symlink_to(
                fraction_reference / case.name / "step12", target_is_directory=True
            )
        if upper_reference is not None:
            (case / "frac75").symlink_to(
                upper_reference / case.name / "frac75", target_is_directory=True
            )
        transfer.publish_run(
            results / case.name,
            case,
            seed,
            "red",
            injections=probe.injections,
            third_strengths=probe.third_strengths,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--phase", choices=("capture", "trials", "timing", "fraction"), required=True
    )
    parser.add_argument(
        "--timing-reference", type=Path, help="Prior donor prefix and three-swap run"
    )
    parser.add_argument(
        "--fraction-reference",
        type=Path,
        help="Prior timing run with the two-swap control",
    )
    parser.add_argument(
        "--upper-reference",
        type=Path,
        help="Use the previous 75%% run as control and test 13, 14 and 15 sixteenths",
    )
    parser.add_argument(
        "--seeds", type=int, choices=model.SEEDS, nargs="+", default=model.SEEDS
    )
    args = parser.parse_args()
    if (args.phase in ("timing", "fraction")) != (args.timing_reference is not None):
        parser.error("Provide --timing-reference exactly for timing and fraction")
    if (args.phase == "fraction") != (args.fraction_reference is not None):
        parser.error("Provide --fraction-reference exactly for the fraction phase")
    if args.upper_reference is not None and args.phase != "fraction":
        parser.error("--upper-reference requires the fraction phase")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Expected distinct seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.baseline.resolve(strict=True)
    out = args.output.resolve()
    if args.phase == "capture":
        capture(root, out, args.seeds)
    else:
        prior = args.timing_reference
        run(
            root,
            args.previous.resolve(strict=True),
            out,
            args.seeds,
            timing_reference=prior.resolve(strict=True) if prior else None,
            fraction_reference=(
                args.fraction_reference.resolve(strict=True)
                if args.fraction_reference
                else None
            ),
            upper_reference=(
                args.upper_reference.resolve(strict=True)
                if args.upper_reference
                else None
            ),
        )
