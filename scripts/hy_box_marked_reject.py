"""Reject photo-dependent coordinates from the third block-39 motion swap."""

import argparse
from pathlib import Path

import numpy as np
import torch

import hy_box_marked_transfer as transfer
from hy_box_marked_contrast import gram, paired
from hy_box_marked_transfer import BLOCK, RANK, SHAPE, model, read, write
from hy_box_marked_trials import Fraction, matched

DROP = 8
STRENGTH = 7 / 8
FACTORS = ("paint", "print", "command")


def contrasts(states, basis):
    """Pair both paints within each print and both prints within each paint."""

    def g(a, b):
        return gram(((states[a] - states[b]) @ basis).astype(np.float64))

    return np.stack(
        [
            g("blue-ring", "red-ring") + g("blue-plus", "red-plus"),
            g("blue-ring", "blue-plus") + g("red-ring", "red-plus"),
            g("blue-ring", "opposite"),
        ]
    )


def normalized(grams):
    traces = np.trace(grams, axis1=1, axis2=2)
    if not np.isfinite(grams).all() or not np.all(traces > 0):
        raise ValueError("Missing appearance or command contrast")
    return grams / traces[:, None, None]


def rejection_basis(folds, held_out, rank=DROP):
    """Spend a fixed rank budget on appearance, penalizing lost direction signal."""
    scores = []
    for seed in transfer.split(held_out):
        paint, mark, command = normalized(folds[seed])
        scores.append((paint + mark) / 2 - command)
    values, vectors = np.linalg.eigh(sum(scores))
    if not 0 < rank < len(values) or values[-rank] < 1e-10:
        raise ValueError("Insufficient positive appearance directions")
    return np.ascontiguousarray(vectors[:, -rank:], dtype=np.float32)


def removed_fractions(grams, q):
    return {
        k: float(np.trace(q.T @ g @ q))
        for k, g in zip(FACTORS, normalized(grams), strict=True)
    }


def remove(coords, q):
    return coords - (coords @ q) @ q.T


def filtered_swap(live, donor, u, q):
    """Only filter the donor change. Keep the recipient's own features."""
    raw = (donor - live) @ u
    clean = remove(raw, q)
    total, retained = transfer.energy(raw), transfer.energy(clean)
    if not 0 < retained < total:
        raise ValueError("Degenerate rejection")
    target = np.float32(STRENGTH) * clean
    edited = torch.from_numpy(live + target @ u.T).bfloat16()
    measured = (edited.float().numpy() - live) @ u
    error = (transfer.energy(measured - target) / transfer.energy(target)) ** 0.5
    if not np.isfinite(error) or error > 0.05:
        raise ValueError("Rejection changed the requested coordinates")
    return edited, dict(
        relative_coordinate_error=error,
        retained_energy=retained / total,
        rejected_axis_leakage=(transfer.energy(measured @ q) / transfer.energy(target))
        ** 0.5,
    )


class Factorial:
    """Replay the blue prefix and vary T0 only after sampling has finished."""

    def __init__(self, root, prefix, fixtures, save_tokens=False):
        self.root, self.prefix = root, prefix
        self.save_tokens = save_tokens
        self.references = {}
        for label, folder in {
            "red-plus": root / "red",
            "blue-ring": root / "blue",
            "red-ring": fixtures / "red-ring",
            "blue-plus": fixtures / "blue-plus",
        }.items():
            for name in ("reference", "left", "right", "head"):
                file = f"{name}.text.npy"
                if (root / "blue" / file).read_bytes() != (folder / file).read_bytes():
                    raise ValueError("Unmatched captions")
            self.references[label] = model.inputs(folder)[0]
        self.sources = {k: model.tensor_hash(v) for k, v in self.references.items()}
        if len(set(self.sources.values())) != 4:
            raise ValueError("Four distinct input fixtures required")

    def start(self, seed, dest, receipt):
        self.seed, self.dest, self.receipt = seed, dest, receipt
        blue, _, _, _ = paired(self.root, seed)
        self.steps = matched(blue, receipt)["donor"]["steps"]
        self.expected = read(self.prefix / "donor_prefix" / dest.name / "states.json")
        self.original, self.desired = transfer.directions(seed)
        self.samples = {}
        self.history = {"blue-ring": receipt["history"]}
        self.label = "blue-ring"
        return {"donor": self.desired}

    def begin(self, name, step, x, sigma):
        self.step = step
        if step == 3:
            if model.tensor_hash(x) != self.steps[1]["sha256"]:
                raise ValueError("Unmatched third-step latent")
            self.x, self.sigma = x.clone(), sigma

    def before(self, block):
        pass

    def after(self, i, img, vec, head, txt, advance):
        if i != BLOCK:
            return img
        if tuple(img.shape) != SHAPE or img.dtype != torch.bfloat16:
            raise ValueError("Unexpected block-39 state")
        if self.label == "blue-ring":
            words = img.cpu().contiguous().view(torch.int16).numpy()
            if model.digest(words.tobytes()) != self.expected[str(self.step)]:
                raise ValueError("Changed donor state")
        if self.step == 3:
            if self.label in self.samples:
                raise ValueError("Duplicate third-step sample")
            self.samples[self.label] = img.float().cpu().numpy()
        return img

    def end(self, velocity, digest):
        if digest != self.steps[self.step - 1]["sha256"]:
            raise ValueError("Blue prefix failed replay")

    def after_arms(self, query):
        # First change only the caption. Rebuild T0 per alternate photo,
        # keeping x3 fixed. For the SVD probe query both captions per T0.
        self.label = "opposite"
        query(self.x, self.original, self.sigma)
        for label in ("red-plus", "red-ring", "blue-plus"):
            self.label = label
            history, noise = model.noise_pair(self.seed, self.references[label])
            if model.tensor_hash(noise) != self.receipt["noise"]:
                raise ValueError("Changed noise bank")
            self.history[label] = model.tensor_hash(history)
            query(self.x, self.desired, self.sigma, history)
            if self.save_tokens:
                self.label = f"{label}-flip"
                query(self.x, self.original, self.sigma)
            if model.tensor_hash(self.x) != self.steps[1]["sha256"]:
                raise ValueError("Third-step query modified the fixed input")
            print(self.seed, label, "fixed T1", flush=True)
        if len(set(self.history.values())) != 4:
            raise ValueError("Expected different photo histories")
        # Optional short-lived BF16 tokens for the spectral and inverse probes.
        # The filtered edit needs only the much smaller Gram matrices below.
        if self.save_tokens:
            tokens = self.dest / "tokens"
            tokens.mkdir()
            for key, array in self.samples.items():
                words = torch.from_numpy(array).bfloat16().view(torch.int16).numpy()
                np.save(tokens / f"{key}.npy", words, allow_pickle=False)
        # Project each training contrast into the evaluation seed's U.
        folds = {}
        for test in model.SEEDS:
            u, record = transfer.load_basis(self.root, test)
            g = contrasts(self.samples, u)
            normalized(g)
            np.save(self.dest / f"grams-{test}.npy", g, allow_pickle=False)
            folds[test] = dict(basis=record["sha256"], grams=model.digest(g.tobytes()))
        write(
            self.dest / "factors.json",
            dict(
                seed=self.seed,
                block=BLOCK,
                step=3,
                sigma=self.sigma,
                command=self.desired,
                x_sha256=model.tensor_hash(self.x),
                sources=self.sources,
                history=self.history,
                states={k: model.digest(v.tobytes()) for k, v in self.samples.items()},
                folds=folds,
            ),
        )
        self.samples.clear()


def fit(root, captures, seed, basis_hash):
    folds, provenance = {}, {}
    for s in model.SEEDS:
        folder = captures / f"seed{s}"
        info = read(folder / "factors.json")
        blue = read(root / "blue" / folder.name / "run.json")
        red = read(root / "red" / folder.name / "run.json")
        expected = [x["sha256"] for x in blue["arms"]["donor"]["steps"][:3]]
        actual = [x["sha256"] for x in matched(folder, blue)["donor"]["steps"]]
        record = info["folds"][str(seed)]
        g = np.load(folder / f"grams-{seed}.npy", allow_pickle=False)
        if (
            info["seed"] != s
            or info["block"] != BLOCK
            or info["step"] != 3
            or info["sigma"] != blue["sigmas"][2]
            or info["command"] != transfer.directions(s)[1]
            or actual != expected
            or info["x_sha256"] != expected[1]
            or info["history"]["red-plus"] != red["history"]
            or info["history"]["blue-ring"] != blue["history"]
            or record["basis"] != basis_hash
            or g.shape != (3, RANK, RANK)
            or model.digest(g.tobytes()) != record["grams"]
        ):
            raise ValueError("Invalid fixed-latent comparison")
        folds[s], provenance[s] = g, record["grams"]
    q = rejection_basis(folds, seed)
    return q, dict(
        rank=DROP,
        sha256=model.digest(q.tobytes()),
        training={s: provenance[s] for s in transfer.split(seed)},
        held_out=seed,
        removed=removed_fractions(folds[seed], q),
    )


def origin(reference, op):
    folders = {
        (reference / f"seed{s}" / op).resolve(strict=True).parent.parent
        for s in model.SEEDS
    }
    if len(folders) != 1:
        raise ValueError(f"Inconsistent control roots for {op}")
    return folders.pop()


class Reject(Fraction):
    third_strengths = {"reject": STRENGTH}
    injections = {"reject": (1, 2, 3)}

    def __init__(self, root, reference, captures):
        super().__init__(
            root,
            origin(reference, "replace"),
            origin(reference, "repeat3"),
            origin(reference, "step12"),
        )
        self.reference, self.captures = reference, captures

    def start(self, seed, dest, receipt):
        plan = super().start(seed, dest, receipt)
        previous = self.reference / "trials" / dest.name
        ctrl = matched(previous, receipt)["frac8750"]
        meta = read(previous / "frac8750.json")
        self.third = meta["injections"]["3"]
        if (
            meta["basis"] != self.control["basis"]
            or self.third["strength"] != STRENGTH
            or tuple(ctrl["commands"]) != plan["reject"]
            or ctrl["steps"][1]["sha256"] != self.second["reject"]
        ):
            raise ValueError("Mismatched unfiltered control")
        self.q, self.info = fit(self.root, self.captures, seed, meta["basis"])
        np.save(dest / "rejected_axes.npy", self.q, allow_pickle=False)
        return plan

    def after(self, i, img, vec, head, txt, advance):
        original = super().after(i, img, vec, head, txt, advance)
        if i != BLOCK or self.step != 3:
            return original
        entry = self.edits[3]
        for key in ("input_sha256", "injected_sha256", "full_sha256"):
            if entry[key] != self.third[key]:
                raise ValueError(f"Unfiltered replay mismatch at {key}")
        edited, diagnostics = filtered_swap(
            img.float().cpu().numpy(), self.blue[3], self.basis, self.q
        )
        entry["unfiltered_sha256"] = entry["injected_sha256"]
        entry["injected_sha256"] = model.tensor_hash(edited)
        entry["relative_coordinate_error"] = diagnostics.pop(
            "relative_coordinate_error"
        )
        entry["rejection"] = {**self.info, **diagnostics}
        print(self.info["held_out"], entry["rejection"], flush=True)
        return edited.to(img.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Original red and blue run")
    parser.add_argument("reference", type=Path, help="Upper fraction experiment")
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", required=True, choices=("capture", "edit"))
    parser.add_argument(
        "--save-tokens",
        action="store_true",
        help="Retain BF16 states for SVD during capture",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=model.SEEDS, default=model.SEEDS
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    root, reference, out = (
        args.root.resolve(),
        args.reference.resolve(),
        args.output.resolve(),
    )
    captures = out / "capture"
    if args.phase == "capture":
        captures.mkdir(exist_ok=True)
        probe = Factorial(
            root, origin(reference, "repeat3"), out / "fixtures", args.save_tokens
        )
        model.run(
            root / "blue", args.seeds, output=captures, probe=probe, prefix_steps=3
        )
        return
    for color in ("red", "blue"):
        link = out / color
        if not link.exists():
            link.symlink_to(root / color, target_is_directory=True)
        if link.resolve() != root / color:
            raise ValueError("Unexpected output reference")
    results = out / "trials"
    results.mkdir(exist_ok=True)
    probe = Reject(root, reference, captures)
    model.run(root / "red", args.seeds, output=results, probe=probe)
    for seed in args.seeds:
        case = out / f"seed{seed}"
        case.mkdir()
        for op in ("recipient", "donor", "replace", "step12", "frac8750"):
            (case / op).symlink_to(
                (reference / case.name / op).resolve(strict=True),
                target_is_directory=True,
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
    main()
