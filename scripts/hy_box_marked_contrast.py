"""Follow-up control: penalize channel directions responsive to a photo change."""

import argparse
from pathlib import Path

import numpy as np
import torch

import hy_box_marked_transfer as transfer
from hy_box_marked_transfer import BLOCK, RANK, model, read, read_state, write
from hy_box_motion_trace import KEYS


def gram(x):
    z = x.reshape(-1, x.shape[-1])
    return z.T @ z


def factor_grams(anchor, donor, recipient, oracle):
    """A two-color, two-direction factorial contrast with matched noise."""
    return dict(
        blue=gram(donor - anchor),
        red=gram(oracle - recipient),
        color=gram(anchor - recipient),
        color_opposite=gram(donor - oracle),
    )


def score_matrix(g):
    motion = g["blue"] + g["red"]
    appearance = g["color"] + g["color_opposite"]
    if not (np.trace(motion) > 0 and np.trace(appearance) > 0):
        raise ValueError("Both direction and appearance contrasts are required")
    return motion / np.trace(motion) - appearance / np.trace(appearance)


def basis(grams, seed, rank=RANK):
    # Each training seed contributes equally irrespective of contrast energy.
    matrix = sum(score_matrix(grams[s]) for s in transfer.split(seed))
    w, v = np.linalg.eigh(matrix)
    if not 0 < rank < len(w) or w[-rank] <= 0:
        raise ValueError("Insufficient positive contrast directions")
    return np.ascontiguousarray(v[:, -rank:][:, ::-1])


def paired(root, seed):
    blue, red = [root / c / f"seed{seed}" for c in ("blue", "red")]
    before, after = read(blue / "run.json"), read(red / "run.json")
    transfer.match(before, after)
    a, b = read(blue / "probe.json"), read(red / "probe.json")
    target, opposite = transfer.directions(seed)
    if (
        before["seed"] != seed
        or a["captions"] != {"anchor": target, "donor": opposite}
        or b["captions"] != {"recipient": target, "oracle": opposite}
    ):
        raise ValueError("Unexpected contrast pairing")
    return blue, red, a["states"], b["states"]


def fit_all(root):
    grams, sources = {}, {}
    for s in model.SEEDS:
        blue, red, a, b = paired(root, s)
        sources[s] = {**a, **b}
        grams[s] = factor_grams(
            *[
                read_state(path / name, hashes[name])
                for path, hashes, names in (
                    (blue, a, ("anchor", "donor")),
                    (red, b, ("recipient", "oracle")),
                )
                for name in names
            ]
        )
    result = {}
    for s in model.SEEDS:
        u = basis(grams, s)
        # Diagnostics on the excluded pair do not participate in the eigensolve.
        retained = {
            k: float(((m @ u) * u).sum() / np.trace(m)) for k, m in grams[s].items()
        }
        result[s] = (
            u,
            dict(
                held_out=s,
                training={t: sources[t] for t in transfer.split(s)},
                rank=RANK,
                block=BLOCK,
                sha256=model.digest(u.tobytes()),
                retained=retained,
            ),
        )
    return result


class Contrastive:
    def __init__(self, root, bases):
        self.root, self.bases = root, bases

    def start(self, seed, dest, receipt):
        blue, red, a, b = paired(self.root, seed)
        reference = read(red / "run.json")
        if any(receipt[k] != reference[k] for k in KEYS):
            raise ValueError("Changed red conditioning")
        u, record = self.bases[seed]
        if (
            set(record["training"]) != set(transfer.split(seed))
            or model.digest(u.tobytes()) != record["sha256"]
        ):
            raise ValueError("Wrong contrastive fold")
        self.expected = b["recipient"]
        delta = read_state(blue / "donor", a["donor"]) - read_state(
            blue / "anchor", a["anchor"]
        )
        self.correction = transfer.subspace(delta, u)
        self.dest, self.record = dest, dict(record)
        np.save(dest / "basis.npy", u, allow_pickle=False)
        return {"contrastive": transfer.directions(seed)[0]}

    def before(self, block):
        pass

    def begin(self, name, step, x, sigma):
        self.step = step

    def after(self, i, img, vec, head, txt, advance):
        if self.step != 1 or i != BLOCK:
            return img
        if (
            img.dtype != torch.bfloat16
            or model.digest(img.cpu().contiguous().view(torch.int16).numpy().tobytes())
            != self.expected
        ):
            raise ValueError("Unmatched recipient before correction")
        patch = torch.from_numpy(img.float().cpu().numpy() + self.correction).to(
            torch.bfloat16
        )
        self.record["injected_sha256"] = model.tensor_hash(patch)
        return patch.to(img.device)

    def end(self, velocity, digest):
        if self.step == 8:
            write(self.dest / "probe.json", self.record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    out = args.root / "contrastive"
    bases = fit_all(args.root)
    out.mkdir()
    model.run(
        args.root / "red", model.SEEDS, output=out, probe=Contrastive(args.root, bases)
    )
    for seed in model.SEEDS:
        transfer.publish_run(
            out / f"seed{seed}", args.root / f"seed{seed}", seed, "red"
        )
