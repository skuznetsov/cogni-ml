"""Measure matched block-39 factorial contrasts and fit seed-held-out SVD bases."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

import hy_box_marked_transfer as transfer
from hy_box_marked_reject import BLOCK, DROP, FACTORS, RANK, SHAPE, model, read, write

# Sign of the third factor is donor vs opposite, not absolute left vs right.
DESIGN = {}
for color, sign, flip in product(("red", "blue"), ("plus", "ring"), (False, True)):
    name = f"{color}-{sign}" + ("-flip" if flip else "")
    DESIGN["opposite" if name == "blue-ring-flip" else name] = (
        1 if color == "blue" else -1,
        1 if sign == "ring" else -1,
        -1 if flip else 1,
    )


def load_states(captures, seed):
    folder = captures / f"seed{seed}"
    info = read(folder / "factors.json")
    if (
        info["seed"] != seed
        or info["block"] != BLOCK
        or info["step"] != 3
        or info["command"] != transfer.directions(seed)[1]
        or set(info["states"]) != set(DESIGN)
    ):
        raise ValueError("Expected a complete matched third-step factorial capture")
    states = {}
    for key, sha in info["states"].items():
        words = np.load(folder / "tokens" / f"{key}.npy", allow_pickle=False)
        if words.dtype != np.int16 or words.shape != SHAPE:
            raise ValueError("Unexpected BF16 shape or dtype")
        x = (words[0].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        if model.digest(x.tobytes()) != sha or not np.isfinite(x).all():
            raise ValueError(f"Invalid captured state: {key}")
        states[key] = x
    return states


def effects(states, grid=model.GRID):
    """Walsh coefficients over the three binary factors, at each token."""
    if set(states) != set(DESIGN):
        raise ValueError("Incomplete factorial design")
    grams, energy, maps = {}, {}, {}
    for order in (1, 2, 3):
        for indices in combinations(range(3), order):
            name = ":".join(FACTORS[i] for i in indices)
            a = np.zeros_like(states["blue-ring"], dtype=np.float64)
            for key, signs in DESIGN.items():
                if np.prod([signs[i] for i in indices]) == 1:
                    a += states[key]
                else:
                    a -= states[key]
            a /= 8
            per_token = np.einsum("ij,ij->i", a, a).reshape(grid)
            energy[name] = float(per_token.sum())
            if order == 1:
                grams[name] = a.T @ a
                maps[name] = per_token.sum(axis=0).tolist()
    # In a crossed design the squared paired change is exactly four times
    # the energy of all Walsh terms containing the factor, averaged over pairs.
    interaction = {}
    for k in FACTORS:
        if not energy[k] > 0:
            raise ValueError(f"Absent main effect: {k}")
        interaction[k] = 1 - energy[k] / sum(
            e for term, e in energy.items() if k in term.split(":")
        )
    return grams, dict(
        energy=energy, interaction_fraction=interaction, spatial_energy=maps
    )


def captured(g, axes):
    return float(np.trace(axes.T @ g @ axes) / np.trace(g))


def leading(g, rank):
    # Equivalent to the right singular vectors of stacked, scaled contrasts.
    vals, vec = np.linalg.eigh(g)
    if not 0 < rank <= len(vals) or not vals[-rank] > vals[-1] * 1e-12:
        raise ValueError("Insufficient rank")
    return np.ascontiguousarray(vec[:, : -rank - 1 : -1]), np.maximum(vals[::-1], 0)


def describe(grams, rank=DROP):
    axes, spectra, angles = {}, {}, {}
    for k, g in grams.items():
        axes[k], eig = leading(g, rank)
        frac = eig / eig.sum()
        accum = np.cumsum(frac)
        spectra[k] = dict(
            r50=int(np.searchsorted(accum, 0.5) + 1),
            r90=int(np.searchsorted(accum, 0.9) + 1),
            top_fraction=float(accum[rank - 1]),
            singular_values=np.sqrt(eig).tolist(),
        )
    for i, j in combinations(FACTORS, 2):
        cosine = np.linalg.svd(axes[i].T @ axes[j], compute_uv=False)
        angles[f"{i}:{j}"] = np.degrees(np.arccos(np.clip(cosine, 0, 1))).tolist()
    return dict(spectra=spectra, angles_deg=angles), axes


def training_grams(grams, seed):
    train = transfer.split(seed)
    return {
        k: sum(grams[s][k] / np.trace(grams[s][k]) for s in train) / len(train)
        for k in FACTORS
    }


def spatial_readout(folds, seed, count=14):
    """Select sites on train seeds only. Sum energy across the temporal axis."""

    def distribution(s, key):
        x = np.asarray(folds[s]["spatial_energy"][key], dtype=np.float64).ravel()
        if not 0 < count <= x.size or not np.all(x >= 0) or not 0 < x.sum() < np.inf:
            raise ValueError("Invalid spatial energy or selection size")
        return x / x.sum()

    result = {}
    for key in FACTORS:
        mean = np.mean([distribution(s, key) for s in transfer.split(seed)], axis=0)
        sites = np.argsort(mean)[-count:]
        result[key] = dict(
            indices=sites.tolist(),
            shares={k: float(distribution(seed, k)[sites].sum()) for k in FACTORS},
        )
    return result


def labels(seed):
    """For readout the direction label must mean absolute right vs left."""
    y = np.asarray(list(DESIGN.values()), dtype=np.float64)
    if transfer.directions(seed)[1] == "left":
        y[:, 2] *= -1
    return y


def readout(means, seed, basis=None):
    """Compare single-state nearest centroids and paired ordering on one fold."""
    train = transfer.split(seed)
    x = np.vstack([means[s] for s in train])
    y = np.vstack([labels(s) for s in train])
    z = means[seed] - x.mean(axis=0)
    directions = x.T @ y / len(x)
    if basis is not None:
        z, directions = z @ basis, basis.T @ directions
    scores = z @ directions
    truth = labels(seed)
    result = {}
    for j, name in enumerate(FACTORS):
        margins = []
        for a, b in combinations(range(len(truth)), 2):
            diff = truth[a] - truth[b]
            if diff[j] and np.count_nonzero(diff) == 1:
                margins.append(float(diff[j] * (scores[a, j] - scores[b, j]) / 2))
        result[name] = dict(
            single_correct=int((scores[:, j] * truth[:, j] > 0).sum()),
            ordered_correct=sum(v > 0 for v in margins),
            margins=margins,
        )
    return result


def analyze(root, captures, output):
    output.mkdir(exist_ok=False)
    grams, folds, means = {}, {}, {}
    for seed in model.SEEDS:
        states = load_states(captures, seed)
        grams[seed], info = effects(states)
        means[seed] = np.stack(
            [states[k].mean(axis=0, dtype=np.float64) for k in DESIGN]
        )
        del states
        info["states"] = read(captures / f"seed{seed}" / "factors.json")["states"]
        folds[seed] = info
        print(seed, "factorial contrasts", flush=True)
    for seed, test in grams.items():
        info = folds[seed]
        info["spatial_readout"] = spatial_readout(folds, seed)
        train = training_grams(grams, seed)
        balanced = leading(sum(train.values()), RANK)[0].astype(np.float32)
        np.save(output / f"{seed}.npy", balanced, allow_pickle=False)
        u, original = transfer.load_basis(root, seed)
        info["balanced"] = dict(
            training=list(transfer.split(seed)), sha256=model.digest(balanced.tobytes())
        )
        info["motion_sha256"] = original["sha256"]
        for space, basis in (("full", None), ("motion", u), ("balanced128", balanced)):

            def project(g):
                return g if basis is None else basis.T @ g @ basis

            projected = {k: project(g) for k, g in test.items()}
            desc, _ = describe(projected)
            desc["readout"] = readout(means, seed, basis)
            desc["retained"] = {
                k: float(np.trace(projected[k]) / np.trace(g)) for k, g in test.items()
            }
            # Compare top axes estimated on two seeds with the omitted seed.
            desc["held_out"] = {}
            for k, g in train.items():
                axes, _ = leading(project(g), DROP)
                desc["held_out"][k] = {
                    j: captured(h, axes) for j, h in projected.items()
                }
            info[space] = desc
        print(seed, "spectra and held-out projection", flush=True)
    write(output / "report.json", dict(block=BLOCK, step=3, rank=DROP, folds=folds))


def load_balanced(folder, seed, captures):
    report = read(folder / "report.json")
    meta = report["folds"][str(seed)]["balanced"]
    u = np.load(folder / f"{seed}.npy", allow_pickle=False)
    if (
        report["block"] != BLOCK
        or report["step"] != 3
        or meta["training"] != list(transfer.split(seed))
        or any(
            report["folds"][str(s)]["states"]
            != read(captures / f"seed{s}" / "factors.json")["states"]
            for s in transfer.split(seed)
        )
        or u.shape != (SHAPE[-1], RANK)
        or u.dtype != np.float32
        or model.digest(u.tobytes()) != meta["sha256"]
        or not np.allclose(u.T @ u, np.eye(RANK), atol=1e-5)
    ):
        raise ValueError("Invalid factorial projection")
    return u, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.root, args.captures, args.output)
