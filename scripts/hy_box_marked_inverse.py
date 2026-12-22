"""CPU tokenwise inverse probe in a seed-held-out block 39 channel basis.

All learners see only one projected blue-ring token. The location template is
an explicit position-aware control. Metrics include energy outside the basis.
This is state prediction, not a causal suffix or image quality experiment.
"""

import argparse
import json
from pathlib import Path

import numpy as np

TARGETS = ("red-ring", "blue-plus", "red-plus")
ANCHORS = ("blue-ring", "opposite")


def energy(x):
    return float(np.square(x).sum(dtype=np.float64))


def pairs(states):
    """Pair the donor caption with its opposite at identical token indices."""
    keys = (TARGETS, ("red-ring-flip", "blue-plus-flip", "red-plus-flip"))
    return [(states[a], [states[k] for k in ks]) for a, ks in zip(ANCHORS, keys)]


def project(states, u, metrics=False):
    if not np.allclose(u.T @ u, np.eye(u.shape[1]), atol=2e-5):
        raise ValueError("Basis must be orthonormal")
    ps = pairs(states)
    x = np.stack([a @ u for a, _ in ps])
    y = np.stack(
        [np.stack([(b - a) @ u for b in bs], axis=1) for a, bs in ps]
    )  # caption, token, target, rank
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite projected state")
    if not metrics:
        return x, y
    full = np.array([[energy(b - a) for b in bs] for a, bs in ps])
    diff = np.array(
        [
            energy((ps[1][1][j] - ps[0][1][j]) - (ps[1][0] - ps[0][0]))
            for j in range(len(TARGETS))
        ]
    )
    contrast = np.array(
        [energy(ps[1][1][j] - ps[0][1][j]) for j in range(len(TARGETS))]
    )
    return x, y, full, diff, contrast


def fit_models(xs, ys):
    """Fit on training folds only; arrays are seed, caption, token, [target], rank."""
    import torch

    if xs.shape[:3] != ys.shape[:3] or xs.ndim != 4 or ys.ndim != 5:
        raise ValueError("Unexpected training shape")
    template = ys.mean(axis=(0, 1))
    x = xs.reshape(-1, xs.shape[-1])
    y = ys.reshape(len(x), -1)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    x = (x - mean) / scale
    ym = y.mean(axis=0)
    # Ridge with intercept and a fixed penalty on mean squared error.
    w = np.linalg.solve(
        x.T @ x / len(x) + np.eye(x.shape[1], dtype=np.float32), x.T @ (y - ym) / len(x)
    ).astype(np.float32)
    sy = max(float(np.sqrt(np.mean(np.square(y - ym)))), 1e-6)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3917)
        net = torch.nn.Sequential(
            torch.nn.Linear(x.shape[1], 64),
            torch.nn.SiLU(),
            torch.nn.Linear(64, y.shape[1]),
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        tx = torch.from_numpy(np.ascontiguousarray(x))
        ty = torch.from_numpy(np.ascontiguousarray((y - ym) / sy))
        gen = torch.Generator().manual_seed(3917)
        for _ in range(80):
            for ids in torch.randperm(len(x), generator=gen).split(512):
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(net(tx[ids]), ty[ids])
                loss.backward()
                opt.step()
        net.eval()

    def predict(z):
        shape = z.shape[:-1] + ys.shape[-2:]
        z = (z.reshape(-1, z.shape[-1]) - mean) / scale
        with torch.no_grad():
            mlp = net(torch.from_numpy(np.ascontiguousarray(z))).numpy() * sy + ym
        return {
            "zero": np.zeros(shape, dtype=np.float32),
            "location": np.broadcast_to(template, shape),
            "ridge": (z @ w + ym).reshape(shape),
            "mlp": mlp.reshape(shape),
        }

    return predict


def ratio(a, b):
    return float(a / b) if b > 0 else None


def evaluate(y, full, diff, contrast, predictions):
    """Score full channel errors for predictions constrained to the basis."""
    result = {}
    for name, pred in predictions.items():
        rows = {}
        for j, target in enumerate(TARGETS):
            captions = {}
            for c in range(2):
                p, truth = pred[c, :, j], y[c, :, j]
                pe = energy(p)
                dot = float((p * truth).sum(dtype=np.float64))
                te = float(full[c, j])
                error = max(0.0, te + pe - 2 * dot)
                rel = ratio(error, te)
                captions[ANCHORS[c]] = dict(
                    relative_squared_error=rel,
                    fraction_recovered=None if rel is None else 1 - rel,
                    cosine=ratio(dot, np.sqrt(pe * te)),
                    basis_retained=ratio(energy(truth), te),
                )
            dp = pred[1, :, j] - pred[0, :, j]
            dy = y[1, :, j] - y[0, :, j]
            err = max(
                0.0,
                float(diff[j])
                + energy(dp)
                - 2 * float((dp * dy).sum(dtype=np.float64)),
            )
            rows[target] = dict(
                captions=captions,
                caption_contrast_relative_squared_distortion=ratio(
                    err, float(contrast[j])
                ),
            )
        result[name] = rows
    return result


def run(root, captures, balanced=None):
    import torch
    import hy_box_marked_svd as svd
    import hy_box_marked_transfer as transfer

    torch.set_num_threads(1)
    folds = {}
    for seed in transfer.model.SEEDS:
        train = transfer.split(seed)
        u, basis = (
            transfer.load_basis(root, seed)
            if balanced is None
            else svd.load_balanced(balanced, seed, captures)
        )
        xy = [project(svd.load_states(captures, s), u) for s in train]
        predict = fit_models(np.stack([v[0] for v in xy]), np.stack([v[1] for v in xy]))
        del xy
        x, y, full, diff, contrast = project(svd.load_states(captures, seed), u, True)
        folds[str(seed)] = dict(
            training=list(train),
            basis_sha256=basis["sha256"],
            metrics=evaluate(y, full, diff, contrast, predict(x)),
        )
    return dict(
        space="motion" if balanced is None else "balanced128",
        assumptions=[
            "Leave one seed out; basis and predictors fitted on other seeds only.",
            "Both captions pooled for training; each prediction uses one blue-ring token.",
            "Location control averages projected deltas at the same index across training captions and seeds.",
            "Ridge penalty 1; MLP 64 SiLU, Adam 0.001, 80 epochs, batch 512, seed 3917.",
            "Targets restricted to the fitted basis; errors include discarded channels.",
            "Contrast distortion is squared error in the corrected caption difference divided by true target caption contrast energy.",
            "No suffix replay or visual evaluation; token errors do not establish semantic separation.",
        ],
        folds=folds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing fitted bases")
    parser.add_argument("captures", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument(
        "--balanced", type=Path, help="Use matching held-out factorial SVD bases"
    )
    args = parser.parse_args()
    report = run(args.root, args.captures, args.balanced)
    with args.output_json.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
