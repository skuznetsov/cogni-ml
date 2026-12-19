#!/usr/bin/env python3
"""Fit a single-exposure source estimator. Only train/valid latents are read here."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

CHANNELS = {"qwen": 64, "ideogram": 128}
WIDTH = 64


def targets(rows):
    v = np.array([[r["az"], r["el"], *r["rgb"], r["ev"], r["diameter"]]
                  for r in rows], dtype=float)
    if (v.shape != (len(rows), 7) or not np.isfinite(v).all()
            or np.any(v[:, 2:5] <= 0) or np.any(v[:, 6] <= 0)):
        raise ValueError("invalid light parameters")
    return np.column_stack((v[:, :2], np.log2(v[:, [2, 4]] / v[:, 3:4]),
                            v[:, 5], np.log2(v[:, 6])))


def manifest(path):
    rows = json.loads(path.read_text())
    seen, ids = {}, {}
    for r in rows:
        k, ident, split = r["key"], r["id"], r["split"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", k) or k in seen:
            raise ValueError(f"invalid or duplicate key: {k}")
        if (split not in ("train", "valid", "test", "stress") or not isinstance(ident, str)
                or not ident or r["kind"] not in ("portrait", "object")):
            raise ValueError("unknown split or missing identity")
        group = (r["kind"], "test" if split == "stress" else split)
        if ids.setdefault(ident, group) != group:
            raise ValueError(f"identity crosses families or splits: {ident}")
        seen[k] = r
    for r in rows:
        if "pair" in r or r["split"] == "stress":
            ref = seen.get(r.get("pair"))
            if (not ref or ref["split"] != "test" or "pair" in ref
                    or r["split"] not in ("test", "stress") or ref["id"] != r["id"]
                    or any(r[a] != ref[a] for a in ("az", "el", "rgb", "ev"))
                    or (r["diameter"] == ref["diameter"]) != (r["split"] == "stress")):
                raise ValueError(f"unmatched control: {r['key']}")
    return rows


def fitting_digest(rows):
    data = [r for r in rows if r["split"] in ("train", "valid")]
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def descriptor(z):
    z = z.astype(np.float64).reshape(32, 32, -1)
    cells = z.reshape(4, 8, 4, 8, -1)
    return np.concatenate([cells.mean((1, 3)).ravel(), cells.std((1, 3)).ravel(),
                           z.mean((0, 1)), z.std((0, 1)),
                           np.abs(np.diff(z, axis=1)).mean((0, 1)),
                           np.abs(np.diff(z, axis=0)).mean((0, 1))])


def features(rows, directory, codec, seen):
    xs = []
    for r in rows:
        path = directory / (r["key"] + ".f32")
        buf = path.read_bytes()
        if len(buf) != 4096 * CHANNELS[codec]:
            raise ValueError(f"wrong latent size: {path}")
        z = np.frombuffer(buf, dtype="<f4")
        if not np.isfinite(z).all():
            raise ValueError(f"invalid latent: {path}")
        digest = hashlib.sha256(buf).hexdigest()
        if seen.setdefault(digest, r["key"]) != r["key"]:
            raise ValueError(f"duplicate latent: {path}")
        xs.append(descriptor(z))
    return np.stack(xs)


def predict(weights, x):
    mu, inv, w1, b1, w2, b2, ym, ys = weights
    return (np.maximum(0, ((x - mu) * inv) @ w1 + b1) @ w2 + b2) * ys + ym


def fit(x, y, xv, yv, seed=1731):
    """Train in the span of the training descriptors, then fold it into layer 1."""
    mu = x.mean(0)
    inv = 1 / np.maximum(x.std(0), 1e-6)
    ym, ys = y.mean(0), y.std(0)
    if np.any(ys < 1e-8):
        raise ValueError("training requires variation in every target")
    t, tv = (y - ym) / ys, (yv - ym) / ys
    inv /= np.sqrt(x.shape[1])
    a = (x - mu) * inv
    eigen, u = np.linalg.eigh(a @ a.T)
    keep = eigen > max(eigen[-1] * 1e-10, 1e-12)
    if not keep.any():
        raise ValueError("training features are constant")
    basis = a.T @ (u[:, keep] / np.sqrt(eigen[keep]))
    train, valid = a @ basis, ((xv - mu) * inv) @ basis

    # Paired positive/negative units implement the ridge start exactly.
    def ridge(reg):
        return (train.T @ t) / (eigen[keep, None] + reg)

    def loss(pred):
        return float(np.mean(np.square(pred - tv)))

    reg = min((0.0001, 0.001, 0.01, 0.1, 1.0), key=lambda r: loss(valid @ ridge(r)))
    w = ridge(reg)
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=(train.shape[1], WIDTH))
    w1[:, :12] = np.column_stack((w, -w))
    w2 = np.zeros((WIDTH, 6))
    w2[:6], w2[6:12] = np.eye(6), -np.eye(6)
    b1, b2 = np.zeros(WIDTH), np.zeros(6)
    params = (w1, b1, w2, b2)
    m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
    best_loss = np.inf
    for step in range(1, 181):
        h = np.maximum(0, train @ w1 + b1)
        dy = (h @ w2 + b2 - t) / t.size
        dh = (dy @ w2.T) * (h > 0)
        grads = (train.T @ dh, dh.sum(0), h.T @ dy, dy.sum(0))
        for p, g, first, second in zip(params, grads, m, v):
            first *= 0.9
            first += 0.1 * g
            second *= 0.999
            second += 0.001 * g ** 2
            p -= 0.003 * (first / (1 - 0.9 ** step)) / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)
        score = loss(np.maximum(0, valid @ w1 + b1) @ w2 + b2)
        if score < best_loss:
            best_loss, epoch = score, step
            best = [p.copy() for p in params]
    best[0] = basis @ best[0]
    arrays = [np.asarray(a, dtype="<f4", order="C") for a in (mu, inv, *best, ym, ys)]
    stats = {"ridge": reg, "initial_valid_mse": loss(valid @ w),
             "step": epoch, "valid_mse": best_loss}
    return arrays, stats, (mu, inv, basis @ w, ym, ys)


def train(root, codec):
    rows = manifest(root / "rows.json")
    train_rows, valid_rows = ([r for r in rows if r["split"] == s] for s in ("train", "valid"))
    if not train_rows or not valid_rows:
        raise ValueError("missing training or validation set")
    seen = {}
    directory = root / "z" / codec
    x, xv = (features(rs, directory, codec, seen) for rs in (train_rows, valid_rows))
    y, yv = targets(train_rows), targets(valid_rows)
    rng = np.random.default_rng(9529)
    perm = np.arange(len(y))
    for ident in sorted({r["id"] for r in train_rows}):
        idx = [i for i, r in enumerate(train_rows) if r["id"] == ident]
        perm[idx] = rng.permutation(idx)
    dest = root / "models" / codec
    dest.mkdir(exist_ok=True, parents=True)
    selection = {"train": len(x), "valid": len(xv), "training_latents": seen,
                 "fitting_digest": fitting_digest(rows)}
    for name, start, labels in (("spatial", 0, y), ("global", 32 * CHANNELS[codec], y),
                                ("shuffled", 0, y[perm])):
        arrays, stats, linear = fit(x[:, start:], labels, xv[:, start:], yv)
        selection[name] = stats
        np.savez(dest / (name + ".npz"), *arrays)
        if name == "spatial":
            np.savez(dest / "ridge.npz", *linear)
            config = dict(version=1, codec=codec, hidden=WIDTH, features=x.shape[1], outputs=6)
            (dest / "model.json").write_text(json.dumps(config) + "\n")
            with (dest / "weights.f32").open("wb") as out:
                for a in arrays:
                    a.tofile(out)
        print(codec, name, stats, flush=True)
    (dest / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    args = parser.parse_args()
    train(args.root, args.codec)
