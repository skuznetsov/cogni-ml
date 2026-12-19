#!/usr/bin/env python3
"""Offline axis-specific latent translation on a constant plane. No RGB inputs."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

CHANNELS = {"qwen": 64, "ideogram": 128}
TOKEN = 16


def unpack(z, affine):
    """Convert four packed feature groups to physical 8 px cells."""
    v = (z - affine[0]) / (affine[1] - affine[0])
    return v.reshape(-1, 12, 12, 2, 2, 32).transpose(0, 1, 3, 2, 4, 5).reshape(*z.shape[:-3], 24, 24, 32)


def pack(z, affine):
    v = z.reshape(-1, 12, 2, 12, 2, 32).transpose(0, 1, 3, 2, 4, 5).reshape(*z.shape[:-3], 12, 12, 128)
    return v * (affine[1] - affine[0]) + affine[0]


def batched_pull(z, cells):
    x = np.arange(z.shape[-2])[None, :] - cells[:, None]
    return np.take_along_axis(z, x.clip(0, z.shape[-2] - 1)[:, None, :, None], axis=-2)


def read_z(path, channels):
    a = np.fromfile(path, "<f4").reshape(12, 12, channels)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite values in {path}")
    return a


def pull(z, cells):
    """Coarse pull on the penultimate axis, extending the nearest boundary."""
    x = np.arange(z.shape[-2]) - cells
    return z.take(x.clip(0, z.shape[-2] - 1), axis=-2)


def slots(h, phase):
    """Rigid translation in learned subcells. Last dimensions are W,stride,K."""
    b, y, x, stride, k = h.shape
    prev = mx.concatenate([h[:, :, :1], h[:, :, :-1]], axis=2)
    pair = mx.concatenate([prev, h], axis=3)
    indices = stride + mx.arange(stride)[None, :] - phase[:, None]
    return mx.take_along_axis(pair, indices[:, None, None, :, None], axis=3).reshape(b, y, x, stride * k)


class Transport(nn.Module):
    def __init__(self, channels, width=192, stride=TOKEN, bias=True):
        super().__init__()
        if width % stride:
            raise ValueError("Width must be a multiple of the token stride")
        self.stride = stride
        self.lift = nn.Linear(channels, width)
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.mix = nn.Linear(width, width)
        self.encode = nn.Linear(width, width)
        self.decode = nn.Linear(width, width, bias=bias)
        self.project = nn.Linear(width, channels, bias=bias)
        self.refine = nn.Linear(width, width, bias=bias)

    def __call__(self, z, phase):
        stride = self.stride
        a = self.lift(z)
        h = self.encode(a + self.mix(nn.silu(a + self.local(a))))
        # The correction is the difference between translating the subcells
        # and interpolating them. Integer moves bypass the entire network.
        f = phase[:, None, None, None].astype(mx.float32) / stride

        def interp(v):
            prev = mx.concatenate([v[:, :, :1], v[:, :, :-1]], axis=2)
            return v + f * (prev - v)

        moved = slots(h.reshape(*h.shape[:-1], stride, -1), phase)
        d = self.decode(moved - interp(h))
        return interp(z) + self.project(d + self.refine(nn.silu(d)))


def pair_indices(rows, axis, split):
    other = "y" if axis == "x" else "x"
    groups = {}
    for i, r in enumerate(rows):
        if r["split"] == split and r[other] == 0:
            groups.setdefault(r["identity"], []).append(i)
    return [
        (a, b, rows[b][axis] - rows[a][axis])
        for indices in groups.values()
        for a in indices
        for b in indices
        if a != b
    ]


def dataset(rows, all_z, axis, split, stride):
    pairs = np.asarray(pair_indices(rows, axis, split), dtype=np.int32)
    a, b, dx = pairs.T
    if not (np.all(np.abs(dx) < TOKEN) and np.all(dx != 0)):
        raise ValueError("Expected signed subtoken calibration pairs")
    z = all_z if axis == "x" else all_z.transpose(0, 2, 1, 3)
    # The exact lattice shifts bypass the learned head.
    keep = dx % stride != 0
    cells, phase = np.divmod(dx[keep], stride)
    return [mx.array(v) for v in (batched_pull(z[a[keep]], cells), phase, z[b[keep]])]


def objective(net, a, p, b):
    error = net(a, p) - b
    pad = TOKEN // net.stride
    return mx.mean(mx.square(error[:, pad:-pad, pad:-pad]))


def fit(root, model_dir, codec, epochs, batch, width, packed, bias, lr):
    if epochs < 1 or batch < 1 or width < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive training budget, width and learning rate")
    start = time.monotonic()
    rows = json.loads((root / "calibration.json").read_text())
    train = {r["identity"] for r in rows if r["split"] == "train"}
    val = {r["identity"] for r in rows if r["split"] == "val"}
    if train & val or not train or not val:
        raise ValueError("Expected disjoint calibration identities")
    c = CHANNELS[codec]
    z = np.stack([read_z(root / "z" / codec / (r["key"] + ".f32"), c) for r in rows])
    stride = TOKEN
    affine = np.empty(0, dtype=np.float32)
    if codec == "ideogram" and not packed:
        affine = np.asarray(json.loads((root / "affine.json").read_text()), dtype=np.float32)
        if affine.shape != (2, 128) or not (affine[1] > affine[0]).all():
            raise ValueError("Invalid Ideogram normalization")
        z = unpack(z, affine)
        c, stride = 32, 8
    seen = z[[r["split"] == "train" for r in rows]]
    mean, std = seen.mean((0, 1, 2)), seen.std((0, 1, 2)).clip(1e-4)
    z = (z - mean) / std
    path = model_dir / codec
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "norm.npz", mean=mean, std=std, width=width, stride=stride, affine=affine, bias=bias)
    for axis in ("x", "y"):
        rng = np.random.default_rng(756)
        mx.random.seed(904)
        net = Transport(c, width, stride, bias)
        optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.001)
        grad_fn = nn.value_and_grad(net, objective)
        tr = dataset(rows, z, axis, "train", stride)
        va = dataset(rows, z, axis, "val", stride)
        mx.eval(tr, va, net.parameters())
        best = float("inf")
        history = []
        for epoch in range(1, epochs + 1):
            if epoch in (int(epochs * 0.7), int(epochs * 0.9)):
                optimizer.learning_rate = optimizer.learning_rate * 0.3
            order = rng.permutation(len(tr[0])).astype(np.int32)
            for i in range(0, len(order), batch):
                idx = mx.array(order[i : i + batch])
                loss, grad = grad_fn(net, *(v[idx] for v in tr))
                optimizer.update(net, grad)
                mx.eval(net.parameters(), optimizer.state, loss)
            err = float(objective(net, *va).item())
            history.append(err)
            if err < best:
                best = err
                net.save_weights(str(path / (axis + ".safetensors")))
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(
                    codec,
                    axis,
                    epoch,
                    "val",
                    round(err, 6),
                    "best",
                    round(best, 6),
                    "elapsed_s",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        if not np.isfinite(history).all():
            raise ValueError("Unstable training")
        (path / (axis + ".json")).write_text(
            json.dumps(
                dict(
                    ntrain=len(tr[0]),
                    nval=len(va[0]),
                    epochs=epochs,
                    batch=batch,
                    width=width,
                    stride=stride,
                    bias=bias,
                    lr=lr,
                    best_epoch=int(np.argmin(history)) + 1,
                    val_mse=history,
                )
            )
        )


def translate(z, dx, dy, nets, mean, std, stride=TOKEN):
    if dx and dy:
        raise ValueError("Single-axis moves only")
    axis = "y" if dy else "x"
    a = z if axis == "x" else z.swapaxes(0, 1)
    cells, phase = divmod(dx or dy, stride)
    coarse = pull(a, cells)
    if phase == 0:
        result = coarse, coarse
    else:
        linear = coarse + (phase / stride) * (pull(a, cells + 1) - coarse)
        src = mx.array(((coarse - mean) / std)[None])
        learned = np.asarray(nets[axis](src, mx.array([phase]))[0]) * std + mean
        result = linear, learned
    return tuple(v if axis == "x" else v.swapaxes(0, 1) for v in result)


def load_predictor(model_dir, codec):
    path = model_dir / codec
    norm = np.load(path / "norm.npz")
    stride = int(norm["stride"])
    affine = norm["affine"]
    nets = {
        axis: Transport(len(norm["mean"]), int(norm["width"]), stride, bool(norm["bias"]))
        for axis in ("x", "y")
    }
    for axis, net in nets.items():
        net.load_weights(str(path / (axis + ".safetensors")))

    def apply(z, dx, dy):
        if dx % TOKEN == 0 and dy % TOKEN == 0:
            pair = translate(z, dx, dy, nets, None, None)
        else:
            a = unpack(z, affine) if stride == 8 else z
            pair = translate(a, dx, dy, nets, norm["mean"], norm["std"], stride)
            if stride == 8:
                pair = tuple(pack(v, affine) for v in pair)
        return pair

    return apply


def validate(root, model_dir, codec):
    """Use identical interior packed latents to compare different grids."""
    apply = load_predictor(model_dir, codec)
    rows = json.loads((root / "calibration.json").read_text())
    z = {
        i: read_z(root / "z" / codec / (r["key"] + ".f32"), CHANNELS[codec])
        for i, r in enumerate(rows)
        if r["split"] == "val"
    }
    metrics = {}
    for axis in ("x", "y"):
        errors = []
        for a, b, delta in pair_indices(rows, axis, "val"):
            dx, dy = (delta, 0) if axis == "x" else (0, delta)
            methods = apply(z[a], dx, dy)
            errors.append([float(np.mean(np.square((v - z[b])[1:-1, 1:-1]))) for v in methods])
        values = np.mean(errors, axis=0)
        metrics[axis] = dict(n=len(errors), bilinear=values[0], learned=values[1])
    print(json.dumps(metrics, allow_nan=False))


def predict(root, model_dir, codec, blank=None):
    apply = load_predictor(model_dir, codec)
    c = CHANNELS[codec]
    out = root / "out" / codec
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for row in json.loads((root / "rows.json").read_text()):
        key = row["key"]
        if not key.replace("_", "").isalnum() or key in seen:
            raise ValueError("Expected unique scene names")
        seen.add(key)
        z = read_z(root / "z" / codec / (key + "_a.f32"), c)
        pair = apply(z, row["dx"], row["dy"])
        variants = dict(zip(("bilinear", "learned"), pair))
        if blank is not None:
            # Separate diagnostic. Both poses of the undecorated plate are
            # provided. Only the difference of two translated sources carries
            # jewels and engraving. Never overwrite a frozen blind prediction.
            loc = blank / "z" / codec
            base_a, base_b = [read_z(loc / f"{key}_{s}.f32", c) for s in ("a", "b")]
            moved = apply(base_a, row["dx"], row["dy"])[1]
            variants = {"assisted": base_b + (pair[1] - moved)}
        for suffix, v in variants.items():
            if not np.isfinite(v).all():
                raise ValueError("Invalid prediction")
            v.astype("<f4").tofile(out / f"{key}_{suffix}.f32")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "validate", "predict"))
    parser.add_argument("root", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--blank", type=Path, help="Separate diagnostic with two unmarked bases")
    parser.add_argument("--packed", action="store_true", help="Use the coarse 16 px grid for Ideogram")
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.action == "fit":
        fit(
            args.root,
            args.model_dir,
            args.codec,
            args.epochs,
            args.batch,
            args.width,
            args.packed,
            not args.no_bias,
            args.lr,
        )
    elif args.action == "validate":
        validate(args.root, args.model_dir, args.codec)
    else:
        predict(args.root, args.model_dir, args.codec, args.blank)
