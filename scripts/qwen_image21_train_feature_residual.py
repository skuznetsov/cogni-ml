"""Learn midpoint corrections in the native VAE's normalized pre-SiLU space.

Each scene directory contains 0.f32 to 4.f32 in light order. Only 0, 2 and 4
are visible at inference. Inputs are NHWC float32, one 512-square map per file.
Training is offline. Export folds input normalization and the fixed quadratic
skip into one two-layer ReLU network for the Crystal preview.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

CHANNELS = {"qwen": 144, "ideogram": 128}
TILE = 8


def read_scenes(root, names, c, tiles, rng, seen):
    patches = []
    for key in names:
        if Path(key).name != key or key in ("", ".", ".."):
            raise ValueError("invalid scene name")
        arrays = []
        for i in range(5):
            path = root / key / f"{i}.f32"
            if path.stat().st_size != 512 * 512 * c * 4:
                raise ValueError(f"bad feature shape in {path}")
            data = np.memmap(path, mode="r", dtype="<f4", shape=(512, 512, c))
            if not np.isfinite(data).all():
                raise ValueError(f"nonfinite feature in {path}")
            if i == 0:
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen:
                    raise ValueError("duplicate source features")
                seen[digest] = key
            arrays.append(data)
        # Uniform patches, no face, landmark or target-dependent sampling.
        start = rng.integers(0, 513 - TILE, size=(2, tiles, 1, 1))
        iy = start[0] + np.arange(TILE)[None, :, None]
        ix = start[1] + np.arange(TILE)[None, None, :]
        patches.append(np.concatenate([arrays[i][iy, ix] for i in (0, 2, 4, 1, 3)], axis=-1))
    return np.concatenate(patches)


def normalization(data, c):
    # Use endpoint differences to avoid learning a large common-mode subtraction.
    a, b, d = (data[::4, ..., i*c:(i+1)*c] for i in range(3))
    x = np.concatenate([a-b, b, d-b], axis=-1)
    mu = x.mean(axis=(0, 1, 2), dtype=np.float64).astype("f")
    std = x.std(axis=(0, 1, 2), dtype=np.float64).astype("f").clip(1.e-4)
    scale = np.maximum(std[:c], std[2*c:]) * .15
    # Attenuate scene appearance. Lighting differences carry the main signal.
    std[c:2*c] *= 4
    return mu, std, np.tile(scale, 2)


def fixed_weights(c):
    # At u=1/2 the quadratic through the three equally spaced anchors
    # differs from the chord by (2*b-a-d)/8 on both intervals.
    eye = np.eye(c, dtype="f")
    q = np.vstack([-eye, 2*eye, -eye]) * .125
    return [np.hstack([q, -q]), np.zeros(2*c, "f"),
            np.tile(np.vstack([eye, -eye]), (1, 2)), np.zeros(2*c, "f")]


def export_weights(net, stats, c):
    mu, std, scale = stats
    w = np.asarray(net.hidden.weight).T / std[:, None]
    bias = np.asarray(net.hidden.bias) - mu @ w
    a, b, d = np.split(w, 3)
    first = np.vstack([a, b-a-d, d])
    second = np.asarray(net.delta.weight).T * scale
    q1, qb, q2, _ = fixed_weights(c)
    return [np.hstack([q1, first]), np.concatenate([qb, bias]),
            np.vstack([q2, second]), np.asarray(net.delta.bias) * scale]


def save(path, codec, arrays):
    path.mkdir(parents=True, exist_ok=True)
    meta = dict(version=1, codec=codec, channels=CHANNELS[codec],
                hidden=len(arrays[1]), activation="relu")
    for name, values in zip(("w1", "b1", "w2", "b2"), arrays):
        if not np.isfinite(values).all():
            raise ValueError("nonfinite export")
        np.ascontiguousarray(values, dtype="<f4").tofile(path / f"{name}.f32")
    (path / "meta.json").write_text(json.dumps(meta) + "\n")


class Predictor(nn.Module):
    def __init__(self, c, width):
        super().__init__()
        self.hidden = nn.Linear(3*c, width)
        self.delta = nn.Linear(width, 2*c)
        self.delta.weight = self.delta.weight * .02
        self.delta.bias = mx.zeros((2*c,))

    def __call__(self, x):
        return self.delta(nn.relu(self.hidden(x)))


def train(args):
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    c = CHANNELS[args.codec]
    if len(set(args.train + args.valid)) != len(args.train + args.valid):
        raise ValueError("duplicate or shared scene")
    sources = {}
    train_data = read_scenes(args.data, args.train, c, args.tiles, rng, sources)
    valid_data = read_scenes(args.data, args.valid, c, 256, rng, sources)
    stats = normalization(train_data, c)
    mu, std, scale = map(mx.array, stats)
    train_x = mx.array(train_data)
    del train_data
    valid_x = mx.array(valid_data)
    outputs = 4 if args.codec == "qwen" else 3
    kernel = np.fromfile(args.data / "projection.f32", "<f4").reshape(outputs, c, 3, 3)
    weights = mx.array(kernel[:3].transpose(0, 2, 3, 1).copy())
    bias = mx.array(np.fromfile(args.data / "bias.f32", "<f4").reshape(outputs)[:3])
    net = Predictor(c, args.width)

    def components(batch):
        a, b, d, y1, y2 = mx.split(batch, 5, axis=-1)
        x = (mx.concatenate([a-b, b, d-b], axis=-1) - mu) / std
        linear = mx.concatenate([(a+b)*.5, (b+d)*.5], axis=-1)
        q = (2*b-a-d)*.125
        return x, linear, mx.concatenate([q, q], axis=-1), mx.concatenate([y1, y2], axis=-1)

    def project(v):
        # Differentiable approximation to the frozen native tail. The native
        # holdout comparison includes BF16 rounding and the full image border.
        f = mx.concatenate(mx.split(v, 2, axis=-1), axis=0)
        return mx.clip(mx.conv2d(nn.silu(f), weights) + bias, -1., 1.)

    def metrics(pred, target):
        rgb = project(target)
        err = mx.abs(project(pred)-rgb)
        # Increase the cost of missed bright details without using face labels.
        light = mx.maximum(mx.mean(rgb, axis=-1, keepdims=True), 0.)
        detail = mx.mean(err * (1. + 2. * light**2))
        return mx.stack([mx.mean(err)*127.5, detail*127.5,
                         mx.mean(mx.abs(pred-target)), mx.mean(mx.abs(pred-target)/scale)])

    def loss(model, batch):
        x, base, q, y = components(batch)
        m = metrics(base + q + model(x)*scale, y)
        return m[1] + .9*m[3]

    def validation(mode):
        rows = []
        for i in range(0, len(valid_x), 64):
            x, base, q, y = components(valid_x[i:i+64])
            pred = base if mode == "linear" else base + q
            if mode == "learned":
                pred = pred + net(x)*scale
            rows.append(metrics(pred, y))
        return np.asarray(mx.mean(mx.stack(rows), axis=0)).tolist()

    start = time.monotonic()
    baseline = {k: validation(k) for k in ("linear", "quadratic")}
    print(args.codec, baseline, flush=True)
    if args.control:
        save(args.control, args.codec, fixed_weights(c))
    grad = nn.value_and_grad(net, loss)
    opt = optim.AdamW(learning_rate=optim.cosine_decay(.0015, args.steps, end=.00003),
                      weight_decay=.002)
    best = float("inf")
    for step in range(1, args.steps+1):
        idx = mx.array(rng.integers(len(train_x), size=args.batch, dtype=np.int32))
        value, gradients = grad(net, train_x[idx])
        opt.update(net, gradients)
        mx.eval(net.parameters(), opt.state, value)
        if step % 100 and step != args.steps and step != 1:
            continue
        result = validation("learned")
        criterion = result[1] + .9*result[3]
        print(f"{args.codec} step={step} train={value.item():.4f} valid={result} "
              f"sec={time.monotonic()-start:.2f}", flush=True)
        if not np.isfinite(criterion):
            raise ValueError("nonfinite validation")
        if criterion >= best:
            continue
        best = criterion
        packed = export_weights(net, stats, c)
        # Check exported row-major inference, including the ReLU shortcut.
        x, _, q, _ = components(valid_x[:2])
        expected = np.asarray(q + net(x)*scale)
        w1, b1, w2, b2 = packed
        actual = np.maximum(valid_data[:2, ..., :3*c] @ w1 + b1, 0) @ w2 + b2
        np.testing.assert_allclose(actual, expected, atol=2.e-5, rtol=2.e-4)
        save(args.output, args.codec, packed)
        info = dict(step=step, steps=args.steps, seed=args.seed, batch=args.batch, tiles=args.tiles,
                    width=args.width, train=args.train, valid=args.valid, source_sha256=sources,
                    metrics=["rgb_mae", "bright_weighted_mae", "feature_mae", "scaled_feature_mae"],
                    **baseline, learned=result, export_max_abs=float(abs(actual-expected).max()))
        (args.output / "selection.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path, help="export quadratic-only control")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--valid", nargs="+", required=True)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tiles", type=int, default=768)
    parser.add_argument("--seed", type=int, default=1931)
    args = parser.parse_args()
    if min(args.steps, args.width, args.tiles, args.batch) < 1 or args.width + 2*CHANNELS[args.codec] > 1024:
        parser.error("positive sizes and at most 1024 exported hidden units required")
    if args.control and args.control.resolve() == args.output.resolve():
        parser.error("control and output directories must differ")
    train(args)
