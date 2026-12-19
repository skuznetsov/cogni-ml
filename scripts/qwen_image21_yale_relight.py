#!/usr/bin/env python3
"""Offline MLX experiment. Fit and score separate latent relighters on cropped Yale B.

The input directory contains input/rows.json, input/frames/<key>.png and
z/<codec>/<key>.f32 (12x12 HWC decoder latents). See docs/yale_relight.md.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

CHANNELS = {"qwen": 64, "ideogram": 128}
SCALE = np.array([60, 45], np.float32)
TARGETS = [(-50, 0), (-25, 0), (25, 0), (50, 0), (-35, 15), (35, 15)]
SPLITS = {"train": set(range(1, 30)) - {14}, "val": set(range(30, 34)),
          "test": set(range(34, 40))}


def manifest(root):
    rows = json.loads((root / "input/rows.json").read_text())
    groups, keys = {}, set()
    for row in rows:
        ident, split = row["id"], row["split"]
        key = row["key"]
        if ident not in SPLITS.get(split, ()) or type(ident) is not int:
            raise ValueError("Unexpected identity or split")
        a, e = row["az"], row["el"]
        if type(a) is not int or type(e) is not int or abs(a) > 65 or not -25 <= e <= 55:
            raise ValueError("Invalid light angles")
        if not re.fullmatch("[a-zA-Z0-9_-]+", key) or key in keys:
            raise ValueError("Invalid or duplicate key")
        archive = f"CroppedYalePNG/yaleB{ident:02d}_P00A{a:+04d}E{e:+03d}.png"
        if row["archive_path"] != archive or key != Path(archive).stem.replace("+", "p").replace("-", "m"):
            raise ValueError("Inconsistent Yale filename or label")
        keys.add(key)
        groups.setdefault(ident, {})[a, e] = key
    if set(groups) != set.union(*SPLITS.values()) or len(rows) != 38 * 30:
        raise ValueError("Incomplete identity roster")
    angles = sorted(groups[1])
    if len(angles) != 30 or not set(TARGETS).issubset(angles) or any(sorted(g) != angles for g in groups.values()):
        raise ValueError("Unbalanced directions")
    return groups, angles


def latent(path, channels, side=12):
    if path.stat().st_size != side * side * channels * 4:
        raise ValueError(f"Unexpected latent size: {path}")
    x = np.fromfile(path, dtype="<f4").reshape(side, side, channels)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite latent: {path}")
    return x


def load(root, codec, groups, angles, split, seen):
    def load_one(key):
        x = latent(root / "z" / codec / (key + ".f32"), CHANNELS[codec])
        digest = hashlib.sha256(x).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate latent at {key} and {seen[digest]}")
        seen[digest] = key
        return x
    return np.stack([[load_one(groups[i][a]) for a in angles] for i in sorted(SPLITS[split])])


def coordinates(height=12, width=12):
    """Normalized token centers. The training grid is always 12 by 12."""
    y, x = np.mgrid[:height, :width].astype(np.float32)
    u = (x - (width - 1) / 2) / (width / 2)
    v = (y - (height - 1) / 2) / (height / 2)
    return mx.array(np.stack([u, v], axis=-1)[None])


class Relight(nn.Module):
    """Predict an additive response relative to an inferred source direction."""

    @classmethod
    def from_metadata(cls, channels, meta):
        # The original checkpoints predate the architecture field.
        architecture = meta.get("architecture", "base")
        if architecture == "base":
            return cls(channels)
        if architecture == "wide":
            return cls(channels, width=128, depth=5)
        if architecture == "large":
            return cls(channels, width=256, depth=8)
        if architecture == "canonical":
            return CanonicalRelight(channels, readout=meta["readout"])
        raise ValueError("Unknown Yale architecture")

    def __init__(self, channels, width=64, depth=3):
        super().__init__()
        self.stem = nn.Linear(channels + 2, width)
        self.body = [nn.Conv2d(width, width, 3, padding=1) for _ in range(depth)]
        self.direction = nn.Linear(width, 2)
        self.cond = nn.Linear(5, width)
        self.layers = [nn.Conv2d(width, width, 3, padding=1) for _ in range(depth)]
        self.output = nn.Linear(width, channels, bias=False)

    def analyze(self, x):
        xy = mx.broadcast_to(coordinates(*x.shape[1:3]), (*x.shape[:3], 2))
        f = nn.silu(self.stem(mx.concatenate([x, xy], axis=-1)))
        for layer in self.body:
            f = f + nn.silu(layer(f))
        return f, mx.mean(self.direction(f), axis=(1, 2))

    def response(self, features, angle):
        a, e = angle[:, 0:1], angle[:, 1:2]
        light = self.cond(mx.concatenate([a, e, a*a, a*e, e*e], axis=1))
        h = features + light[:, None, None, :]
        for layer in self.layers:
            h = h + nn.silu(layer(h))
        return self.output(h)

    def __call__(self, x, target):
        h, source = self.analyze(x)
        return self.response(h, target) - self.response(h, source), source


class CanonicalRelight(Relight):
    """One view to a spatial code, then the code and a light to a target.

    The direct renderer has no access to the original view or its angle.
    Delta is a separate readout of the same parameters, for the identity
    control and to measure how much source illumination a skip retains.
    """

    def __init__(self, channels, width=256, depth=8, readout="direct"):
        if readout not in ("direct", "delta"):
            raise ValueError("Unknown canonical readout")
        super().__init__(channels, width=width, depth=depth)
        self.readout = readout
        self.code = nn.Linear(width, channels)
        self.material = nn.Linear(channels + 2, width)

    def analyze(self, x):
        h, angle = super().analyze(x)
        return self.code(h), angle

    def render(self, code, angle):
        xy = mx.broadcast_to(coordinates(*code.shape[1:3]), (*code.shape[:3], 2))
        h = nn.silu(self.material(mx.concatenate([code, xy], axis=-1)))
        return code + self.response(h, angle)

    def __call__(self, x, target):
        code, source = self.analyze(x)
        predicted = self.render(code, target)
        anchor = x if self.readout == "direct" else self.render(code, source)
        return predicted - anchor, source


def agreement(pred, weight):
    """Both halves predict the same targets from different source lights."""
    first, second = mx.split(pred, 2, axis=0)
    return mx.mean(weight * (first - second) ** 2)


def objective(net, x, y, angle, target, weight, consistency=0.0):
    delta, angle_pred = net(x + 0.025 * mx.random.normal(x.shape), target)
    pred = x + delta
    err = pred - y
    loss = (mx.mean(weight * (mx.sqrt(err * err + 0.01) + 0.25 * err * err))
            + 0.5 * mx.mean((angle_pred - angle) ** 2))
    return loss + consistency * agreement(pred, weight) if consistency else loss


def indices(angles):
    return ([angles.index((-a, e)) for a, e in TARGETS], [angles.index(t) for t in TARGETS])


def training_schedule(seed, steps, batch, identities, angles, triples):
    """Keep batch measured in predictions and preserve the original pair stream."""
    if triples and batch % 2:
        raise ValueError("Triples require an even number of predictions")
    rng = np.random.default_rng(seed)
    src, dst = np.array(indices(angles), dtype=np.int32)
    size = batch // 2 if triples else batch
    n = len(angles)
    schedule = np.empty((steps, 3, batch), dtype=np.int32)
    for row in schedule:
        person = rng.integers(identities, size=size, dtype=np.int32)
        s = rng.integers(n, size=size, dtype=np.int32)
        t = (s + rng.integers(1, n, size=size, dtype=np.int32)) % n
        # Retain the same quota of forced opposite-side transfers.
        pick = rng.integers(len(src), size=batch // 3)
        s[:len(pick)], t[:len(pick)] = src[pick], dst[pick]
        row[:, :size] = person, s, t
        if triples:
            # Uniformly sample from all indices except the first light and target.
            other = rng.integers(n - 2, size=size, dtype=np.int32)
            other += other >= np.minimum(s, t)
            other += other >= np.maximum(s, t)
            row[:, size:] = person, other, t
    return schedule, hashlib.sha256(schedule.astype("<i4", copy=False)).hexdigest()


def pairs(data, angles):
    s, t = indices(angles)
    return [data[:, idx].reshape(-1, *data.shape[2:]) for idx in (s, t)]


def evaluate(net, val, angles, mean, std):
    source, goal = pairs(val, angles)
    pos = np.tile(np.asarray(TARGETS, np.float32), (len(val), 1))
    delta, inferred = net(mx.array((source - mean) / std), mx.array(pos / SCALE))
    pred = source + np.asarray(delta) * std
    err = np.mean((pred - goal)**2) / np.mean((source - goal)**2)
    angle_err = np.abs(np.asarray(inferred) * SCALE - pos * [-1, 1]).mean(0)
    return float(np.sqrt(err)), angle_err.tolist()


def fit(args):
    mx.random.seed(args.seed)
    groups, angles = manifest(args.root)
    seen = {}
    train, val = [load(args.root, args.codec, groups, angles, split, seen) for split in ("train", "val")]
    mu = train.mean((0, 1, 2, 3), dtype=np.float64).astype(np.float32)
    std = train.std((0, 1, 2, 3), dtype=np.float64).clip(min=1e-3).astype(np.float32)
    z = mx.array((train - mu) / std)
    lights = mx.array(np.asarray(angles, np.float32) / SCALE)
    w = np.ones((12, 12), np.float32)
    w[4:8, 4:8] += 1.4
    w[2:4, 2:5] += 0.9
    w[2:4, 7:10] += 0.9
    weight = mx.array((w / w.mean())[None, :, :, None])
    model = Relight.from_metadata(CHANNELS[args.codec], {"architecture": args.architecture})
    step_grad = nn.value_and_grad(model, partial(objective, consistency=args.consistency))
    schedule = optim.cosine_decay(args.learning_rate, args.steps, end=0.07 * args.learning_rate)
    opt = optim.AdamW(learning_rate=schedule, weight_decay=0.002)
    out = args.root / "runs" / args.codec
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    batches, digest = training_schedule(args.seed, args.steps, args.batch, len(train),
                                        angles, args.triples)
    for step, row in enumerate(batches, 1):
        person, i, j = map(mx.array, row)
        loss, grads = step_grad(model, z[person, i], z[person, j], lights[i], lights[j], weight)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if step == 1 or step % 100 == 0 or step == args.steps:
            score, angle_error = evaluate(model, val, angles, mu, std)
            if not np.isfinite([loss.item(), score, *angle_error]).all():
                raise ValueError("Nonfinite score")
            print(json.dumps(dict(step=step, loss=loss.item(), val_rrmse=score,
                                  source_angle_mae=angle_error, selected=score < best)), flush=True)
            if score < best:
                best = score
                model.save_weights(str(out / "net.safetensors"))
                np.savez(out / "stats.npz", mean=mu, std=std, population=train.mean(axis=0))
                record = dict(codec=args.codec, architecture=args.architecture, step=step,
                              val_rrmse=score, source_angle_mae=angle_error,
                              seed=args.seed, steps=args.steps, batch=args.batch, angles=angles,
                              learning_rate=args.learning_rate, triples=args.triples,
                              consistency=args.consistency, schedule_sha256=digest,
                              train=sorted(SPLITS["train"]), val=sorted(SPLITS["val"]),
                              digests=seen, hashes=hashes(out))
                (out / "selection.json").write_text(json.dumps(record, indent=2) + "\n")


def hashes(out):
    return {f: hashlib.sha256((out / f).read_bytes()).hexdigest()
            for f in ("net.safetensors", "stats.npz")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("--architecture", choices=("base", "wide", "large"), default="base")
    p.add_argument("--learning-rate", type=float,
                   help="Initial rate (default 0.00005 for large, 0.001 otherwise)")
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seed", type=int, default=8461)
    p.add_argument("--triples", action="store_true",
                   help="Use two sources per target, keeping batch in predictions")
    p.add_argument("--consistency", type=float, default=0.0,
                   help="Weight of agreement between predicted target latents in --triples")
    args = p.parse_args(argv)
    if args.learning_rate is None:
        args.learning_rate = 0.00005 if args.architecture == "large" else 0.001
    if not 0 < args.learning_rate < float("inf"):
        p.error("Expected finite positive learning rate")
    if args.steps < 1 or args.batch < 3:
        p.error("Need positive steps and a batch of at least three")
    if not 0 <= args.consistency < float("inf") or (args.consistency and not args.triples):
        p.error("Consistency must be finite and nonnegative and requires --triples when positive")
    if args.triples and args.batch % 2:
        p.error("Triples require an even batch")
    return args


def main():
    fit(parse_args())


if __name__ == "__main__":
    main()
