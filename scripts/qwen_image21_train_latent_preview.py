"""Distil a local 512px preview from channel-last VAE latents and paired RGBA.

Manifest paths are relative to the manifest. Each record has id (scene group),
split (train or valid), latent (raw little-endian f32) and rgba (raw uint8).
Only training uses MLX. Crystal consumes the four exported OHWI convolutions.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

WIDTHS = (96, 48, 16)
CHANNELS = {"qwen": 64, "ideogram": 128}


def shuffle(z, factor):
    b, y, x, c = z.shape
    return z.reshape(b, y, x, factor, factor, c // factor**2).transpose(
        0, 1, 3, 2, 4, 5
    ).reshape(b, y * factor, x * factor, -1)


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        a, b, c = WIDTHS
        self.layers = [
            nn.Conv2d(channels, a, 1),
            nn.Conv2d(a, 4 * b, 3, padding=1),
            nn.Conv2d(b, 4 * c, 3, padding=1),
            nn.Conv2d(c, 64, 3, padding=1),
        ]
        self.layers[-1].bias = mx.array([0., 0., 0., 1.] * 16)

    def __call__(self, z):
        for layer, factor in zip(self.layers, (1, 2, 2, 4)):
            z = layer(z)
            if factor != 4:
                z = mx.maximum(z, 0.1 * z)
            if factor != 1:
                z = shuffle(z, factor)
        return z


def read_data(path, channels):
    groups, seen = {}, set()
    rows = {"train": [], "valid": []}
    for row in json.loads(path.read_text()):
        split, key = row["split"], row["id"]
        if split not in rows or not key or groups.setdefault(key, split) != split:
            raise ValueError("invalid split or shared scene")
        data = (path.parent / row["latent"]).read_bytes()
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            raise ValueError("duplicate latent")
        seen.add(digest)
        z = np.frombuffer(data, dtype="<f4").reshape(32, 32, channels)
        if not np.isfinite(z).all():
            raise ValueError("non-finite latent")
        y = np.fromfile(path.parent / row["rgba"], dtype=np.uint8).reshape(512, 512, 4)
        rows[split].append((z, y))
    if not all(rows.values()):
        raise ValueError("need disjoint train and validation scenes")
    return [tuple(np.stack(x) for x in zip(*part)) for part in rows.values()]


def loss(model, z, y):
    d = model(z) - (y.astype(mx.float32) / 127.5 - 1.)
    # Penalize high-frequency residuals including subpixel shuffle artifacts.
    edges = mx.mean(mx.abs(d[:, 1:] - d[:, :-1])) + mx.mean(mx.abs(d[:, :, 1:] - d[:, :, :-1]))
    return mx.mean(mx.abs(d)) + 0.5 * mx.mean(d * d) + 0.15 * edges


def train(args):
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    channels = CHANNELS[args.codec]
    (x, y), (vx, vy) = read_data(args.manifest, channels)
    mean = x.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = x.std(axis=(0, 1, 2), dtype=np.float64).astype(np.float32).clip(1e-5)
    x, vx = [mx.array((a - mean) / std) for a in (x, vx)]
    y, vy = mx.array(y), mx.array(vy)
    model = Decoder(channels)
    grad = nn.value_and_grad(model, loss)
    schedule = optim.cosine_decay(0.0015, args.steps, end=0.00004)
    opt = optim.AdamW(learning_rate=schedule, weight_decay=0.001)
    args.output.mkdir(parents=True, exist_ok=True)
    best, start = float("inf"), time.monotonic()
    for step in range(1, args.steps + 1):
        idx = mx.array(rng.integers(len(x), size=args.batch, dtype=np.int32))
        value, grads = grad(model, x[idx], y[idx])
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, value)
        if step % 100 and step != args.steps and step != 1:
            continue
        total = 0.
        for i in range(0, len(vx), args.batch):
            pred = mx.clip((model(vx[i:i + args.batch])[..., :3] + 1.) * 127.5, 0., 255.)
            total += mx.sum(mx.abs(pred - vy[i:i + args.batch, ..., :3].astype(mx.float32))).item()
        mae = total / (len(vx) * 512 * 512 * 3)
        print(f"{args.codec} step={step} loss={value.item():.6f} valid_rgb_mae={mae:.4f} "
              f"seconds={time.monotonic() - start:.2f}", flush=True)
        if not np.isfinite(mae):
            raise ValueError("non-finite metric")
        if mae >= best:
            continue
        best = mae
        with (args.output / "weights.f32.tmp").open("wb") as f:
            for array in [mean, std] + [p for layer in model.layers for p in (layer.weight, layer.bias)]:
                np.asarray(array, dtype="<f4").tofile(f)
        (args.output / "weights.f32.tmp").replace(args.output / "weights.f32")
        meta = {"version": 1, "codec": args.codec, "widths": WIDTHS}
        (args.output / "model.json").write_text(json.dumps(meta) + "\n")
        selection = dict(step=step, validation_mae=best, train=len(x), valid=len(vx),
                         steps=args.steps, seed=args.seed, batch=args.batch,
                         manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
        (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2307)
    options = parser.parse_args()
    if min(options.batch, options.steps) < 1:
        parser.error("steps and batch must be positive")
    train(options)
