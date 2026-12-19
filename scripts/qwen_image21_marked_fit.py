#!/usr/bin/env python3
"""Fit the native scene adapter using only training and validation scenes."""
import argparse
import json
from pathlib import Path

import numpy as np

import qwen_image21_scene_adapter as adapter


def load_splits(root, codec):
    """Resolve only train and validation keys. Test tensors are never opened."""
    train = adapter.rows_for(root, "train")
    val = adapter.rows_for(root, "val")
    return (adapter.features(root, train), adapter.targets(root, train, codec),
            adapter.features(root, val), adapter.targets(root, val, codec))


def spatial_weights(features):
    """Emphasize spatial changes and illuminated slab transitions at latent sites."""
    pooled = features.reshape(-1, 12, 8, 12, 8, 6).mean(axis=(2, 4))
    edge = np.zeros(pooled.shape[:-1], dtype=np.float32)
    selected = pooled[..., [0, 1, 3, 4, 5]]
    dx = np.max(np.abs(np.diff(selected, axis=2)), axis=-1)
    dy = np.max(np.abs(np.diff(selected, axis=1)), axis=-1)
    edge[:, :, 1:] = np.maximum(edge[:, :, 1:], dx)
    edge[:, :, :-1] = np.maximum(edge[:, :, :-1], dx)
    edge[:, 1:, :] = np.maximum(edge[:, 1:, :], dy)
    edge[:, :-1, :] = np.maximum(edge[:, :-1, :], dy)
    # The illumination channel is calibrated to [0, 1].
    shadow = np.clip(1 - pooled[..., 4], 0, 1) * np.clip(pooled[..., 3], 0, 1)
    return (1 + 0.5 * shadow + 0.5 * np.clip(edge, 0, 1)).astype(np.float32)


def train(args):
    import mlx.core as mx
    import mlx.optimizers as optim

    if args.epochs < 1 or args.batch < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Invalid training parameters")
    root = Path(args.root)
    x_np, y_np, vx_np, vy_np = load_splits(root, args.codec)
    baseline = mx.array(np.median(y_np, axis=0).astype(np.float32))
    sw = mx.array(spatial_weights(x_np))
    vsw = mx.array(spatial_weights(vx_np))
    x, y, vx, vy = map(mx.array, (x_np, y_np, vx_np, vy_np))
    del x_np, y_np, vx_np, vy_np
    rng = np.random.default_rng(args.seed)
    mx.random.seed(args.seed)
    h, c = adapter.HIDDEN, adapter.CHANNELS[args.codec]
    weights = [
        mx.random.normal((h, 384)) * (384 ** -0.5), mx.zeros((h,)),
        mx.random.normal((h, 3, 3, h)) * ((9 * h) ** -0.5), mx.zeros((h,)),
        mx.random.normal((c, h)) * 0.01, mx.zeros((c,)),
    ]

    def loss(w, a, b, spatial):
        error = adapter.forward(a, w, baseline) - b
        weighted = mx.mean(mx.square(error) * spatial[..., None]) / mx.mean(spatial)
        # Match target latent gradients to retain boundary and shadow detail.
        dy = error[:, 1:, :, :] - error[:, :-1, :, :]
        dx = error[:, :, 1:, :] - error[:, :, :-1, :]
        return weighted + 0.1 * (mx.mean(mx.square(dx)) + mx.mean(mx.square(dy)))

    grad = mx.value_and_grad(lambda p, a, b, s: loss(p["weights"], a, b, s))
    params = {"weights": weights}
    optimizer = optim.Adam(learning_rate=args.lr)
    best, best_epoch = float("inf"), 0
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        for start in range(0, len(x), args.batch):
            if start == 0:
                order = rng.permutation(len(x))
            ids = mx.array(order[start:start + args.batch].astype(np.int32))
            value, gradients = grad(params, x[ids], y[ids], sw[ids])
            params = optimizer.apply_gradients(gradients, params)
            mx.eval(params, optimizer.state, value)
            if not np.isfinite(float(value.item())):
                raise ValueError("Nonfinite training loss")
        score = float(loss(params["weights"], vx, vy, vsw).item())
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        if score < best:
            best, best_epoch = score, epoch
            adapter.export(output, args.codec, params["weights"], baseline)
        metrics = {"epoch": epoch, "val_loss": score, "best_epoch": best_epoch,
                   "best_val_loss": best, "seed": args.seed, "codec": args.codec,
                   "train_count": len(x), "val_count": len(vx)}
        (output / f"marked_fit_{args.codec}.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("codec", choices=adapter.CHANNELS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=260)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
