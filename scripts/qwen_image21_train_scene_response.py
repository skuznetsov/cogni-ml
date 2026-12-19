#!/usr/bin/env python3
"""Fit an experimental packed-latent lighting response. Requires NumPy and MLX.

For each view KEY provide fixtures/KEY.json with "id" (person) and five
"levels", fixtures/KEY.roi (32x32x4 float32 soft weights for body, face,
nose and eyes), and z/CODEC/KEY-{0..4}.f32 (32x32xC). All tensors are HWC
little-endian float32. Regions only weight losses and validation scores.
Example: python3 scripts/qwen_image21_train_scene_response.py DIR qwen OUT
  --train a0 a1 b0 b1 --valid c0 d0
Use disjoint identities and keep test views outside both lists.
"""

import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

LEVELS = [-0.95, -0.52, 0.0, 0.52, 0.95]
CHANNELS = {"qwen": 64, "ideogram": 128}


def read_tensor(path, channels):
    if path.stat().st_size != 32 * 32 * channels * 4:
        raise ValueError(f"Invalid size for {path}")
    x = np.fromfile(path, dtype="<f4").reshape(32, 32, channels)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite tensor in {path}")
    return x


def load_views(root, codec, keys):
    ids, views, masks = set(), [], []
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate view")
    for key in keys:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
            raise ValueError("Invalid view name")
        meta = json.loads((root / "fixtures" / f"{key}.json").read_text())
        if not isinstance(meta["id"], str) or not meta["id"] or meta["levels"] != LEVELS:
            raise ValueError(f"Invalid identity or lighting schedule for {key}")
        ids.add(meta["id"])
        mask = read_tensor(root / "fixtures" / f"{key}.roi", 4)
        if mask.min() < 0 or mask.max() > 1.00001 or np.any(mask.sum((0, 1)) <= 0):
            raise ValueError(f"Invalid loss weights for {key}")
        masks.append(mask)
        views.append(np.stack([read_tensor(root / "z" / codec / f"{key}-{i}.f32",
                                           CHANNELS[codec]) for i in range(len(LEVELS))]))
    return np.stack(views), np.stack(masks), ids


class Response(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.stem = nn.Linear(channels, width)
        self.convs = [nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in (1, 2, 4, 1)]
        self.light = nn.Linear(width, 1)
        self.basis = nn.Linear(width, 3 * channels)
        self.basis.weight = self.basis.weight * 0.1
        self.basis.bias = mx.zeros_like(self.basis.bias)

    def __call__(self, x):
        h = nn.silu(self.stem(x))
        for conv in self.convs:
            h = h + nn.silu(conv(h))
        light = mx.tanh(mx.mean(self.light(h), axis=(1, 2, 3)))
        return light, self.basis(h).reshape(*x.shape[:-1], 3, x.shape[-1])

    def export(self, path, codec, mean, std):
        # File order matches SceneLightResponse.load, including OHWI convolutions.
        layers = (self.stem, *self.convs, self.light, self.basis)
        tensors = [mean, std] + [v for layer in layers for v in (layer.weight, layer.bias)]
        flat = np.concatenate([np.asarray(v).reshape(-1) for v in tensors]).astype("<f4")
        if not np.isfinite(flat).all():
            raise ValueError("Non-finite parameters")
        path.mkdir(parents=True, exist_ok=True)
        flat.tofile(path / "weights.f32")
        config = dict(version=1, codec=codec, width=self.stem.weight.shape[0])
        (path / "model.json").write_text(json.dumps(config) + "\n")


def render(z, light, basis, target):
    """One new light coordinate per input. The source is always the anchor."""
    s, t = light[:, None, None, None], target[:, None, None, None]
    return (z + (t - s) * basis[..., 0, :] + (t*t - s*s) * basis[..., 1, :]
            + (t*t*t - s*s*s) * basis[..., 2, :])


def objective(model, mean, std, source, source_l, reverse, common, common_l, weight):
    # Two different source lights per view. Their estimates at a common
    # third light must agree with each other and with its encoded target.
    x = (source - mean) / std
    light, basis = model(x + 0.025 * mx.random.normal(x.shape))
    out = render(source, light, basis, -light)
    shared = render(source, light, basis, common_l)
    error = mx.square(out - reverse) + 0.8 * mx.square(shared - common)
    consistency = mx.square(shared[::2] - shared[1::2])
    return (mx.mean(weight * error) + 0.25 * mx.mean(weight[::2] * consistency)
            + 0.12 * mx.mean(mx.square(light - source_l)))


def validation(model, mean, std, z, masks, levels):
    src = z[:, [0, 1, 3, 4]].reshape(-1, 32, 32, z.shape[-1])
    dst = z[:, [4, 3, 1, 0]].reshape(src.shape)
    light, basis = model((src - mean) / std)
    pred = render(src, light, basis, -light)
    error = mx.mean(mx.square(pred - dst), axis=-1).reshape(-1, 4, 32, 32)
    base = mx.mean(mx.square(src - dst), axis=-1).reshape(error.shape)
    ratios = []
    for mask in (mx.ones_like(masks[..., 0]), masks[..., 0], masks[..., 1]):
        num, den = (mx.sum(a * mask[:, None], axis=(1, 2, 3)) for a in (error, base))
        if float(mx.min(den)) <= 0:
            raise ValueError("A validation view has no lighting change")
        ratios.append(float(mx.mean(mx.sqrt(num / den))))
    mae = float(mx.mean(mx.abs(light.reshape(-1, 4) - levels[mx.array([0, 1, 3, 4])])))
    return dict(frame=ratios[0], subject=ratios[1], face=ratios[2], light_mae=mae,
                score=0.2 * ratios[0] + 0.3 * ratios[1] + 0.5 * ratios[2] + 0.1 * mae)


def fit(args):
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    a, regions, train_ids = load_views(args.root, args.codec, args.train)
    b, val_masks, val_ids = load_views(args.root, args.codec, args.valid)
    if train_ids & val_ids:
        raise ValueError("Training and validation share a person")
    mean = mx.array(a.mean(axis=(0, 1, 2, 3), dtype=np.float64).astype(np.float32))
    std = mx.array(a.std(axis=(0, 1, 2, 3), dtype=np.float64).clip(min=1e-4).astype(np.float32))
    weights = 0.2 + regions @ np.array([0.4, 1.5, 6, 3], np.float32)
    weights = mx.array((weights / weights.mean())[..., None])
    z, val, masks, lights = map(mx.array, (a, b, val_masks, np.array(LEVELS, np.float32)))
    model = Response(CHANNELS[args.codec], args.width)
    opt = optim.AdamW(learning_rate=optim.cosine_decay(0.0015, args.steps, end=0.00012),
                      weight_decay=0.002)
    grad = nn.value_and_grad(model, objective)
    best = float("inf")
    for step in range(1, args.steps + 1):
        views = mx.array(rng.integers(len(a), size=args.batch, dtype=np.int32).repeat(2))
        triples = np.stack([rng.permutation(5)[:3] for _ in range(args.batch)]).astype(np.int32)
        s = mx.array(triples[:, :2].flatten())
        t = mx.array(triples[:, 2].repeat(2))
        loss, grads = grad(model, mean, std, z[views, s], lights[s], z[views, 4 - s],
                           z[views, t], lights[t], weights[views])
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if step == 1 or step % 50 == 0 or step == args.steps:
            stats = validation(model, mean, std, val, masks, lights)
            if not np.isfinite([loss.item(), *stats.values()]).all():
                raise ValueError("Non-finite training or validation loss")
            chosen = stats["score"] < best
            print(json.dumps(dict(step=step, loss=loss.item(), selected=chosen, **stats)), flush=True)
            if chosen:
                model.export(args.out, args.codec, mean, std)
                best = stats["score"]
                record = dict(step=step, seed=args.seed, steps=args.steps, batch=args.batch,
                              train=args.train, valid=args.valid, validation=stats)
                (args.out / "selection.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("out", type=Path)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--valid", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=17943)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.width <= 128 or args.steps < 1 or args.batch < 1:
        p.error("Expected width in [1, 128] and positive steps and batch size")
    fit(args)
