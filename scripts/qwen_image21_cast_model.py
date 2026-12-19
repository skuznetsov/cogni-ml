#!/usr/bin/env python3
"""Predict an occlusion residual in a native VAE grid using a known light vector."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_yale_relight import CHANNELS, coordinates, hashes, latent


def panels(rows, split):
    groups, keys = {}, set()
    for row in rows:
        pair, pos, key = row['pair'], row['pos'], row['key']
        group = groups.setdefault(pair, {})
        if (not re.fullmatch(r'[a-zA-Z0-9_-]+', key) or key in keys or pos not in ('a', 'b')
                or pos in group or row['split'] not in ('train', 'val', 'test')
                or np.shape(row['offset']) != (2,) or not np.isfinite(row['offset']).all()):
            raise ValueError("Invalid scene row")
        keys.add(key)
        group[pos] = row
    selected = []
    for pair in sorted(groups):
        group = groups[pair]
        if set(group) != {'a', 'b'} or any(group['a'][field] != group['b'][field]
                                           for field in ('split', 'offset')):
            raise ValueError("Both poses must share a light and split")
        if group['a']['split'] == split:
            selected.extend([group['a'], group['b']])
    if not selected:
        raise ValueError("Missing panels")
    return selected


def transport(offset, remote):
    """Four sub-token samples of the projected light ray in a parallel-plane scene.

    Fixed height times the directional light slope gives the pixel offset.
    For a query on the receiver, look upstream. The local control uses the
    same samples around the query itself. No segmentation or object locations.
    """
    y, x = np.mgrid[:12, :12].astype(np.float32)
    xy = np.stack([x, y], axis=-1).reshape(144, 2)
    taps = np.array([[-.35, -.35], [.35, -.35], [-.35, .35], [.35, .35]], np.float32)
    rays = np.asarray(offset, np.float32) / 16 if remote else np.zeros_like(offset, dtype=np.float32)
    center = xy[None, None] - rays[:, None, None, :] + taps[None, :, None, :]
    distance = np.sum((center[:, :, :, None] - xy) ** 2, axis=-1)
    kernel = np.exp(-distance / (2 * .50**2))
    # Outside-frame rays have no caster. Never normalize them onto a border.
    return kernel / np.maximum(kernel.sum(axis=-1, keepdims=True), 1.5)


class CastNet(nn.Module):
    """Pairwise gated attention followed by a local latent residual."""
    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Linear(channels + 4, 96)
        self.body = nn.Conv2d(96, 96, 3, padding=1)
        self.query = nn.Linear(96, 32)
        self.key = nn.Linear(96, 32)
        self.value = nn.Linear(96, 96)
        self.mix = nn.Linear(192, 96)
        self.finish = nn.Conv2d(96, 96, 3, padding=1)
        self.output = nn.Linear(96, channels, bias=False)

    def __call__(self, z, light, kernel):
        n = len(z)
        xy = mx.broadcast_to(coordinates(), (n, 12, 12, 2))
        light = mx.broadcast_to(light[:, None, None] / 100, xy.shape)
        h = nn.silu(self.stem(mx.concatenate([z, xy, light], axis=-1)))
        h = h + nn.silu(self.body(h))

        def heads(proj):
            return proj(h).reshape(n, 144, 4, -1).transpose(0, 2, 1, 3)

        affinity = heads(self.query) @ heads(self.key).transpose(0, 1, 3, 2)
        weights = kernel * mx.sigmoid(affinity * (8 ** -.5))
        context = (weights @ heads(self.value)).transpose(0, 2, 1, 3).reshape(h.shape)
        h = nn.silu(self.mix(mx.concatenate([h, context], axis=-1)))
        return self.output(h + nn.silu(self.finish(h)))


def objective(prediction, target):
    err = prediction - target
    change = err[::2] - err[1::2]
    return mx.mean(err ** 2) + 0.5 * mx.mean(change ** 2)


def inputs(root, codec, rows, kind, seen):
    values = []
    for row in rows:
        key = row['key'] + '_' + kind
        z = latent(root / 'z' / codec / (key + '.f32'), CHANNELS[codec])
        digest = hashlib.sha256(z).hexdigest()
        if digest in seen:
            raise ValueError(f"Repeated latent at {key} and {seen[digest]}")
        seen[digest] = key
        values.append(z)
    return np.stack(values)


def design(rows, z, mean, std, remote):
    light = np.asarray([row['offset'] for row in rows], np.float32)
    return tuple(mx.array(x) for x in ((z - mean) / std, light, transport(light, remote)))


def roster(rows):
    # Bind grouping, light and validation boundary without requiring test labels.
    fields = ('key', 'pair', 'pos', 'split', 'offset')
    data = [[row[k] for k in fields] for row in rows]
    return hashlib.sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()


def fit(root, codec, rows, remote, steps=720, seed=8461):
    train, val = [panels(rows, split) for split in ('train', 'val')]
    seen = {}
    x, y, vx, vy = [inputs(root, codec, subset, kind, seen)
                    for subset in (train, val) for kind in ('clean', 'lit')]
    mean = x.mean((0, 1, 2), dtype=np.float64).astype(np.float32)
    std = x.std((0, 1, 2), dtype=np.float64).clip(min=1e-3).astype(np.float32)
    features = design(train, x, mean, std, remote)
    validation = design(val, vx, mean, std, remote)
    truth = mx.array((y - x) / std)
    denom = np.mean((vy - vx)**2)
    folder = root / 'runs' / codec / ('global' if remote else 'local')
    folder.mkdir(parents=True, exist_ok=False)
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = CastNet(CHANNELS[codec])
    opt = optim.AdamW(learning_rate=optim.cosine_decay(0.0015, steps, end=0.00008),
                      weight_decay=0.001)

    def loss(model, idx):
        return objective(model(*(f[idx] for f in features)), truth[idx])

    grad = nn.value_and_grad(net, loss)
    best = float('inf')
    started = time.monotonic()
    for step in range(1, steps + 1):
        chosen = rng.choice(len(train) // 2, size=6, replace=False)
        idx = mx.array((2 * chosen[:, None] + [0, 1]).reshape(-1).astype(np.int32))
        val_loss, grads = grad(net, idx)
        opt.update(net, grads)
        mx.eval(net.parameters(), opt.state, val_loss)
        if step != 1 and step % 40 and step != steps:
            continue
        delta = np.asarray(net(*validation)) * std
        score = float(np.sqrt(np.mean((vx + delta - vy)**2) / denom))
        if not np.isfinite([score, val_loss.item()]).all():
            raise ValueError("Nonfinite score")
        report = dict(step=step, remote=remote, codec=codec, seed=seed, steps=steps,
                      loss=val_loss.item(), val_rrmse=score, elapsed_s=time.monotonic() - started)
        print(json.dumps(report), flush=True)
        if score < best:
            best = score
            net.save_weights(str(folder / 'net.safetensors'))
            np.savez(folder / 'stats.npz', mean=mean, std=std)
            manifest = dict(report, hashes=hashes(folder), digests=seen,
                            roster=roster(train + val))
            (folder / 'selection.json').write_text(json.dumps(manifest, indent=2) + '\n')


def restore(root, codec, rows, remote):
    folder = root / 'runs' / codec / ('global' if remote else 'local')
    meta = json.loads((folder / 'selection.json').read_text())
    known = panels(rows, 'train') + panels(rows, 'val')
    if (meta['codec'] != codec or meta['remote'] != remote or meta['hashes'] != hashes(folder)
            or meta.get('roster') != roster(known)):
        raise ValueError("Mismatched split or weights")
    net = CastNet(CHANNELS[codec])
    net.load_weights(str(folder / 'net.safetensors'))
    net.eval()
    with np.load(folder / 'stats.npz') as stats:
        return net, stats['mean'], stats['std'], meta


def hold_receiver(test, clean):
    """Keep pose A in seven columns, replace only the five on the sphere side.

    The controlled layout puts the whole sphere within 80 pixels of one edge.
    Use the direction of the light to decide which edge. No mask is needed.
    """
    held = clean.copy()
    for i in range(0, len(test), 2):
        receiver = slice(5, None) if test[i]['offset'][0] > 0 else slice(None, -5)
        held[i + 1, :, receiver] = clean[i, :, receiver]
    return held


def predict(root, codec, rows, isolate=False):
    test = panels(rows, 'test')
    out = (root / 'isolated' if isolate else root) / 'runs' / codec
    folder = out / 'z'
    folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for remote, name in ((True, 'pred'), (False, 'local')):
        model, mean, std, meta = restore(root, codec, rows, remote)
        clean = inputs(root, codec, test, 'clean', meta['digests'].copy())
        if isolate:
            clean = hold_receiver(test, clean)
        args = design(test, clean, mean, std, remote)
        delta = np.asarray(model(*args)) * std
        if not np.isfinite(delta).all():
            raise ValueError("Invalid predictions")
        for i, row in enumerate(test):
            key = row['key']
            (clean[i] + delta[i]).astype('<f4').tofile(folder / f'{key}_{name}.f32')
            if remote:
                if isolate:
                    clean[i].astype('<f4').tofile(folder / f'{key}_clean.f32')
                # Copy only the response of the other pose. Keep current geometry.
                (clean[i] + delta[i ^ 1]).astype('<f4').tofile(folder / f'{key}_swap.f32')
        result[name] = dict(step=meta['step'], val_rrmse=meta['val_rrmse'], count=len(test))
    (out / 'predictions.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('codec', choices=CHANNELS)
    p.add_argument('--predict', action='store_true', help='Apply both checkpoints to clean test latents only')
    p.add_argument('--isolate', action='store_true', help='Hold receiver-side latents fixed across poses')
    args = p.parse_args()
    if args.isolate and not args.predict:
        p.error('--isolate requires --predict')
    rows = json.loads((args.root / 'rows.json').read_text())
    if args.predict:
        predict(args.root, args.codec, rows, args.isolate)
    else:
        for mode in (True, False):
            fit(args.root, args.codec, rows, mode)
