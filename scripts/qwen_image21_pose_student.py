"""Direct A-to-B latent transport on 192px isolated synthetic objects.

Only the training loader opens destination latents or RGB. The deployed
mapping routes learned channels in a 128px square around a supplied pivot.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_phase_fit import CHANNELS, pack, read_z, unpack
from qwen_image21_phase_student import digest

SIZE = 128


def checked_rows(root, test):
    rows = json.loads((root / "rows.json").read_text())
    ids = range(72, 80) if test else range(72)
    pending = {f"p{i:03}_d{j}" for i in ids for j in range(4)}
    centers = {}
    for r in rows:
        i = r["identity"]
        if type(i) is not int or i not in ids:
            raise ValueError("Identity outside partition")
        source = f"p{i:03}"
        key = r["key"]
        if (
            key not in pending
            or r["source"] != source
            or not key.startswith(source + "_")
        ):
            raise ValueError("Invalid or duplicate pose identifier")
        pending.remove(key)
        if r["split"] != ("test" if test else "train" if i < 64 else "val"):
            raise ValueError("Split overlaps another partition")
        if centers.setdefault(i, r["a"]) != r["a"]:
            raise ValueError("Conflicting source pivots")
        check_pose(r)
    if pending:
        raise ValueError("Incomplete pose schedule")
    return rows


def check_pose(r):
    if type(r["rotation"]) is not int or r["rotation"] not in (0, 90):
        raise ValueError("Expected a translation or clockwise quarter turn")
    for p in [r["a"], r["b"]]:
        if p.get("z") != 70 or any(
            type(p[k]) is not int or not 48 <= p[k] <= 144 for k in ("x", "y")
        ):
            raise ValueError("Invalid pivot")
    for k in ("x", "y"):
        d = r["d" + k]
        if type(d) is not int or abs(d) > 15 or d != r["b"][k] - r["a"][k]:
            raise ValueError("Invalid translation")


def crop(p):
    """Top-left packed token of an 8x8 patch, using boundary coordinates."""
    return tuple(min(4, max(0, (p[k] + 8) // 16 - 4)) for k in ("y", "x"))


def local(p):
    y, x = crop(p)
    return p["x"] - 16 * x, p["y"] - 16 * y


def field_indices(a, b, rotation):
    """Pull indices for hidden slots. A sentinel discards missing inputs."""
    y, x = np.indices((SIZE, SIZE), dtype=np.int32)
    u, v = x - b[0], y - b[1]
    if rotation == 90:
        u, v = v, -u - 1
    elif rotation == 270:
        u, v = -v - 1, u
    elif rotation != 0:
        raise ValueError("Unexpected orientation")
    x, y = u + a[0], v + a[1]
    return np.where(
        (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE), y * SIZE + x, SIZE * SIZE
    ).astype(np.int32)


def batch_route(field, indices):
    b, h, w, c = field.shape
    data = mx.concatenate(
        (field.reshape(b, h * w, c), mx.zeros((b, 1, c), dtype=field.dtype)), axis=1
    )
    ii = indices + mx.arange(b, dtype=mx.int32)[:, None, None] * (h * w + 1)
    return data.reshape(-1, c)[ii]


def unfold(v, k):
    b, h, w, c = v.shape
    return (
        v.reshape(b, h, w, k, k, c // (k * k))
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(b, h * k, w * k, -1)
    )


def fold(v, k):
    b, h, w, c = v.shape
    return (
        v.reshape(b, h // k, k, w // k, k, c)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(b, h // k, w // k, c * k * k)
    )


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.mix = nn.Linear(width, width)

    def __call__(self, x):
        return x + self.mix(nn.silu(x + self.local(x)))


class Student(nn.Module):
    """Learn lift and projection on the physical 8/16px latent lattice."""

    def __init__(self, channels):
        super().__init__()
        self.k = 4 if channels == 64 else 2
        width = 128 if channels == 64 else 80
        slots = 48
        self.input = nn.Linear(channels, width)
        self.encode = Block(width)
        self.up = nn.Linear(width, slots * self.k * self.k)
        self.detail = Block(slots)
        self.lift = nn.Linear(slots, 16 * 8)
        self.merge = nn.Linear(16 * 8, slots)
        self.lower = Block(slots)
        self.down = nn.Linear(slots * self.k * self.k, width)
        self.decode = Block(width)
        self.out = nn.Linear(width, channels)
        self.aux = nn.Linear(8, 3)

    def __call__(self, x, indices):
        h = self.up(self.encode(self.input(x)))
        features = unfold(self.lift(self.detail(unfold(h, self.k))), 4)
        moved = batch_route(features, indices)
        h = self.lower(self.merge(fold(moved, 4)))
        return self.out(self.decode(self.down(fold(h, self.k)))), moved


def physical(z, aff):
    return unpack(z, aff) if aff.size else z


def patch(z, p, stats):
    mean, std, aff = stats
    s = 2 if aff.size else 1
    y, x = crop(p)
    return (physical(z, aff)[s * y : s * (y + 8), s * x : s * (x + 8)] - mean) / std


def predict(z, row, net, stats):
    """No phase teacher, RGB image, codec call or target required."""
    check_pose(row)
    if not (row["dx"] or row["dy"] or row["rotation"]):
        return z.copy()
    mean, std, aff = stats
    idx = field_indices(local(row["a"]), local(row["b"]), row["rotation"])
    inp = patch(z, row["a"], stats)
    pred, _ = net(mx.array(inp[None]), mx.array(idx[None]))
    values = np.asarray(pred)[0] * std + mean
    y, x = crop(row["b"])
    out = z.copy()
    if aff.size:
        target = physical(z, aff).copy()
        target[2 * y : 2 * y + 16, 2 * x : 2 * x + 16] = values
        values = pack(target, aff)[y : y + 8, x : x + 8]
    out[y : y + 8, x : x + 8] = values
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite prediction")
    return out


def load(path, codec):
    meta = json.loads((path / "fit.json").read_text())
    weights = path / "student.safetensors"
    if (
        meta["codec"] != codec
        or meta["sha256"] != digest(weights)
        or meta["norm_sha256"] != digest(path / "norm.npz")
    ):
        raise ValueError("Codec or checkpoint mismatch")
    with np.load(path / "norm.npz", allow_pickle=False) as norm:
        stats = tuple(norm[k] for k in ("mean", "std", "affine"))
    mean, std, aff = stats
    n = 64 if codec == "qwen" else 32
    if (
        mean.shape != (n,)
        or std.shape != (n,)
        or np.min(std) <= 0
        or not all(np.isfinite(v).all() for v in stats)
        or aff.shape != ((2, 128) if n == 32 else (0,))
        or (n == 32 and not (aff[1] > aff[0]).all())
    ):
        raise ValueError("Invalid normalization")
    net = Student(n)
    net.load_weights(str(weights))
    mx.eval(net.parameters())
    return net, stats


def build(root, codec, aff, *, direct_keys=None):
    from PIL import Image

    rows = checked_rows(root, False)
    items = defaultdict(list)
    frames = []
    by_name = {}

    def add(i, name, pose, angle, kind):
        path = root / "z" / codec / (name + ".f32")
        z = read_z(path, CHANNELS[codec])
        with Image.open(root / kind / (name + ".png")) as im:
            rgb = np.asarray(im.convert("RGB"), dtype="f")
        y, x = crop(pose)
        target = (
            rgb[16 * y : 16 * y + SIZE, 16 * x : 16 * x + SIZE] - [178.0, 122.0, 83.0]
        ) / 128.0
        by_name[name] = len(frames)
        items[i].append(len(frames))
        frames.append((z, pose, angle, target.astype("f")))

    for row in rows:
        i = row["identity"]
        if not items[i]:
            add(i, row["source"] + "_a", row["a"], 0, "frames")
        add(i, row["key"] + "_b", row["b"], row["rotation"], "oracle")
    train = np.stack([physical(frames[k][0], aff) for i in range(64) for k in items[i]])
    stats = (train.mean((0, 1, 2)), train.std((0, 1, 2)).clip(1e-4), aff)
    z = mx.array(np.stack([patch(src, p, stats) for src, p, _, _ in frames]))
    labels = mx.array(np.stack([f[3] for f in frames]))

    def pairs(indices, augment):
        src, dst, maps = [], [], []
        for i in indices:
            for a in items[i] if augment else items[i][:1]:
                for b in items[i]:
                    if a == b:
                        continue
                    src.append(a)
                    dst.append(b)
                    maps.append(
                        field_indices(
                            local(frames[a][1]),
                            local(frames[b][1]),
                            (frames[b][2] - frames[a][2]) % 360,
                        )
                    )
        return mx.array(src), mx.array(dst), mx.array(np.stack(maps))

    if direct_keys is None:
        train_pairs = pairs(range(64), True)
    else:
        allowed = {r["key"]: r for r in rows if r["split"] == "train"}
        if (
            not direct_keys
            or len(set(direct_keys)) != len(direct_keys)
            or not set(direct_keys) <= allowed.keys()
        ):
            raise ValueError("Invalid direct training subset")
        selected = [allowed[k] for k in direct_keys]
        train_pairs = (
            mx.array([by_name[r["source"] + "_a"] for r in selected]),
            mx.array([by_name[r["key"] + "_b"] for r in selected]),
            mx.array(
                np.stack(
                    [
                        field_indices(local(r["a"]), local(r["b"]), r["rotation"])
                        for r in selected
                    ]
                )
            ),
        )
    return stats, z, labels, train_pairs, pairs(range(64, 72), False)


def paired_loss(model, x, target, index, rgb):
    # RGB is auxiliary supervision only. No decoded pixels enter the predictor.
    pred, h = model(x, index)
    err = mx.square(model.aux(h) - rgb)
    weight = 1 + 3 * (mx.max(mx.abs(rgb), axis=-1, keepdims=True) > 0.15)
    return mx.mean(mx.square(pred - target)) + 0.75 * mx.mean(weight * err)


def fit(root, dest, codec, aff, epochs=40, seed=193):
    if epochs < 1:
        raise ValueError("Need at least one epoch")
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    stats, z, labels, train, val = build(root, codec, aff)
    np.savez(dest / "norm.npz", mean=stats[0], std=stats[1], affine=aff)
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = Student(len(stats[0]))
    batch = 16
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(
            0.002, epochs * (len(train[0]) // batch), end=0.0001
        ),
        weight_decay=0.002,
    )

    def loss(model, a, b, index):
        return paired_loss(model, z[a], z[b], index, labels[b])

    grad = nn.value_and_grad(net, loss)
    path = dest / "student.safetensors"
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        for order in np.split(rng.permutation(len(train[0])), len(train[0]) // batch):
            ix = mx.array(order.astype("i"))
            value, g = grad(net, *(v[ix] for v in train))
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state, value)
        score = float(loss(net, *val))
        if not np.isfinite(score):
            raise ValueError("Invalid validation score")
        history.append(score)
        if score < best:
            best, selected = score, epoch
            net.save_weights(str(path))
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                codec,
                epoch,
                float(value),
                score,
                best,
                time.monotonic() - start,
                flush=True,
            )
    net.load_weights(str(path))
    if abs(float(loss(net, *val)) - best) > 1e-5:
        raise ValueError("Best checkpoint replay failed")
    info = dict(
        codec=codec,
        seed=seed,
        epochs=epochs,
        selected=selected,
        validation=history,
        train_pairs=len(train[0]),
        val_pairs=len(val[0]),
        sha256=digest(path),
        norm_sha256=digest(dest / "norm.npz"),
        seconds=time.monotonic() - start,
    )
    (dest / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("codec", choices=CHANNELS)
    cli.add_argument(
        "--norm", type=Path, help="Existing Ideogram affine packing constants"
    )
    cli.add_argument("--epochs", type=int, default=40)
    args = cli.parse_args()
    aff = np.empty(0, dtype="f")
    if args.codec == "ideogram":
        with np.load(args.norm, allow_pickle=False) as f:
            aff = f["affine"]
        if aff.shape != (2, 128) or not (aff[1] > aff[0]).all():
            raise ValueError("Invalid packing constants")
    fit(args.root, args.dest, args.codec, aff, args.epochs)
