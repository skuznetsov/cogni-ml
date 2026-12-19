"""Distill the frozen source-alignment solver into a single latent residual pass."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_phase_bank import schedule
from qwen_image21_phase_fit import CHANNELS, read_z, unpack
from qwen_image21_phase_refine import contrast


def lattice(z, affine):
    return unpack(z, affine) if affine.size else z


def physical(v):
    """Reorder packed residuals without translating or rescaling any components."""
    if v.shape[-1] == 64:
        return v
    return v.reshape(12, 12, 2, 2, 32).transpose(0, 2, 1, 3, 4).reshape(24, 24, 32)


def packed(v):
    if v.shape[-1] == 64:
        return v
    return v.reshape(12, 2, 12, 2, 32).transpose(0, 2, 1, 3, 4).reshape(12, 12, 128)


def features(source, base, dx, dy, stride):
    """Native-lattice inputs from the current source and the frozen predictor."""
    cells, phase = divmod(dx or dy, stride)
    axis = 1 if dx else 0
    idx = np.arange(source.shape[axis]) - cells
    a, b = (source.take(idx - d, axis=axis, mode="clip") for d in (0, 1))
    lin = a + (phase / stride) * (b - a)
    p = 2 * np.pi * phase / stride
    tags = np.array(
        [
            dx / 16,
            dy / 16,
            float(dx != 0),
            float(dy != 0),
            np.sin(p),
            np.cos(p),
            phase / stride,
            1.0,
        ],
        dtype="f",
    )
    return np.concatenate(
        [
            source,
            base,
            lin,
            base - lin,
            source - base,
            np.broadcast_to(tags, (*source.shape[:2], 8)),
        ],
        axis=-1,
    )


class Student(nn.Module):
    """Shared per-axis head with two depthwise spatial mixing blocks."""

    def __init__(self, channels, width=96):
        super().__init__()
        self.lift = nn.Linear(5 * channels + 8, width)
        self.spatial = [
            nn.Conv2d(width, width, 3, padding=1, groups=width) for _ in range(2)
        ]
        self.layers = [nn.Linear(width, width) for _ in range(2)]
        self.out = nn.Linear(width, channels)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)

    def __call__(self, x):
        h = self.lift(x)
        for conv, mix in zip(self.spatial, self.layers):
            h = h + mix(nn.silu(h + conv(h)))
        return self.out(h)


def correction_loss(predicted, target, mask):
    """Mean per-example relative squared error, with zero update scoring one."""
    a = mx.sum(mx.square(predicted - target) * mask, axis=(1, 2, 3))
    b = mx.sum(mx.square(target) * mask, axis=(1, 2, 3))
    return mx.mean(a / mx.maximum(b, 1e-10))


@dataclass(frozen=True)
class Source:
    z: np.ndarray
    y: np.ndarray
    x: np.ndarray


def prepare(source, decode):
    """Compute the teacher's foreground coordinates once when opening a source."""
    rgb = mx.clip(decode(mx.array(source[None]))[..., :3], 0, 1)
    if rgb.shape != (1, 192, 192, 3):
        raise ValueError("Expected 192px source")
    _, y, x, _ = np.nonzero(np.asarray(contrast(rgb)) > 0.10)
    return Source(source, y, x)


def active(state, dx, dy):
    cells = np.zeros((12, 12), bool)
    for x, y in ((state.x, state.y), (state.x + dx, state.y + dy)):
        inside = (x >= 0) & (y >= 0) & (x < 192) & (y < 192)
        cells[y[inside] // 16, x[inside] // 16] = True
    return np.lib.stride_tricks.sliding_window_view(np.pad(cells, 1), (3, 3)).any(
        axis=(-1, -2)
    )


def design(source, base, dx, dy, stats):
    mean, std, aff = stats
    a = (lattice(source, aff) - mean) / std
    b = (lattice(base, aff) - mean) / std
    return features(a, b, dx, dy, 8 if aff.size else 16)


def move(state, dx, dy, parent, net, stats):
    if (dx and dy) or type(dx) is not int or type(dy) is not int:
        raise ValueError("Only integral axis moves are supported")
    src = state.z
    stride = 8 if stats[2].size else 16
    if (dx or dy) % stride == 0:
        result = parent(src, dx, dy)[1]
        return result, result
    if abs(dx or dy) > 15:
        raise ValueError("Fractional step outside the training range")
    pred = parent(src, dx, dy)[1]
    mask = active(state, dx, dy)[..., None]
    base = np.where(mask, pred, src)
    x = design(src, base, dx, dy, stats)
    delta = packed(np.asarray(net(mx.array(x[None]))[0]))
    result = np.where(mask, base + delta, src)
    if not np.isfinite(result).all():
        raise ValueError("Invalid student correction")
    return base, result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent_hashes(parent, codec):
    return {
        name: digest(parent / codec / name)
        for name in ("norm.npz", "x.safetensors", "y.safetensors")
    }


def norm(parent, codec):
    with np.load(parent / codec / "norm.npz", allow_pickle=False) as f:
        return tuple(f[k] for k in ("mean", "std", "affine"))


def training_data(bank, codec, stats):
    rows = json.loads((bank / "rows.json").read_text())
    logs = [json.loads(s) for s in (bank / "teacher.log").read_text().splitlines()]
    samples = []
    for row, expected, log in zip(rows, schedule(codec), logs, strict=True):
        if (
            any(row[k] != v for k, v in expected.items())
            or log["key"] != expected["key"]
        ):
            raise ValueError("Unexpected teacher schedule")
        key = row["key"]
        source = bank / "z" / codec / (key + "_a.f32")
        if digest(source) != row["sha256"]:
            raise ValueError("Changed calibration input")
        z = read_z(source, CHANNELS[codec])
        base, teacher = [
            read_z(
                bank / "out" / codec / (key + "_" + suffix + ".f32"), CHANNELS[codec]
            )
            for suffix in ("gated", "refined")
        ]
        mask = (base != z).any(-1)
        if (
            mask.sum() != log["tokens"]
            or teacher[~mask].tobytes() != z[~mask].tobytes()
            or np.array_equal(base, teacher)
        ):
            raise ValueError("Teacher update mismatches support")
        x = design(z, base, row["dx"], row["dy"], stats)
        y = physical(teacher - base)
        if y.shape[0] == 24:
            mask = mask.repeat(2, 0).repeat(2, 1)
        samples.append((x, y, mask[..., None]))
    return tuple(
        [mx.array(np.stack(values)) for values in zip(*samples[sl])]
        for sl in (slice(40), slice(40, None))
    )


def fit(bank, parent, dest, codec, epochs=120, seed=719, network=Student):
    start = time.monotonic()
    stats = norm(parent, codec)
    train, val = training_data(bank, codec, stats)
    dest = dest / codec
    dest.mkdir(parents=True, exist_ok=False)
    weights = dest / "student.safetensors"
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = network(len(stats[0]))
    batch = 8
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.002, epochs * 5, end=0.0001),
        weight_decay=0.002,
    )

    def loss(model, x, y, mask):
        return correction_loss(model(x), y, mask)

    def validate():
        return float(loss(net, *val))

    grad = nn.value_and_grad(net, loss)
    best = validate()
    if abs(best - 1) > 1e-5:
        raise ValueError("Zero residual control failed")
    history = []
    selected = 0
    for epoch in range(1, epochs + 1):
        for idx in np.split(rng.permutation(40), 40 // batch):
            ii = mx.array(idx)
            value, g = grad(net, *(a[ii] for a in train))
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state, value)
        score = validate()
        if not np.isfinite(score):
            raise ValueError("Nonfinite checkpoint")
        if score < best:
            best, selected = score, epoch
            net.save_weights(str(weights))
        history.append(score)
        if epoch in (1, 5, 10, 20, 40, 80, epochs):
            print(codec, epoch, "val", score, "best", best, "at", selected, flush=True)
    if not selected:
        raise ValueError("No checkpoint improved over zero on calibration validation")
    net.load_weights(str(weights))
    if abs(validate() - best) > 1e-5:
        raise ValueError("Checkpoint replay failed")
    info = dict(
        codec=codec,
        parent=parent_hashes(parent, codec),
        network=network.__name__,
        seed=seed,
        epochs=epochs,
        validation=history,
        train_loss=float(loss(net, *train)),
        selected=selected,
        best=best,
        sha256=digest(weights),
        elapsed_s=time.monotonic() - start,
    )
    (dest / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info


def load_student(parent, dest, codec, network=Student):
    info = json.loads((dest / codec / "fit.json").read_text())
    f = dest / codec / "student.safetensors"
    if (
        info.get("network", "Student") != network.__name__
        or info["codec"] != codec
        or info["parent"] != parent_hashes(parent, codec)
        or digest(f) != info["sha256"]
    ):
        raise ValueError("Student or parent mismatch")
    stats = norm(parent, codec)
    net = network(len(stats[0]))
    net.load_weights(str(f))
    mx.eval(net.parameters())
    return net, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    a = p.parse_args()
    fit(a.bank, a.parent, a.dest, a.codec)
