"""Fit matched source-phase and displacement-only latent correction students."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import warnings

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_student import (
    Student,
    active,
    correction_loss,
    design,
    digest,
    norm,
    packed,
    parent_hashes,
    prepare as prepare_source,
    training_data,
)

VARIANTS = ("phase", "displacement")
TAGS = 14


def signed_phase(d, stride):
    return int(np.sign(d)) * (abs(d) % stride)


def movement_scope(dx, dy):
    """Expose extrapolation status to callers displaying a slider result."""
    return "calibration-range" if max(abs(dx), abs(dy)) <= 15 else "out-of-distribution"


def tags(anchor, dx, dy, stride, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown variant")
    x, y = anchor
    coords = np.array([x, y, x + dx, y + dy], dtype="f")
    angle = coords * (2 * np.pi / stride)
    absolute = np.stack((np.sin(angle), np.cos(angle)), axis=-1).reshape(-1)
    if variant == "displacement":
        absolute = np.zeros_like(absolute)
    phase = np.array([signed_phase(d, stride) for d in (dx, dy)], dtype="f")
    theta = phase * (2 * np.pi / stride)
    return np.concatenate(
        (
            absolute,
            phase / stride,
            np.stack((np.sin(theta), np.cos(theta)), axis=-1).reshape(-1),
        )
    ).astype("f")


class CanonicalStudent(Student):
    def __init__(self, channels, width=96):
        super().__init__(channels, width)
        self.lift = nn.Linear(5 * channels + 8 + TAGS, width)


@dataclass(frozen=True)
class Source:
    z: np.ndarray
    y: np.ndarray
    x: np.ndarray

    @property
    def anchor(self):
        if not len(self.x):
            raise ValueError("No source foreground for object anchor")
        return float(self.x.mean()), float(self.y.mean())


def prepare(source, decode):
    """Decode once to establish the source-only object-space centroid."""
    state = prepare_source(source.copy(), decode)
    for data in (state.z, state.y, state.x):
        data.flags.writeable = False
    result = Source(state.z, state.y, state.x)
    _ = result.anchor
    return result


def inputs(state, base, dx, dy, stats, variant):
    stride = 8 if stats[2].size else 16
    x = design(state.z, base, dx, dy, stats)
    t = tags(state.anchor, dx, dy, stride, variant)
    return np.concatenate((x, np.broadcast_to(t, (*x.shape[:2], TAGS))), axis=-1)


def axis_move(state, dx, dy, parent, net, stats, variant):
    stride = 8 if stats[2].size else 16
    if not (dx or dy):
        return state.z
    pred = parent(state.z, dx, dy)[1]
    mask = active(state, dx, dy)[..., None]
    base = np.where(mask, pred, state.z)
    if not np.isfinite(base).all():
        raise ValueError("Nonfinite base")
    if (dx or dy) % stride == 0 or net is None:
        return base
    delta = packed(
        np.asarray(net(mx.array(inputs(state, base, dx, dy, stats, variant)[None]))[0])
    )
    result = np.where(mask, base + delta, state.z)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite correction")
    return result


def move(state, dx, dy, parent, net, stats, variant):
    """Evaluate an absolute slider pose from the immutable original source."""
    if not all(type(d) is int and abs(d) < 192 for d in (dx, dy)):
        raise ValueError("Expected integer displacement within the canvas")
    if variant not in VARIANTS:
        raise ValueError("Unknown variant")
    if not (
        (
            (state.x + dx >= 0)
            & (state.x + dx < 192)
            & (state.y + dy >= 0)
            & (state.y + dy < 192)
        ).any()
    ):
        raise ValueError("Object moved outside the canvas")
    if movement_scope(dx, dy) == "out-of-distribution":
        warnings.warn(
            "Displacement outside the trained range [-15, 15]",
            RuntimeWarning,
            stacklevel=2,
        )
    if dx and dy:
        intermediate = axis_move(state, dx, 0, parent, net, stats, variant)
        shifted = state.x + dx
        inside = (shifted >= 0) & (shifted < 192)
        mid = Source(intermediate, state.y[inside], shifted[inside])
        out = axis_move(mid, 0, dy, parent, net, stats, variant)
        return np.where(active(state, dx, dy)[..., None], out, state.z)
    return axis_move(state, dx, dy, parent, net, stats, variant)


def dataset(bank, codec, stats, decode, variant):
    train, val = training_data(bank, codec, stats)
    rows = json.loads((bank / "rows.json").read_text())
    stride = 8 if stats[2].size else 16
    anchors = []
    for row in rows:
        z = read_z(bank / "z" / codec / (row["key"] + "_a.f32"), CHANNELS[codec])
        anchors.append(
            tags(prepare(z, decode).anchor, row["dx"], row["dy"], stride, variant)
        )
    anchors = np.stack(anchors)

    def append(batch, t):
        x, y, mask = batch
        extra = mx.broadcast_to(mx.array(t)[:, None, None, :], (*x.shape[:3], TAGS))
        return mx.concatenate((x, extra), axis=-1), y, mask

    return append(train, anchors[:40]), append(val, anchors[40:])


def fit(bank, parent, dest, codec, weights, epochs=120, seed=719):
    if epochs < 1:
        raise ValueError("Expected positive epoch count")
    start = time.monotonic()
    stats = norm(parent, codec)
    decode = decoder_for(codec, weights)
    phase_data = dataset(bank, codec, stats, decode, "phase")
    for variant in VARIANTS:

        def matched(batch):
            x, y, mask = batch
            if variant == "displacement":
                x = mx.concatenate(
                    (
                        x[..., :-TAGS],
                        mx.zeros_like(x[..., -TAGS : -TAGS + 8]),
                        x[..., -TAGS + 8 :],
                    ),
                    axis=-1,
                )
            return x, y, mask

        tr, va = (matched(batch) for batch in phase_data)
        out = dest / codec / variant
        out.mkdir(parents=True, exist_ok=False)
        path = out / "student.safetensors"
        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        net = CanonicalStudent(len(stats[0]))
        opt = optim.AdamW(
            learning_rate=optim.cosine_decay(0.002, epochs * 5, end=0.0001),
            weight_decay=0.002,
        )

        def loss(model, x, y, mask):
            return correction_loss(model(x), y, mask)

        grad = nn.value_and_grad(net, loss)
        best = float(loss(net, *va))
        if abs(best - 1) > 1e-5:
            raise ValueError("Zero residual control failed")
        net.save_weights(str(path))
        selected, history = 0, []
        for epoch in range(1, epochs + 1):
            for ix in np.split(rng.permutation(40), 5):
                ii = mx.array(ix)
                value, g = grad(net, *(a[ii] for a in tr))
                g, _ = optim.clip_grad_norm(g, 1.0)
                opt.update(net, g)
                mx.eval(net.parameters(), opt.state, value)
            score = float(loss(net, *va))
            if not np.isfinite(score):
                raise ValueError("Nonfinite validation")
            history.append(score)
            if score < best:
                best, selected = score, epoch
                net.save_weights(str(path))
            if epoch in (1, 5, 10, 20, 40, 80, epochs):
                print(codec, variant, epoch, score, best, flush=True)
        net.load_weights(str(path))
        if abs(float(loss(net, *va)) - best) > 1e-5:
            raise ValueError("Checkpoint replay failed")
        mx.eval(net.parameters(), va[0])
        t = time.monotonic()
        for x in va[0]:
            mx.eval(net(x[None]))
        elapsed = time.monotonic() - t
        info = dict(
            codec=codec,
            variant=variant,
            parent=parent_hashes(parent, codec),
            seed=seed,
            epochs=epochs,
            validation=history,
            best=best,
            selected=selected,
            train_loss=float(loss(net, *tr)),
            inference_s_per_sample=elapsed / len(va[0]),
            sha256=digest(path),
            elapsed_s=time.monotonic() - start,
        )
        (out / "fit.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )


def load_student(parent, dest, codec, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown variant")
    out = dest / codec / variant
    info = json.loads((out / "fit.json").read_text())
    path = out / "student.safetensors"
    if (
        info["codec"] != codec
        or info["variant"] != variant
        or info["parent"] != parent_hashes(parent, codec)
        or info["sha256"] != digest(path)
    ):
        raise ValueError("Student or parent mismatch")
    stats = norm(parent, codec)
    net = CanonicalStudent(len(stats[0]))
    net.load_weights(str(path))
    mx.eval(net.parameters())
    return net, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "parent", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("--epochs", type=int, default=120)
    a = p.parse_args()
    fit(a.bank, a.parent, a.dest, a.codec, a.weights, a.epochs)
