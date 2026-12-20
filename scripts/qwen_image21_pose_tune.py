"""Fine-tune direct pose predictions through a frozen decoder on training pairs."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from PIL import Image

from qwen_image21_phase_student import digest
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_pose_student import (
    crop,
    field_indices,
    fold,
    local,
    checked_rows,
    patch,
    load,
)


def place(values, source, top, left, stats):
    """Insert a normalized prediction in A. Leave the other 80 tokens untouched."""
    mean, std, aff = stats
    v = values * std + mean
    if v.shape[-1] == 32:
        v = fold(v, 2) * (aff[1] - aff[0]) + aff[0]
    mid = mx.concatenate(
        [source[:, top : top + 8, :left], v, source[:, top : top + 8, left + 8 :]],
        axis=2,
    )
    return mx.concatenate([source[:, :top], mid, source[:, top + 8 :]], axis=1)


def weights(row, mask, marks):
    """Use extra weight on the narrow engraving, mark masks and opening in B."""
    y, x = np.mgrid[:192, :192]
    x, y = x - row["b"]["x"], y - row["b"]["y"]
    if row["rotation"] == 90:
        x, y = y, -1 - x
    strip = (x >= -21) & (x < -19) & (y >= -13) & (y < 13)
    ring = (x + 0.5 - 23) ** 2 + (y + 0.5 + 10) ** 2 < 6**2
    if strip.sum() != 52 or not np.all(mask[strip, 2] > 0.95):
        raise ValueError("Invalid engraving geometry")
    return (1 + 6 * mask[..., 2] + 46 * marks.max(-1) + 65 * strip + 40 * ring).astype(
        "f"
    )


def example(root, row, codec, stats):
    key = row["key"]
    zroot = root / "z" / codec
    za = read_z(zroot / (row["source"] + "_a.f32"), CHANNELS[codec])
    zb = read_z(zroot / (key + "_b.f32"), CHANNELS[codec])

    def rgb(path):
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype="f") / 255

    image = rgb(root / "oracle" / (key + "_b.png"))
    weight = weights(
        row,
        rgb(root / "masks" / (key + "_b.png")),
        rgb(root / "masks" / (key + "_marks.png")),
    )
    indices = field_indices(local(row["a"]), local(row["b"]), row["rotation"])
    arrays = (
        za,
        patch(za, row["a"], stats),
        indices,
        patch(zb, row["b"], stats),
        image,
        weight[..., None],
    )
    return (*[mx.array(v[None]) for v in arrays], *crop(row["b"]))


def tune(root, base, out, codec, path, epochs=1):
    from qwen_image21_finetune_yale import decoder_for

    if epochs < 1:
        raise ValueError("Expected positive epoch count")
    began = time.monotonic()
    net, stats = load(base, codec)
    decoder = decoder_for(codec, path)
    rows = checked_rows(root, False)
    train = [example(root, r, codec, stats) for r in rows if r["split"] == "train"]
    valid = [
        example(root, r, codec, stats)
        for r in rows
        if r["split"] == "val" and r["key"].endswith("d" + str(r["identity"] % 4))
    ]
    if len(train) != 256 or len(valid) != 8:
        raise ValueError("Incomplete tuning split")
    constants = tuple(map(mx.array, stats))
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "norm.npz", mean=stats[0], std=stats[1], affine=stats[2])
    checkpoint = out / "student.safetensors"

    def loss(model, za, x, index, target, image, w, y, x0):
        pred, _ = model(x, index)
        full = place(pred, za, y, x0, constants)
        pixels = decoder(full)
        rgb = pixels[..., :3]
        delta = rgb - image
        color = mx.mean(w * mx.sqrt(mx.square(delta) + 1.0e-5))
        slopes = mx.mean(w[:, 1:] * mx.abs(delta[:, 1:] - delta[:, :-1])) + mx.mean(
            w[:, :, 1:] * mx.abs(delta[:, :, 1:] - delta[:, :, :-1])
        )
        alpha = 0
        if pixels.shape[-1] == 4:
            alpha = 3 * mx.mean(
                mx.maximum(0.0, 0.995 - pixels[..., 3])
            ) + 0.04 * mx.maximum(0.0, 0.96 - mx.min(pixels[..., 3]))
        return color + 0.23 * slopes + alpha + 0.12 * mx.mean(mx.square(pred - target))

    rng = np.random.default_rng(439)

    def validate():
        score = float(np.mean([float(loss(net, *item)) for item in valid]))
        if not np.isfinite(score):
            raise ValueError("Nonfinite decoder loss")
        return score

    initial = best = validate()
    net.save_weights(str(checkpoint))
    print(codec, 0, initial, time.monotonic() - began, flush=True)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.00016, epochs * len(train), end=0.000015),
        weight_decay=0.001,
    )
    grad = nn.value_and_grad(net, loss)
    it = selected = 0
    history = [initial]
    for _ in range(epochs):
        for i in rng.permutation(len(train)):
            it += 1
            value, g = grad(net, *train[i])
            g, norm = optim.clip_grad_norm(g, 0.5)
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state, value, norm)
            if not (
                np.isfinite(float(value))
                and np.isfinite(float(norm))
                and float(norm) > 0
            ):
                raise ValueError("Invalid decoder gradient")
            if it % 64 == 0:
                score = validate()
                history.append(score)
                if score < best:
                    best, selected = score, it
                    net.save_weights(str(checkpoint))
                print(codec, it, score, best, time.monotonic() - began, flush=True)
    net.load_weights(str(checkpoint))
    if abs(validate() - best) > 1e-5:
        raise ValueError("Tuned replay mismatch")
    info = dict(
        codec=codec,
        base=digest(base / "student.safetensors"),
        sha256=digest(checkpoint),
        norm_sha256=digest(out / "norm.npz"),
        epochs=epochs,
        updates=it,
        validation=history,
        selected=selected,
        seconds=time.monotonic() - began,
    )
    (out / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    a = p.parse_args()
    tune(a.root, a.base, a.out, a.codec, a.weights, a.epochs)
