"""Invert transported decoder features into latent tokens for a frozen VAE."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_bench import elapsed, render
from qwen_image21_phase_carry import kernel_for
from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_refine import aligned, contrast, support
from qwen_image21_phase_tune import smooth


def moves(rows):
    """Require at least two overlapping samples per axis for the slope loss."""
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique moves")
    for r in rows:
        if (
            set(r) != {"key", "dx", "dy"}
            or not re.fullmatch(r"[a-zA-Z0-9_]+", r["key"])
            or any(type(r[a]) is not int or abs(r[a]) >= 191 for a in ("dx", "dy"))
            or (r["dx"] and r["dy"])
        ):
            raise ValueError("Expected only a key and integer axial displacement")
    return rows


def projection(kernel, basis, std):
    """Verify that the 32 train-set directions retain the RGB output filters."""
    taps = kernel[:3].reshape(27, -1)
    if (
        basis.shape != (taps.shape[1], 32)
        or std.shape != (32,)
        or not np.isfinite(std).all()
        or not (std > 0).all()
        or not np.allclose(basis.T @ basis, np.eye(32), atol=2e-6, rtol=0)
        or not np.allclose(taps @ basis @ basis.T, taps, atol=2e-6, rtol=0)
    ):
        raise ValueError("Incompatible decoder projection or channel scales")
    # The shared training mean cancels in every difference.
    return mx.array(basis / std)


def field_loss(source, dest, weight, dx, dy):
    """Translation via matched slices. Penalize hidden values and signed slopes."""
    target, actual = aligned(source, dest, dx, dy)
    w = aligned(weight, weight, dx, dy)[0]
    diff = actual - target
    values = mx.mean((smooth(diff) + 0.8 * mx.square(diff)) * w)
    slopes = mx.mean(smooth(diff[:, :, 1:] - diff[:, :, :-1]) * w[:, :, 1:])
    slopes += mx.mean(smooth(diff[:, 1:] - diff[:, :-1]) * w[:, 1:])
    return (values + 0.35 * slopes) / mx.mean(w)


def optimize(loss, source, prediction, mask, *, steps=32, lr=0.12):
    """Match the RGB teacher's Adam schedule. Keep an intermediate iterate."""
    if type(steps) is not int or steps <= 8 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive rate and a run beyond checkpoint 8")
    start = time.perf_counter()
    grad = mx.value_and_grad(loss)
    initial = z = mx.where(mask, prediction, source)
    first = second = 0.0
    for i in range(1, steps + 1):
        value, g = grad(z)
        if i == 1:
            before = float(value)
        if i == 9:
            at8 = value
        first = 0.9 * first + 0.1 * g
        second = 0.999 * second + 0.001 * g * g
        rate = lr * (0.05 + 0.95 * np.cos(0.5 * np.pi * (i - 1) / steps) ** 2)
        delta = (first / (1 - 0.9**i)) / (mx.sqrt(second / (1 - 0.999**i)) + 1e-8)
        z = mx.where(mask, z - float(rate) * delta, source)
        mx.eval(z, first, second)
        if i == 8:
            early, ms8 = z, elapsed(start)
    return initial, early, z, ms8, dict(before=before, after8=float(at8))


def run(root, parent, cache, codec, weights, exe):
    start = time.perf_counter()
    rows = moves(json.loads((root / "rows.json").read_text()))
    predict = load_predictor(parent, codec)
    decode = decoder_for(codec, weights)
    with np.load(cache / codec / "basis.npz") as params:
        proj = projection(kernel_for(decode, codec), params["basis"], params["std"])
    png = root / "png" / codec
    out = root / "out" / codec
    out.mkdir(parents=True, exist_ok=False)
    png.mkdir(parents=True, exist_ok=False)
    sources = {}
    cases = []
    for row in rows:
        z = read_z(root / "z" / codec / (row["key"] + "_a.f32"), CHANNELS[codec])
        digest = hashlib.sha256(z.tobytes()).hexdigest()
        if digest not in sources:
            t = time.perf_counter()
            x = mx.array(z[None])
            rgb, act = decode(x, return_features=True)
            ref = mx.clip(rgb[..., :3], 0, 1)
            field = mx.stop_gradient(act @ proj)
            weight = 0.1 + mx.minimum(contrast(ref) * 4.0, 1.0)
            mx.eval(field, weight)
            sources[digest] = (x, ref, field, weight, elapsed(t))
        cases.append((row, z, digest))
    setup = elapsed(start)
    start = time.perf_counter()
    with subprocess.Popen(
        [exe, codec, weights, png], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        try:
            if worker.stdout.readline() != b"READY\n":
                raise RuntimeError("Native VAE failed to initialize")
            native_setup = elapsed(start)
            for _ in range(2):
                render(worker, "warmup", cases[0][1])
            (png / "warmup.png").unlink()
            for row, z, digest in cases:
                key, dx, dy = row["key"], row["dx"], row["dy"]
                x, ref, field, weight, prep = sources[digest]
                bypass = (dx or dy) % (16 if codec == "qwen" else 8) == 0

                def loss(tokens):
                    _, features = decode(tokens, return_features=True)
                    return field_loss(field, features @ proj, weight, dx, dy)

                t = time.perf_counter()
                pred = predict(z, dx, dy)[1]
                if bypass:
                    initial = early = result = pred
                    ms8 = elapsed(t)
                    stats = {}
                else:
                    mask = support(ref, dx, dy)
                    prediction = mx.array(pred[None])
                    parent_ms = elapsed(t)
                    initial, early, result, opt8, stats = optimize(
                        loss, x, prediction, mask
                    )
                    ms8 = parent_ms + opt8
                final = np.asarray(result, dtype="<f4")
                ms32 = elapsed(t)
                native = render(worker, key + "_feature32", final)
                delivered = elapsed(t)
                intermediate = np.asarray(early, dtype="<f4")
                t = time.perf_counter()
                native8 = render(worker, key + "_feature8", intermediate)
                delivery8 = elapsed(t)
                if not bypass:
                    stats.update(after=float(loss(result)), tokens=int(mx.sum(mask)))
                    if not np.isfinite(list(stats.values())).all():
                        raise ValueError("Nonfinite objective")
                for arm, a in (
                    ("gated", initial),
                    ("feature8", intermediate),
                    ("feature32", final),
                ):
                    data = np.asarray(a, dtype="<f4")
                    if data.size != z.size or not np.isfinite(data).all():
                        raise ValueError("Invalid latent output")
                    data.tofile(out / f"{key}_{arm}.f32")
                print(
                    json.dumps(
                        dict(
                            key=key,
                            source=digest,
                            bypass=bypass,
                            setup_ms=setup,
                            native_setup_ms=native_setup,
                            prepare_ms=prep,
                            move8_ms=ms8,
                            move32_ms=ms32,
                            native8_ms=native8,
                            delivery8_ms=delivery8,
                            native32_ms=native,
                            png32_ms=delivered,
                            **stats,
                        )
                    ),
                    flush=True,
                )
        finally:
            worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Native worker failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("exe", type=Path)
    args = p.parse_args()
    run(args.root, args.parent, args.cache, args.codec, args.weights, args.exe)
