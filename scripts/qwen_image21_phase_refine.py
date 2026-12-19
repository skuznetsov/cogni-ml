"""Optional source-only registration in latent space for rigid motion on a flat plane."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_tune import smooth


def aligned(source, destination, dx, dy):
    """Overlapping coordinates only, with source[i] matched to destination[i+d]."""
    h, w = source.shape[1:3]
    if source.shape != destination.shape or abs(dx) >= w or abs(dy) >= h:
        raise ValueError("Expected overlapping, equally sized images")
    src = source[:, max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
    dst = destination[:, max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
    return src, dst


def contrast(rgb):
    # The calibration and test planes are uniform with an exposed top edge.
    color = mx.mean(rgb[:, :8], axis=(1, 2), keepdims=True)
    return mx.max(mx.abs(rgb - color), axis=-1, keepdims=True)


def support(rgb, dx, dy):
    """Identify active tokens from the source, plus destination and a one-token ring."""
    if rgb.shape != (1, 192, 192, 3):
        raise ValueError("Expected a single 192px RGB decode")
    _, y, x, _ = np.nonzero(np.asarray(contrast(rgb)) > 0.10)
    active = np.zeros((12, 12), dtype=bool)
    for u, v in ((x, y), (x + dx, y + dy)):
        inside = (u >= 0) & (v >= 0) & (u < 192) & (v < 192)
        active[v[inside] // 16, u[inside] // 16] = True
    grid = np.pad(active, 1)
    halo = np.lib.stride_tricks.sliding_window_view(grid, (3, 3)).any(axis=(-1, -2))
    return mx.array(halo[None, ..., None])


def refine(decode, source, prediction, dx, dy, steps, lr, *, detail=False):
    """Optimize tokens once per move. No RGB is written or fed to an encoder."""
    if not (steps > 0 and np.isfinite(lr) and lr > 0):
        raise ValueError("Invalid optimization budget")
    reference = mx.stop_gradient(mx.clip(decode(source)[..., :3], 0, 1))
    mask = support(reference, dx, dy)
    initial = mx.where(mask, prediction, source)
    weight = 0.1 + mx.minimum(contrast(reference) * 4.0, 1.0)
    weight = aligned(weight, weight, dx, dy)[0]

    if detail:
        from qwen_image21_phase_frequency import bands, errors

        fixed = mx.stop_gradient(bands(aligned(reference, reference, dx, dy)[0]))
        mx.eval(fixed)

    def objective(z):
        target, rendered = aligned(reference, decode(z)[..., :3], dx, dy)
        diff = rendered - target
        color = mx.mean((smooth(diff) + 0.8 * mx.square(diff)) * weight)
        dx_error = diff[:, :, 1:] - diff[:, :, :-1]
        dy_error = diff[:, 1:] - diff[:, :-1]
        slopes = mx.mean(smooth(dx_error) * weight[:, :, 1:]) + mx.mean(
            smooth(dy_error) * weight[:, 1:]
        )
        loss = (color + 0.35 * slopes) / mx.mean(weight)
        if detail:
            spectrum = errors(bands(rendered), fixed)
            loss = loss + mx.mean(spectrum @ mx.array([0.30, 0.25]))
        return loss

    grad = mx.value_and_grad(objective)
    z = initial
    first = second = 0.0
    for i in range(1, steps + 1):
        value, g = grad(z)
        if i == 1:
            before = float(value)
        first = 0.9 * first + 0.1 * g
        second = 0.999 * second + 0.001 * g * g
        rate = lr * (0.05 + 0.95 * np.cos(0.5 * np.pi * (i - 1) / steps) ** 2)
        delta = (first / (1 - 0.9**i)) / (mx.sqrt(second / (1 - 0.999**i)) + 1e-8)
        z = mx.where(mask, z - float(rate) * delta, source)
        mx.eval(z, first, second)
    after = float(objective(z))
    if not np.isfinite([before, after]).all():
        raise ValueError("Nonfinite latent correction")
    return initial, z, dict(before=before, after=after, tokens=int(mx.sum(mask)))


def run(root, tuned, codec, weights, steps, lr):
    predict = load_predictor(tuned, codec)
    decode = decoder_for(codec, weights)
    target = root / "out" / codec
    target.mkdir(parents=True, exist_ok=True)
    for r in json.loads((root / "rows.json").read_text()):
        key, dx, dy = r["key"], r["dx"], r["dy"]
        if not key.replace("_", "").isalnum() or (dx and dy):
            raise ValueError("Expected a named axis move")
        source = read_z(root / "z" / codec / (key + "_a.f32"), CHANNELS[codec])
        started = time.monotonic()
        pred = predict(source, dx, dy)[1]
        if (dx or dy) % (16 if codec == "qwen" else 8) == 0:
            a = b = pred
            stats = dict(bypass=True)
        else:
            a, b, stats = refine(
                decode, mx.array(source[None]), mx.array(pred[None]), dx, dy, steps, lr
            )
        for suffix, z in (("gated", a), ("refined", b)):
            np.asarray(z, dtype="<f4").tofile(target / f"{key}_{suffix}.f32")
        print(
            json.dumps(dict(key=key, seconds=time.monotonic() - started, **stats)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tuned", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.12)
    args = p.parse_args()
    run(args.root, args.tuned, args.codec, args.weights, args.steps, args.lr)
