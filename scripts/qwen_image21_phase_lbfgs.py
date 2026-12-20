"""Offline latent registration on an opaque flat plane. Fit from decoded A only."""

import argparse
from collections import deque
import json
from pathlib import Path
import re
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_feature_teacher import field_loss
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_refine import aligned, contrast, support


def pick(loss, violations):
    """Keep the best feasible accepted iterate or report the smallest violation."""
    return (max(violations), loss)


def direction(g, history, initial):
    r, alphas = g.copy(), []
    for step, delta, rho in reversed(history):
        a = (step @ r) * rho
        alphas.append(a)
        r -= a * delta
    if history:
        step, delta, _ = history[-1]
        r *= (step @ delta) / (delta @ delta)
    else:
        r /= np.linalg.norm(r)
        r *= initial
    for (step, delta, rho), a in zip(history, reversed(alphas), strict=True):
        r += step * (a - rho * (delta @ r))
    return r


def minimize(objective, start, active, budget, initial):
    """Projected L-BFGS on active cells. Count failed Armijo evaluations too."""
    base = np.array(start, dtype=np.float32, copy=True)
    if (
        active.dtype != bool
        or active.shape != base.shape[:-1]
        or not active.any()
        or not np.isfinite(base).all()
        or type(budget) is not int
        or budget < 1
        or not np.isfinite(initial)
        or initial <= 0
    ):
        raise ValueError("Invalid solve bounds or mask")
    fg = mx.value_and_grad(objective)
    calls = updates = 0

    def evaluate(x):
        nonlocal calls
        base[active] = x.reshape(-1, base.shape[-1])
        (loss, violation), grad = fg(mx.array(base.copy()))
        mx.eval(loss, violation, grad)
        calls += 1
        value = float(loss)
        residual = np.asarray(violation).tolist()
        g = np.asarray(grad)[active].astype(float).ravel()
        if not (np.isfinite([value, *residual]).all() and np.isfinite(g).all()):
            raise ValueError("Nonfinite objective, violation or gradient")
        return value, g, residual

    history = deque(maxlen=10)
    x = base[active].astype(float).ravel()
    value, g, residual = evaluate(x)
    initial_loss = value
    best, chosen, at, deficits = pick(value, residual), x, calls, residual
    while calls < budget and np.linalg.norm(g) > 1e-12:
        r = direction(g, history, initial)
        slope = r @ g
        if not np.isfinite(slope) or slope <= 0:
            raise ValueError("Invalid search direction")
        scale = 1.0
        while calls < budget:
            xn = x - scale * r
            trial, grad, residual = evaluate(xn)
            if trial <= value - 1e-4 * scale * slope:
                step, delta = xn - x, grad - g
                curvature = delta @ step
                if curvature > 1e-12:
                    history.append((step, delta, 1.0 / curvature))
                x, value, g = xn, trial, grad
                updates += 1
                score = pick(trial, residual)
                if score < best:
                    best, chosen, at, deficits = score, x, calls, residual
                break
            scale *= 0.5
    base[active] = chosen.reshape(-1, base.shape[-1])
    return base, dict(
        loss=best[1],
        initial_loss=initial_loss,
        calls=calls,
        updates=updates,
        selected=at,
        feasible=best[0] == 0,
        violations=deficits,
    )


def geometry(rgb):
    """Derive a boundary band and enclosed plane from A, independent of color labels."""
    foreground = np.asarray(contrast(rgb))[0, ..., 0] > 0.1
    if (
        not foreground.any()
        or foreground[[0, -1]].any()
        or foreground[:, [0, -1]].any()
    ):
        raise ValueError("Expected an isolated object on a uniform plane")
    # Flood the plane from the outside using horizontal runs and vertical adjacency.
    exterior = np.zeros_like(foreground)
    pending = [(0, 0)]
    h, w = foreground.shape
    while pending:
        y, x = pending.pop()
        if foreground[y, x] or exterior[y, x]:
            continue
        row = foreground[y] | exterior[y]
        left = np.flatnonzero(row[:x])
        right = np.flatnonzero(row[x:])
        lo = int(left[-1]) + 1 if left.size else 0
        hi = int(right[0]) + x if right.size else w
        exterior[y, lo:hi] = True
        for yy in (y - 1, y + 1):
            if 0 <= yy < h:
                free = ~(foreground[yy, lo:hi] | exterior[yy, lo:hi])
                for pos in np.flatnonzero(free & ~np.r_[False, free[:-1]]):
                    pending.append((yy, lo + int(pos)))
    holes = ~foreground & ~exterior
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(foreground, 1), (3, 3))
    edge = windows.any((-2, -1)) & ~windows.all((-2, -1))
    return mx.array(np.stack([holes, edge], -1)[None].astype(np.float32))


def constraints(source, image, regions, dx, dy):
    """Positive shortfalls in opacity and localized RGB fidelity on the overlap."""
    a, b = aligned(source, image, dx, dy)
    bands = aligned(regions, regions, dx, dy)[0]
    error = mx.mean(mx.abs(a[..., :3] - b[..., :3]), -1, keepdims=True)
    local = mx.sum(bands * error, axis=(0, 1, 2)) / mx.maximum(
        1.0, mx.sum(bands, axis=(0, 1, 2))
    )
    alpha = mx.maximum(243 / 255 - image[..., 3], 0.0)
    deficit = mx.maximum(local - mx.array([0.035, 0.03]), 0.0)
    violations = mx.concatenate([mx.max(alpha).reshape(1), deficit])
    # Hinge terms are inactive on feasible poses. Bound selection is independent
    # of this smooth search surrogate.
    penalty = 0.012 * mx.sum(alpha * alpha) + 0.1 * mx.sum(deficit * deficit)
    return penalty, violations


def solve(decode, src, seed, dx, dy, mode, budget, initial):
    if mode not in ("bounds", "rgb"):
        raise ValueError("Unrecognized objective")
    if any(type(v) is not int or abs(v) > 190 for v in (dx, dy)) or not (dx or dy):
        raise ValueError("A nonzero integer move must leave room for both slopes")
    source = mx.clip(decode(mx.array(src[None])), 0, 1)
    rgb = source[..., :3]
    mask = np.asarray(support(rgb, dx, dy))[0, ..., 0]
    if seed[~mask].tobytes() != src[~mask].tobytes():
        raise ValueError("Warm start changed inactive tokens")
    weight = 0.1 + mx.minimum(contrast(rgb) * 4, 1)
    mx.eval(source, rgb, weight)
    bounded = mode == "bounds"
    if bounded and (source.shape[-1] != 4 or float(mx.min(source[..., 3])) < 240 / 255):
        raise ValueError("Opacity bounds require opaque RGBA input")
    regions = geometry(rgb) if bounded else None

    def objective(z):
        image = decode(z[None])
        loss = field_loss(rgb, image[..., :3], weight, dx, dy)
        if not bounded:
            return loss, mx.zeros((3,))
        penalty, violations = constraints(source, image, regions, dx, dy)
        return loss + penalty, violations

    result, info = minimize(objective, seed, mask, budget, initial)
    if not np.isfinite(result).all() or result[~mask].tobytes() != src[~mask].tobytes():
        raise ValueError("Invalid latent result")
    info["tokens"] = int(mask.sum())
    if not bounded:
        info.update(feasible=None, violations=None)
    return result, info


def run(a):
    rows = json.loads((a.root / "rows.json").read_text())
    by_key = {row["key"]: row for row in rows}
    keys = a.keys or list(by_key)
    if (
        len(rows) != len(by_key)
        or not keys
        or len(set(keys)) != len(keys)
        or any(k not in by_key or not re.fullmatch(r"[A-Za-z0-9_]+", k) for k in keys)
    ):
        raise ValueError("Invalid or duplicate keys")
    decode = decoder_for(a.codec, a.weights)
    a.dest.mkdir(parents=True, exist_ok=False)
    for key in keys:
        t = time.perf_counter()
        row = by_key[key]
        dx, dy = row["dx"], row["dy"]
        if row.get("rotation", 0):
            raise ValueError("Expected translation metadata")
        source = read_z(a.root / "z" / a.codec / (key + "_a.f32"), CHANNELS[a.codec])
        seed = read_z(a.seeds / (key + "_" + a.seed + ".f32"), CHANNELS[a.codec])
        result, log = solve(decode, source, seed, dx, dy, a.mode, a.calls, a.initial)
        result.astype("<f4", copy=False).tofile(a.dest / (key + "_" + a.mode + ".f32"))
        print(
            json.dumps(dict(key=key, seconds=time.perf_counter() - t, **log)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seeds", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("--seed", choices=["gated", "lbfgs", "rgb"], default="gated")
    p.add_argument("--mode", choices=["rgb", "bounds"], default="rgb")
    p.add_argument("--calls", type=int, default=32)
    p.add_argument("--initial", type=float, default=1.0)
    p.add_argument("--keys", nargs="+")
    run(p.parse_args())
