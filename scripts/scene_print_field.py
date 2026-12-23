"""Read and modify a local print field in two frozen VAE representations."""

import cv2
import numpy as np

from scene_print_packed import _grid, _patches


def fit_ridge(x, y, penalty=0.002):
    """A zero ink change must induce an exactly zero activation change."""
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += penalty * np.trace(gram) / len(gram)
    return np.linalg.solve(gram, x.T @ y).astype(np.float32)


def readout(samples):
    """Calibrate a signed ink score, with no access to RGB or spatial coordinates."""
    rng = np.random.default_rng(3903)
    x, y = [], []
    for features, dress, ink in samples:
        ids = rng.choice(np.flatnonzero(dress), 10000, replace=False)
        x.append(features.reshape(-1, features.shape[-1])[ids])
        y.append(ink.ravel()[ids])
    x = np.vstack(x).astype(float)
    y = np.concatenate(y).astype(float)
    mean = x.mean(0)
    w = fit_ridge(x - mean, y - y.mean())
    return w, float(y.mean() - mean @ w)


def detect(features, dress, model):
    w, b = model
    score = features @ w + np.float32(b)
    return np.where(dress, np.clip(score, 0, 1), 0)


def eroded(mask, radius=1):
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)).astype(bool)


def spots(score, dress):
    """Recover each small island and its local ellipse from spatial moments."""
    if score.shape != dress.shape or dress.dtype != bool or not np.isfinite(score).all():
        raise ValueError("Bad print field")
    raw = (score >= 0.5) & dress
    n, labels, stats, centers = cv2.connectedComponentsWithStats(raw.astype(np.uint8))
    inside = eroded(dress, 2)
    result = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not 6 <= area <= 155 or max(w, h) > 20:
            continue
        cx, cy = centers[i]
        if not inside[round(cy), round(cx)]:
            continue
        iy, ix = np.nonzero(labels[y : y + h, x : x + w] == i)
        offset = np.column_stack((ix + x - cx, iy + y - cy))
        # A filled disk has covariance r^2/4, including the pixel footprint.
        cov = 4 * (offset.T @ offset / area + np.eye(2) / 12)
        rx = np.sqrt(cov[0, 0])
        shear = cov[0, 1] / cov[0, 0]
        ry = np.sqrt(cov[1, 1] - cov[0, 1] * shear)
        if min(rx, ry) >= 0.8:
            result.append((cx, cy, rx, ry, shear, i))
    return np.asarray(result, float).reshape(-1, 6), labels


def neighbors(dots):
    """Mutual left/right links along approximately horizontal print rows."""
    if len(dots) < 2:
        return []
    x, y = dots[:, :2].T
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    allowed = (dx >= 8) & (dx < 43) & (abs(dy) <= np.minimum(8, 2 + 0.29 * dx))
    cost = np.where(allowed, dx + 2.2 * abs(dy), np.inf)
    left = cost.argmin(0)
    return [(i, int(j)) for i, j in enumerate(cost.argmin(1)) if left[j] == i and allowed[i, j]]


def midpoint(a, b, curved=True):
    """Interpolate cloth coordinates with tangents estimated from local print width."""
    x, y, rx, ry, k = (a[:5] + b[:5]) / 2
    dx, dy = b[:2] - a[:2]
    if not curved:
        return x, y, 3.5, 3.5, 0.0
    # Cubic Hermite value and derivative at half a period. The calibrated
    # source pitch is six radii. Bound tangent estimates on irregular prints.
    ux, vx = np.clip(6 * np.array([a[2], b[2]]), 0.45 * dx, 1.8 * dx)
    uy, vy = np.clip([ux * a[4], vx * b[4]], -6, 6)
    x += (ux - vx) / 8
    y += (uy - vy) / 8
    rx = (1.5 * dx - 0.25 * (ux + vx)) / 6
    k = np.clip((1.5 * dy - 0.25 * (uy + vy)) / (rx * 6), -0.45, 0.45)
    return x, y, np.clip(rx, 1.4, 6.6), ry, k


def stamp(canvas, ellipse):
    x, y, rx, ry, shear = ellipse
    margin = int(np.ceil(max(rx, ry + rx * abs(shear)))) + 1
    top, left = max(0, int(y) - margin), max(0, int(x) - margin)
    patch = canvas[top : int(y) + margin + 2, left : int(x) + margin + 2]
    yy, xx = np.indices(patch.shape)
    dx = xx + left - x
    dist = np.hypot(dx / rx, (yy + top - y - shear * dx) / ry)
    np.maximum(patch, np.clip((1 - dist) * min(rx, ry) + 0.5, 0, 1), out=patch)


def edits(score, dress):
    dots, labels = spots(score, dress)
    links = neighbors(dots)
    larger = np.zeros_like(score)
    dense = np.zeros_like(score)
    straight = np.zeros_like(score)
    for x, y, rx, ry, k, _ in dots:
        stamp(larger, (x, y, rx * 1.4, ry * 1.4, k))
    for i, j in links:
        stamp(dense, midpoint(dots[i], dots[j]))
        stamp(straight, midpoint(dots[i], dots[j], False))
    # Only remove alternating sites in observed chains, leaving isolated dots alone.
    depth = {}
    for i, j in sorted(links, key=lambda pair: dots[pair[0], 0]):
        depth[j] = depth.get(i, 0) + 1
    removed = [int(dots[i, 5]) for i, d in depth.items() if d % 2]
    erase = cv2.dilate(np.isin(labels, removed).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    changes = {
        key: np.maximum(frame - score, 0) * dress
        for key, frame in (("larger", larger), ("denser", dense), ("midpoint", straight))
    }
    changes["sparser"] = -score * erase
    return dots, links, changes


def window(delta, side, halo):
    """Sample equal subpixel phases around each native cell."""
    padded = np.pad(delta, halo)
    size = side + 2 * halo
    v = np.lib.stride_tricks.sliding_window_view(padded, (size, size))[::side, ::side]
    return v.reshape(-1, size * size)


def latent_writer(samples):
    xs, ys = [], []
    for before, after, change, dress in samples:
        delta = _grid(after) - _grid(before)
        side = 512 // len(delta)
        active = _patches(dress, side).mean(1) > 0.95
        xs.append(window(change, side, 2)[active])
        ys.append(delta.reshape(len(active), -1)[active])
    return fit_ridge(np.vstack(xs).astype(float), np.vstack(ys).astype(float), 0.15)


def write_latent(before, dress, change, writer):
    grid = _grid(before)
    side = 512 // len(grid)
    delta = window(change, side, 2) @ writer
    select = (_patches(dress, side).mean(1) > 0.95) & np.any(delta != 0, axis=1)
    target = grid.copy()
    rows = target.reshape(len(select), -1)
    rows[select] += delta[select]
    if rows[~select].tobytes() != grid.reshape(rows.shape)[~select].tobytes():
        raise ValueError("Inactive cells changed")
    if side == 8:
        target = target.reshape(32, 2, 32, 2, 32).transpose(0, 2, 1, 3, 4)
    return target.reshape(before.shape)


def stencil(change, active):
    return np.lib.stride_tricks.sliding_window_view(np.pad(change, 3), (7, 7))[active].reshape(
        -1, 49
    )


def feature_writer(samples):
    """Learn the local change of after-SiLU features from paired calibration prints."""
    xx, xy = np.zeros((49, 49)), 0
    for before, after, change, dress in samples:
        active = eroded(dress, 4) & (cv2.dilate(abs(change), np.ones((7, 7), np.uint8)) > 0)
        x = stencil(change, active).astype(float)
        xx += x.T @ x
        xy = xy + x.T @ (after[active] - before[active])
    xx.flat[::50] += np.trace(xx) / 49 * 0.01
    return np.linalg.solve(xx, xy).astype(np.float32)


def write_features(before, dress, change, writer):
    # The last convolution reads a 3x3 window. Keep its entire exterior
    # dependency cone untouched, including concavities and holes.
    active = eroded(dress) & (cv2.dilate(abs(change), np.ones((7, 7), np.uint8)) > 0)
    updated = before.copy()
    updated[active] += stencil(change, active) @ writer
    return updated, active
