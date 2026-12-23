"""Procedural, histogram-matched textile calibration images."""

import numpy as np


def render(mask: np.ndarray, layout: int, color: int, pattern: int) -> np.ndarray:
    """Render a 512px RGB stimulus. Color 0 is red, 1 blue; pattern 0 dots, 1 stripes."""
    mask = np.asarray(mask)
    if mask.shape != (512, 512) or mask.dtype != np.bool_:
        raise ValueError("mask must be a 512x512 boolean array")
    if layout not in (0, 1, 2) or color not in (0, 1) or pattern not in (0, 1):
        raise ValueError("invalid layout, color, or pattern")

    y, x = np.indices(mask.shape, dtype=np.float64)
    period = (27.0, 33.0, 23.0)[layout]
    phase = (0.17, 0.63, 0.39)[layout]
    # Shared smooth deformation makes the print follow the same folds.
    u = (x + 3.2 * np.sin(y / 37 + phase) + 2.1 * np.sin(x / 53)) / period + phase
    v = (y + 2.8 * np.sin(x / 45 - phase)) / period + phase * 0.7
    row = np.floor(v + 0.5)
    dx = (u + 0.5 * (row % 2) + 0.5) % 1 - 0.5
    dy = (v + 0.5) % 1 - 0.5
    distance = np.hypot(dx, dy) * period
    radius = period * 0.205
    # Four coverage steps antialias the dot boundary.
    dots = np.rint(np.clip(radius + 0.5 - distance, 0, 1) * 4).astype(np.uint8)

    light = (
        0.48 * np.cos(x / 24 + 0.8 * np.sin(y / 62) + phase * 5)
        + 0.25 * np.cos(x / 11 - y / 78)
        + 0.19 * np.cos(y / 88 + x / 110)
    )
    weave = 0.035 * np.cos(x * np.pi) + 0.025 * np.cos(y * np.pi)
    shade = np.rint(np.clip((light + weave + 1.05) / 2.1, 0, 1) * 31).astype(np.uint8)
    if pattern == 0:
        ink = dots
    else:
        # Reassign the dot coverage values in each shade bin by stripe rank.
        # This preserves the exact RGB multiset, including edge coverage.
        stripe_score = np.cos(2 * np.pi * (u + 0.22 * v))
        ink = np.zeros_like(dots)
        for level in range(32):
            indices = np.flatnonzero(mask & (shade == level))
            if not len(indices):
                continue
            order = np.argsort(stripe_score.ravel()[indices], kind="stable")
            ink.ravel()[indices[order]] = np.sort(dots.ravel()[indices])

    # All palette values depend only on the shade and coverage bins.
    levels = np.arange(32, dtype=np.float64)[:, None]
    base = np.rint(np.array([125, 28, 36]) + levels * np.array([3.0, 1.1, 1.2]))
    white = np.rint(np.array([178, 178, 178]) + levels * 2.2)
    alpha = np.arange(5, dtype=np.float64)[None, :, None] / 4
    palette = np.rint(base[:, None, :] * (1 - alpha) + white[:, None, :] * alpha).astype(np.uint8)
    if color == 1:
        palette = palette[:, :, ::-1]

    # The background is independent of all factors.
    bg = np.rint(205 + 6 * np.cos(x / 130) + 4 * np.sin(y / 100)).astype(np.uint8)
    result = np.repeat(bg[:, :, None], 3, axis=2)
    result[mask] = palette[shade[mask], ink[mask]]
    return result
