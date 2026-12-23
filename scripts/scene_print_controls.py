"""Folded polka-dot dress stimuli for spatial print editing controls."""

import numpy as np
from PIL import Image, ImageDraw

from scene_dot_controls import silhouette


def _cloth_coordinates(x, y, layout, flat):
    # The same coordinate system is used for every print mode in a layout.
    phase = (0.0, 0.65, 1.6, 2.75)[layout]
    if flat:
        return x + phase * 21, y + phase * 18 * 0.7

    # Stronger folds below the waist compress horizontal print spacing.
    t = np.clip((y - 185) / 105, 0, 1)
    skirt = t * t * (3 - 2 * t)
    u = (
        x
        + (1.5 + 6.5 * skirt) * np.sin((x - 256) / 13 + 0.32 * np.sin(y / 54) + phase)
        + 3 * np.sin(y / 36 + phase)
        + phase * 21
    )
    v = (
        y
        + 3.8 * np.sin((x - 256) / 24 + y / 74 + phase)
        + 2.5 * np.sin(x / 52 - y / 89 + phase)
        + phase * 18 * 0.7
    )
    return u, v


def _background(x, y):
    # A stationary bag provides a visible distractor at the right edge.
    wall = np.rint(209 + 5 * np.cos(x / 145) + 4 * np.sin(y / 110)).astype(np.uint8)
    rgb = np.stack((wall + 5, wall, wall - 4), axis=2)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.arc((470, 145, 546, 250), 175, 355, fill=(29, 97, 102), width=5)
    draw.line([(473, 198), (468, 222)], fill=(29, 97, 102), width=5)
    draw.polygon(
        [(468, 212), (517, 215), (526, 283), (473, 290), (464, 281)],
        fill=(15, 113, 120),
        outline=(19, 77, 83),
    )
    draw.line([(470, 220), (466, 278), (474, 286)], fill=(30, 88, 94), width=2)
    return np.asarray(image).copy()


def render(original_mask, layout, mode="source"):
    """Return RGB, dress mask, and print mask. Flat is the dense unwarped control."""
    if layout not in (0, 1, 2, 3) or mode not in ("source", "larger", "denser", "flat"):
        raise ValueError("invalid layout or mode")
    mask = silhouette(original_mask, layout)
    if not mask.any():
        raise ValueError("dress mask must be nonempty")

    y, x = np.indices(mask.shape, dtype=float)
    u, v = _cloth_coordinates(x, y, layout, mode == "flat")
    row = np.floor(v / 18 + 0.5)
    dy = v - row * 18
    # Halving the horizontal pitch inserts the midpoint of each original pair.
    pitch = 10.5 if mode in ("denser", "flat") else 21.0
    dx = (u + (row % 2) * 10.5 + pitch / 2) % pitch - pitch / 2
    radius = 3.5 * (1.4 if mode == "larger" else 1.0)
    dots = mask & (dx * dx + dy * dy <= radius * radius)

    # Lighting is independent of print mode, including the flat control.
    phase = (0.0, 0.65, 1.6, 2.75)[layout]
    t = np.clip((y - 185) / 105, 0, 1)
    skirt = t * t * (3 - 2 * t)
    fold = np.cos((x - 256) / 13 + 0.32 * np.sin(y / 54) + phase)
    light = np.clip(
        0.45 * np.cos(x / 31 + 0.6 * np.sin(y / 66) + phase)
        + 0.20 * np.cos(x / 12 - y / 83)
        + 0.45 * skirt * fold,
        -1,
        1,
    )
    red = np.stack((229 + 42 * light, 5 + 5 * light, 26 + 12 * light), axis=2)
    white = np.stack((241 + 12 * light, 216 + 15 * light, 202 + 16 * light), axis=2)
    rgb = _background(x, y)
    rgb[mask] = np.rint(red[mask]).clip(0, 255).astype(np.uint8)
    rgb[dots] = np.rint(white[dots]).clip(0, 255).astype(np.uint8)
    return rgb, mask, dots
