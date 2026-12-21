"""Cross the exposed working joint with independent, opposite-looking face trim."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from hy_insert_panel import render as chassis
from hy_pivot_inputs import query

TRIMS = ("plain", "ring", "rails", "hidden")
BEARING = 29
GUIDE = 26


def contacts(hinge):
    """Body-frame points and normals on the visible circular race or straight ways."""
    if hinge:
        n = np.array([[0, -1], [0, 1], [0.8, 0.6], [-0.8, 0.6]])
        return n * BEARING, n
    p = np.array([(x, y) for x in (-21, 21) for y in (-GUIDE, GUIDE)])
    return p, np.column_stack((np.zeros(4), np.sign(p[:, 1])))


def axes(sites):
    v = np.subtract(sites[2], sites[1])
    c, s = v / np.linalg.norm(v)
    return np.array([[c, s], [-s, c]])


def render(layout, hinge, trim, *, seed_offset=7921):
    if trim not in TRIMS:
        raise ValueError("Unknown trim")
    # Use fresh poses and a common backing plate from the previous panel.
    background, sites = chassis("hidden", layout, True, seed_offset=seed_offset)
    cx, cy = sites[0]
    size = 58
    v = (np.arange(4 * size + 2, dtype=np.float32) + 0.5) / 2 - size - 0.5
    u, v = np.meshgrid(v, v)
    x, y = axes(sites).astype(np.float32) @ np.stack((u, v)).reshape(2, -1)
    x, y = x.reshape(u.shape), y.reshape(v.shape)
    r = np.hypot(x, y)
    ink = background[sites[2][1], sites[2][0]].astype(float)
    steel = np.array([186, 198, 203])
    dark = np.array([21, 30, 38])
    base = np.array([82, 102, 113])
    light = -0.38 * u - 0.58 * v
    rgb = np.zeros((*r.shape, 3), float)

    def paint(mask, color, shade=0):
        rgb[mask] = color + np.broadcast_to(shade, r.shape)[mask, None]

    def box(a, b, w, h, c=1.5):
        return (
            np.hypot(
                np.maximum(0, abs(x - a) - w + c), np.maximum(0, abs(y - b) - h + c)
            )
            <= c
        )

    def screw(a, b, radius):
        d = np.hypot(x - a, y - b)
        paint(d <= radius + 1, dark)
        paint(d <= radius, steel, light + (y - b) * 3)
        paint(d <= radius * 0.49, dark)

    # A stationary back plate is shared. Trim never paints over a running surface.
    cover = box(0, 0, 44, 40, 8)
    paint(cover, dark)
    paint(box(0, 0, 42, 38, 7), base, light - 22)
    if trim == "hidden":
        paint(box(0, 0, 41, 37, 6), base, light)
        for a in (-32, 32):
            for b in (-28, 28):
                screw(a, b, 3)
    elif hinge:
        paint(r <= 37, dark)
        paint(r <= 35, steel, light + 12 * np.cos(r * 1.4))
        paint(r <= BEARING + 1.5, dark)
        paint(r <= BEARING - 1.5, ink, light)
        for a in (-1, 1):
            for b in (-1, 1):
                screw(a * 23, b * 23, 2.4)
    else:
        paint(box(0, 0, 33, GUIDE, 2), dark)
        paint(box(0, 0, 31, GUIDE - 1.5, 1.5), ink, light)
        for sign in [-1, 1]:
            a = sign * (GUIDE + 5.5)
            paint(box(0, a, 42, 6.5), dark)
            paint(box(0, a, 40, 4), steel, light - 4 * (y - a))
            for b in (-35, 35):
                screw(b, a, 2.3)
    if trim == "ring":
        paint(r <= 20, dark)
        paint(r <= 18.5, steel, light + 14 * np.cos(r))
        paint(r <= 13, dark)
        paint(r <= 11, ink, light)
    elif trim == "rails":
        for a in (-12, 12):
            paint(box(0, a, 17.5, 4.5), dark)
            paint(box(0, a, 16, 3, 1), steel, light - 6 * (y - a))
    screw(0, 0, 6.5)
    # Composite the oversampled fixture against the same already-rendered backing.
    region = background[cy - size : cy + size + 1, cx - size : cx + size + 1]
    source = region.repeat(2, 0).repeat(2, 1)
    rgb[~cover] = source[~cover]
    region[:] = cv2.resize(
        np.clip(rgb, 0, 255).astype(np.uint8),
        region.shape[:2],
        interpolation=cv2.INTER_AREA,
    )
    return background, sites


def build(root, *, holdout=False):
    folder = root.resolve() / "frames"
    folder.mkdir(parents=True, exist_ok=False)
    queries, sites, labels = {}, {}, []
    for i in range(8):
        for trim in ("misleading",) if holdout else TRIMS:
            keys = []
            for hinge in (True, False):
                if holdout:
                    image, points = render(
                        i, hinge, "rails" if hinge else "ring", seed_offset=31789
                    )
                else:
                    image, points = render(i, hinge, trim)
                job = query(image, points[0], folder)
                key = hashlib.sha256(
                    json.dumps(job, sort_keys=True).encode()
                ).hexdigest()[:16]
                keys.append(key)
                queries[key] = job
                sites[key] = points
            labels.append(dict(layout=i, trim=trim, keys=keys))
    if len(queries) != (16 if holdout else 56):
        raise ValueError("Incorrect number of unique stills")
    for name, value in (("queries", queries), ("labels", labels), ("sites", sites)):
        (root / f"{name}.json").write_text(
            json.dumps(value, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Build only new misleading pairs for replication",
    )
    args = parser.parse_args()
    build(args.root, holdout=args.holdout)
