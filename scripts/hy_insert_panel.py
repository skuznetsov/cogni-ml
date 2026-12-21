"""One still per interchangeable insert. The pair key stays outside the encoder."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from hy_pivot_inputs import query

GROUPS = ("reference", "new", "cap", "finish", "insert", "hidden")


def render(group, layout, hinge, *, seed_offset=0):
    """Return an RGB test fixture and five measurement sites in image coordinates."""
    if group not in GROUPS or layout not in range(8):
        raise ValueError("Unknown fixture")
    ref = group == "reference"
    rng = np.random.default_rng(50219 + layout + 100 * ref + seed_offset)
    cx, cy = map(int, rng.integers([116, 98], [141, 122]))
    angle = np.deg2rad((-29, -20, -13, -4, 5, 12, 21, 28)[layout] + rng.uniform(-3, 3))
    c, s = np.cos(angle), np.sin(angle)

    def point(x, y):
        return [round(cx + c * x - s * y), round(cy + s * x + c * y)]

    sites = [point(*p) for p in [(0, 0), (-60, 0), (60, 0), (0, 52), (0, 90)]]
    v = (np.arange(512, dtype=np.float32) + 0.5) / 2 - 0.5
    u, v = np.meshgrid(v - cx, v - cy)
    x, y = c * u + s * v, c * v - s * u
    r = np.hypot(x, y)
    flip = group == "finish"
    light = (1 if flip else -1) * (0.7 * u + 0.9 * v)
    grain = rng.normal(0, 1.7, r.shape)

    def paint(mask, color, shade=0):
        rgb[mask] = color + np.broadcast_to(shade, r.shape)[mask, None]

    def box(a, b, w, h, corner=2):
        dx, dy = (
            np.maximum(abs(x - a) - w + corner, 0),
            np.maximum(abs(y - b) - h + corner, 0),
        )
        return np.hypot(dx, dy) <= corner

    def bolt(a, b, size):
        d = np.hypot(x - a, y - b)
        paint(d <= size + 1, dark)
        paint(d <= size, steel, 27 * (d / size) ** 2 + (y - b) * 3)
        paint(d <= 0.45 * size, dark)

    dark = np.array([25.0, 34.0, 41.0])
    steel = (
        np.array([178.0, 187.0, 190.0]) if not flip else np.array([176.0, 132.0, 79.0])
    )
    base = np.array([80.0, 104.0, 118.0]) if not flip else np.array([98.0, 71.0, 56.0])
    inks = [
        [196.0, 78.0, 49.0],
        [198.0, 140.0, 49.0],
        [48.0, 147.0, 145.0],
        [63.0, 112.0, 168.0],
    ]
    ink = np.array(inks[(layout + 2 * flip) % 4])
    bg = np.array([202.0, 210.0, 215.0]) if not flip else np.array([57.0, 56.0, 66.0])
    rgb = bg + (light * 0.12 - 0.0008 * (x * x + y * y))[:, :, None]
    w = int(rng.integers(14, 23))
    foot = int(rng.integers(48, 78))
    length = int(rng.integers(77, 95))
    thick = int(rng.integers(9, 14))
    paint(box(0, 92, foot + 2, 12, 5) | box(0, 43, w + 2, 55, 10), dark)
    paint(box(0, 43, w, 54, 10), base, 0.16 * light + 10 * np.cos(x * 0.19))
    paint(box(0, 53, w - 6, 22, 5), base, 0.13 * light - 29)
    paint(box(0, 91, foot, 10, 4), base, 0.18 * light + (91 - y) * 2.5)
    for side in [-1, 1]:
        bolt(side * (foot - 12), 91, 4)
    paint(box(0, 0, length + 2, thick + 2, thick if ref else 5), dark)
    paint(
        box(0, 0, length, thick, thick - 1 if ref else 4),
        ink,
        0.1 * light + 13 - y * y * 0.17,
    )
    paint(box(0, -thick + 2, length - 6, 1, 1), ink, 46)
    for side in [-1, 1]:
        if ref:
            bolt(side * (length - 12), 0, 5)
        else:
            for t in range(3):
                paint(box(side * (length - 7 - 4 * t), 0, 1, thick - 4, 1), ink, -41)
    if group == "hidden":
        paint(r <= 38, dark)
        paint(r <= 36, base, light * 0.55 + 8)
        for a in (-27, 27):
            bolt(a, 0, 3)
    elif hinge:
        if group == "insert":
            paint((r < 29) & ((abs(x) > 4) | (abs(y) < 16)), dark)
            paint((r < 27) & ((abs(x) > 6) | (abs(y) < 15)), steel, light * 0.6)
            paint(r <= 19, base, light * 0.4)
            for a in (-23, 23):
                bolt(a, 0, 3)
        else:
            paint(r <= 25, dark)
            paint(r <= 23, steel, light * 0.66 + 13 * np.cos(0.9 * r))
            paint(r <= 16, dark)
            paint(r <= 14, base, light * 0.5)
    else:
        for side in (-1, 1):
            a = side * 15
            paint(box(0, a, 28, 6), dark)
            paint(box(0, a, 26, 4), steel, light * 0.6 + (a - y) * 5)
            if group == "insert":
                for b in (-18, 18):
                    paint(box(b, a, 7, 9), dark)
                    paint(box(b, a, 5, 7), base, light * 0.6 + 20)
                    bolt(b, a, 2.5)
    if group == "cap":
        paint(box(0, 0, 12, 12, 4), dark)
        paint(box(0, 0, 11, 11, 4), ink, light * 0.4)
    bolt(0, 0, 8)
    image = np.clip(rgb + grain[:, :, None], 0, 255).astype(np.uint8)
    return cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA), sites


def build(root):
    frames = root.resolve() / "frames"
    frames.mkdir(parents=True, exist_ok=False)
    requests, sites, labels = {}, {}, []
    for group in GROUPS:
        for layout in range(8):
            keys = []
            for hinge in (True, False):
                image, points = render(group, layout, hinge)
                request = query(image, points[0], frames)
                key = hashlib.sha256(
                    json.dumps(request, sort_keys=True).encode()
                ).hexdigest()[:16]
                keys.append(key)
                requests[key], sites[key] = request, points
            labels.append(
                dict(
                    group=group, layout=layout + 100 * (group == "reference"), keys=keys
                )
            )
    if len(requests) != 88:
        raise ValueError("Unexpected duplicate still")
    for name, data in (("queries", requests), ("sites", sites), ("labels", labels)):
        (root / f"{name}.json").write_text(
            json.dumps(data, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
