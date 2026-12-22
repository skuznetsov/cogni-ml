"""Resting lever controls with a detached stand moving beside a fixed pivot.

The real pivot remains at the original far position (+64 in bar coordinates).
The detached stand moves from x=-64 to x=+64 at y=80. Its shape and paint
match the original stand. Both images retain the exact same resting bar,
background, real stand, grip and center.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from qwen4_drag_mechanisms import mechanism_surface
from qwen4_drag_scenes import _disk, _poly
from scene_response_pivot import pair

DECOY_Y = 80
REAL_X = 64
DECOY_X = (-64, 64)
PIN = (225, 218, 180)


def stand_masks(world, scale, pivot):
    """Return the original stand silhouette and its central pin mask."""
    stand = np.zeros((512, 512), np.uint8)
    pin = np.zeros_like(stand)
    _poly(stand, world(pivot + np.array([[-27, 30], [27, 30], [0, -12]])))
    _disk(stand, world(pivot), 17 * scale)
    _disk(pin, world(pivot), 7 * scale)
    return stand, pin


def decoy_pair(index):
    """Return near/far RGB uint8 rasters with a stationary real pivot at +64."""
    if index not in range(16, 24):
        raise ValueError("Expected a lever pair index from 16 through 23")
    _, world, scale, _, color, _ = mechanism_surface("seesaw", index)
    scenes, point, _, center = pair(index)
    support = np.maximum(65, color * 0.58).astype(np.uint8)
    base = scenes[1]["image"]
    yy, xx = np.indices(base.shape[:2])
    protected = (np.hypot(xx - point[0], yy - point[1]) <= 40) | (
        np.hypot(xx - center[0], yy - center[1]) <= 24
    )
    views = []
    for x in DECOY_X:
        stand, pin = stand_masks(world, scale, np.array([x, DECOY_Y]))
        if stand[protected].any() or stand[[0, -1]].any() or stand[:, [0, -1]].any():
            raise ValueError("Detached stand crosses a protected region or border")
        image = base.copy()
        image[stand != 0] = support
        image[pin != 0] = PIN
        views.append(image)
    return views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for index in range(16, 24):
        for side, image in zip(("near", "far"), decoy_pair(index)):
            path = args.out / f"pivot-{index:03d}-{side}.png"
            if not cv2.imwrite(str(path), image[:, :, ::-1]):
                raise OSError(path)


if __name__ == "__main__":
    main()
