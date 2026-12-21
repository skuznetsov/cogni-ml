"""Generate matched lever movies using the original shifted-support fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from qwen4_drag_mechanisms import mechanism_surface
from qwen4_drag_scenes import _disk, _poly, _rotate
from scene_response_pivot import pair

SUPPORTS = {"near": -64, "far": 64}
MOTIONS = (*SUPPORTS, "translate", "bend")
TRAVEL = 16.0
GRAB = -138.0


def transform(points, motion, distance, scale):
    """Local-space paths with identical arc length at the grabbed point."""
    p = np.array(points, dtype=float)
    if motion in SUPPORTS:
        pivot = np.array([SUPPORTS[motion], 0.0])
        theta = -distance / (scale * (pivot[0] - GRAB))
        return pivot + _rotate(p - pivot, theta)
    if motion == "bend":
        t = np.clip((-p[..., 0] - 32) / 66, 0, 1)
        p[..., 1] += distance / scale * t * t * (3 - 2 * t)
    elif motion == "translate":
        p[..., 1] += distance / scale
    else:
        raise ValueError(motion)
    return p


def surface(index):
    _, world, scale, background, color, _ = mechanism_surface("seesaw", index)
    scenes, point, drag, center = pair(index)
    if not np.allclose(point, world([GRAB, 0])) or not np.allclose(
        center, world([0, 0])
    ):
        raise ValueError("Grab geometry changed")
    axis = drag / np.linalg.norm(drag)
    if not np.allclose(axis, (world([0, 1]) - center) / scale):
        raise ValueError("Gesture direction changed")
    return world, scale, background, color, scenes, point, axis


def render(data, motion, distance):
    world, scale, background, color, scenes, _, _ = data

    def place(x):
        return world(transform(x, motion, distance, scale))

    mask = np.zeros((512, 512), np.uint8)
    # Only a bent edge needs subdivision. The undeformed caps translate rigidly.
    xs = np.arange(-145, 146, 2) if motion == "bend" and distance else [-145, 145]
    _poly(mask, place([(x, -19) for x in xs] + [(x, 19) for x in reversed(xs)]))
    for x in (-125, 125):
        _disk(mask, place([x, 0]), 27 * scale)
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError("Moving bar clipped by image border")
    base = background.copy()
    base[mask != 0] = color
    views = []
    for x, scene in zip(SUPPORTS.values(), scenes):
        img = base.copy()
        fixtures = np.zeros_like(mask)
        pivot = np.array([x, 0.0])
        _poly(fixtures, world(pivot + np.array([[-27, 30], [27, 30], [0, -12]])))
        _disk(fixtures, world(pivot), 17 * scale)
        support = fixtures != 0
        img[support] = scene["image"][support]
        if not distance and not np.array_equal(img, scene["image"]):
            raise ValueError("Static candidate does not reproduce legacy source")
        views.append(img)
    return views


def design(replication=False):
    return (range(40, 48), tuple(SUPPORTS)) if replication else (range(16, 24), MOTIONS)


def prepare(root, *, verify=False, replication=False):
    root = root.resolve()
    directory = root / "frames"
    if not verify:
        directory.mkdir(parents=True, exist_ok=False)

    def write(key, image):
        path = directory / (key + ".png")
        if verify:
            if not np.array_equal(cv2.imread(str(path)), image[:, :, ::-1]):
                raise ValueError(f"Wrong raster for {key}")
        elif not cv2.imwrite(str(path), image[:, :, ::-1]):
            raise OSError(path)
        return str(path)

    cases = []
    indices, motions = design(replication)
    for i in indices:
        data = surface(i)
        point, axis = data[-2:]
        start = render(data, "translate", 0)
        sources = [write(f"pivot-{i:03d}-{k}", img) for k, img in zip(SUPPORTS, start)]
        for motion in motions:
            sequence = [render(data, motion, TRAVEL * j / 4) for j in range(1, 5)]
            for side, k in enumerate(SUPPORTS):
                key = (
                    "trial-"
                    + hashlib.sha256(f"{i}/{k}/{motion}".encode()).hexdigest()[:12]
                )
                cases.append(
                    dict(
                        id=key,
                        pair=i,
                        support=k,
                        motion=motion,
                        point=point.tolist(),
                        drag=(TRAVEL * axis).tolist(),
                        source=sources[side],
                        frames=[
                            write(f"{key}-{j}", v[side])
                            for j, v in enumerate(sequence, 1)
                        ],
                    )
                )
    # Avoid grouping jobs by answer and do not put the answer in a frame filename.
    cases.sort(key=lambda r: r["id"])
    if not verify:
        (root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    print(
        "Prepared",
        len(prepare(args.root, replication=args.replication)),
        "trajectories",
    )
