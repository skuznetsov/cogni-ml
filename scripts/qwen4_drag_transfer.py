"""Counterfactual rigid translations of visible packet regions.

These labels describe a proposed drag applied to visible ownership. They are
not observed motion, and make no claim about occluded surfaces or shadows.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Iterator

import numpy as np

SIDE = 512
PATCH = 16
TILE_AREA = 192**2
PLATE_AREA = SIDE**2
TARGETS = ("ninja", "carton", "shutter")


def visible_areas(path: Path) -> np.ndarray:
    """Return visible ownership fractions in [target, row, column] order."""
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] not in (b"SLM1", b"SLM2"):
        raise ValueError("Invalid scene packet header")
    channels = int.from_bytes(raw[4:8], "little")
    if channels not in (64, 128):
        raise ValueError("Invalid scene packet channels")
    offset = 8 + (1024 + 3 * 144) * channels * 4
    planes = 1 if raw[:4] == b"SLM1" else 2
    if len(raw) != offset + planes * PLATE_AREA * 4:
        raise ValueError("Invalid scene packet size")
    words = np.frombuffer(raw, dtype="<u4", offset=offset).reshape(planes, SIDE, SIDE)
    if planes == 1:
        index = words[0].astype(np.int64)
        if (index >= PLATE_AREA + 3 * TILE_AREA).any():
            raise ValueError("Invalid SLM1 source address")
        layers = [
            (index >= PLATE_AREA + i * TILE_AREA)
            & (index < PLATE_AREA + (i + 1) * TILE_AREA)
            for i in range(3)
        ]
    else:
        back, front = words
        for plane in words:
            alpha = (plane >> 26) & 15
            if np.any((plane != 0) & (((plane >> 30) == 0) | (alpha == 0))):
                raise ValueError("Invalid SLM2 layer or alpha")
        a, b = [((plane >> 26) & 15) / 15.0 for plane in (back, front)]
        layers = [
            ((front >> 30) == i) * b + ((back >> 30) == i) * a * (1 - b)
            for i in range(1, 4)
        ]
    return np.asarray(layers).reshape(3, 32, PATCH, 32, PATCH).mean((2, 4))


def _seeds(area: np.ndarray, count: int) -> np.ndarray:
    """Choose spatially separated pure cells, starting near the target center."""
    cells = np.argwhere(area >= 0.9)
    if not len(cells):
        return cells
    distance = ((cells - cells.mean(0)) ** 2).sum(1)
    chosen = [int(distance.argmin())]
    nearest = np.full(len(cells), np.inf)
    while len(chosen) < min(count, len(cells)):
        nearest = np.minimum(nearest, ((cells - cells[chosen[-1]]) ** 2).sum(1))
        chosen.append(int(nearest.argmax()))
    return cells[chosen]


def _drags(points: np.ndarray) -> np.ndarray:
    directions = np.array(
        [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
        dtype=float,
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    result = []
    for i, point in enumerate(points):
        length = (48, 64, 72, 40)[i % 4]
        for step in range(len(directions)):
            delta = directions[(i + step) % len(directions)] * length
            if np.all((point + delta >= 0) & (point + delta < SIDE)):
                result.append(delta)
                break
        else:
            raise ValueError("No in-frame drag direction")
    return np.asarray(result, dtype=np.float32)


def transfer_cases(root: Path, gestures: int = 4) -> Iterator[dict]:
    """Yield one case per visible target in each distinct rendered view."""
    if not isinstance(gestures, int) or gestures < 1:
        raise ValueError("gestures must be a positive integer")
    root = Path(root).resolve()
    seen_images = set()
    seen_ids = set()
    for manifest in ("stress", "requests"):
        for item in json.loads((root / f"{manifest}.json").read_text()):
            key = item["id"]
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key):
                raise ValueError("Invalid view ID")
            if key in seen_ids:
                raise ValueError(f"Duplicate view ID: {key}")
            seen_ids.add(key)
            image = Path(item["pose"])
            if not image.is_absolute() or ".." in image.parts or image.suffix != ".png":
                raise ValueError("Expected an absolute PNG path")
            tap = root / "capture" / f"{key}.layer5.f32"
            if not image.is_file() or not tap.is_file():
                raise FileNotFoundError(f"Missing view or capture: {key}")
            if tap.stat().st_size != 32 * 32 * 1152 * 4:
                raise ValueError(f"Invalid block-5 capture size: {key}")
            fingerprint = hashlib.sha256(image.read_bytes()).digest()
            if fingerprint in seen_images:
                continue
            seen_images.add(fingerprint)
            areas = visible_areas(image.with_suffix(".slm"))
            codec = key.split("-", 1)[0]
            for target, area in zip(TARGETS, areas):
                cells = _seeds(area, gestures)
                if not len(cells):
                    continue
                point = (cells[:, ::-1] * PATCH + 7.5).astype(np.float32)
                drag = _drags(point)
                mask = area > 0.5
                flow = mask[None, :, :, None] * drag[:, None, None, :]
                yield dict(
                    id=f"{key}-{target}",
                    category=f"transfer_{target}",
                    template=f"{codec}/{target}",
                    image_path=image,
                    tap_path=tap,
                    point=point,
                    drag=drag,
                    flow=flow.astype(np.float32),
                    object_mask=mask,
                    anchor_mask=np.zeros((32, 32), dtype=bool),
                )
