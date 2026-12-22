"""Prepare original drag requests and a label-free local translation probe."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from qwen4_drag_transfer import TARGETS, transfer_cases, visible_areas


def requests(path):
    rows = json.loads(path.read_text())
    keys = [row["id"] for row in rows]
    if (
        not rows
        or len(set(keys)) != len(keys)
        or not all(
            isinstance(k, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", k) for k in keys
        )
    ):
        raise ValueError("Expected unique, non-empty, safe request identifiers")
    return rows


def gesture_window(shape, point):
    h, w = shape[:2]
    p = np.asarray(point, float)
    y, x = np.mgrid[:h, :w]
    r = np.hypot((x + 0.5) * 512 / w - 0.5 - p[0], (y + 0.5) * 512 / h - 0.5 - p[1])
    # Flat inner disk and smooth cutoff. The scorer must exclude the entire disk.
    return 0.5 + 0.5 * np.cos(np.pi * np.clip((r - 20) / 20, 0, 1))


def injection(source, point, drag):
    """Odd part of a small translation in 512px coordinates with compact support."""
    z = np.asarray(source, np.float32)
    p, d = np.asarray(point, float), np.asarray(drag, float)
    if (
        z.ndim != 3
        or min(z.shape[:2]) < 2
        or p.shape != (2,)
        or d.shape != (2,)
        or not np.isfinite(z).all()
        or not np.isfinite(d).all()
        or not np.all((0 <= p) & (p < 512))
        or not np.linalg.norm(d)
    ):
        raise ValueError("Expected finite HWC source and a nonzero xy gesture")
    h, w = z.shape[:2]
    weight = gesture_window(z.shape, p)
    dx, dy = 12 * d / np.linalg.norm(d)
    gy, gx = np.gradient(z, 512 / h, 512 / w, axis=(0, 1))
    delta = (-weight[:, :, None] * (dx * gx + dy * gy)).astype(np.float32)
    if not np.any(delta):
        raise ValueError("No local feature contrast at the click")
    return delta


def prepare(graph, transfer, root, count, holdout=False):
    """Select source indices in advance, interleaving all five categories."""
    if holdout and count != 8:
        raise ValueError("The holdout uses eight new seesaws")
    if not 1 <= count <= 24:
        raise ValueError("Choose 1..24 mechanisms per family")
    cases = []
    labels = root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    scenes = json.loads((graph / "images.json").read_text())
    objects = [] if holdout else list(transfer_cases(transfer))

    def write(row, scene, image, j, mobile, anchor, neighbor, parts=None):
        ident = row["id"] + f"-g{j}"
        cases.append(
            dict(
                id=ident,
                scene=scene,
                category=row["category"],
                image=str(image.resolve(strict=True)),
                point=row["point"][j].tolist(),
                drag=row["drag"][j].tolist(),
            )
        )
        np.savez(
            labels / (ident + ".npz"),
            flow=row["flow"][j],
            mobile=mobile,
            anchor=anchor,
            neighbor=neighbor,
            **({"parts": parts} if parts is not None else {}),
        )

    with np.load(graph / "labels.npz") as data:
        indices = range(8, 16) if holdout else range(max(4, count))
        for idx in indices:
            if holdout or idx < count:
                for k in range(1 if holdout else 3):
                    i = idx * 3 + k
                    row = scenes[i] | {
                        key: data[key][i] for key in ("point", "drag", "flow")
                    }
                    if row["id"] != f"novel-{row['category']}-{idx:03d}":
                        raise ValueError("Original fixture order changed")
                    anchor = data["anchor_mask"][i]
                    write(
                        row,
                        row["id"],
                        Path(row["pose"]),
                        idx % 4,
                        data["object_mask"][i] & ~anchor,
                        anchor,
                        np.zeros_like(anchor),
                        data["part_ids"][i],
                    )
            if idx < 4:
                codec = ("qwen", "ideogram")[idx % 2]
                pose = ("start", "partial_overlap")[idx // 2]
                scene = f"{codec}-sand-{pose}"
                for target in ("ninja", "carton"):
                    row = next(c for c in objects if c["id"] == scene + "-" + target)
                    areas = visible_areas(row["image_path"].with_suffix(".slm"))
                    neighbor = (
                        np.delete(areas, TARGETS.index(target), axis=0).max(0) > 0.5
                    )
                    mobile = row["object_mask"]
                    write(
                        row,
                        scene,
                        row["image_path"],
                        idx // 2,
                        mobile,
                        np.zeros_like(mobile),
                        neighbor,
                    )
    (root / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("graph", "transfer", "root"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--holdout", action="store_true", help="Only seesaws 008 to 015")
    prepare(**vars(ap.parse_args()))
