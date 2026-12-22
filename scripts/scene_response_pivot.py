"""Move only a lever support and test for a sign flip on the unchanged center."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from qwen4_drag_mechanisms import make_mechanism
from qwen4_drag_scenes import _XY
from scene_response_inputs import requests, injection


def pair(index):
    scenes = [make_mechanism("seesaw", index, pivot_x=x) for x in (-64, 64)]
    a, b = (s["joints"][0] for s in scenes)
    center = (a + b) / 2
    axis = (b - a) / 128
    point = center - 138 * axis
    drag = 48 * np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    y, x = np.indices((512, 512))
    coords = np.stack((x, y), -1)
    changed = np.any(scenes[0]["image"] != scenes[1]["image"], axis=-1)
    if not changed.any() or np.any(
        changed
        & (
            (np.linalg.norm(coords - point, axis=-1) <= 40)
            | (np.linalg.norm(coords - center, axis=-1) <= 24)
        )
    ):
        raise ValueError("Changed source pixels in click or test region")
    return scenes, point, drag, center


def prepare(root):
    (root / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(16, 24):
        scenes, point, drag, center = pair(i)
        for kind, s in zip(("near", "far"), scenes):
            key = f"pivot-{i:03d}-{kind}"
            image = root / (key + ".png")
            if not cv2.imwrite(str(image), s["image"][:, :, ::-1]):
                raise OSError(image)
            rows.append(
                dict(
                    id=key,
                    scene=key,
                    category="seesaw",
                    image=str(image.resolve()),
                    point=point.tolist(),
                    drag=drag.tolist(),
                )
            )
            mobile = s["part_ids"] == 1
            pivot = s["joints"][0]
            # Tangent of a rotation constrained to follow this perpendicular drag.
            flow = np.zeros_like(_XY)

            def cross(v):
                return np.stack((-v[..., 1], v[..., 0]), -1)

            velocity = cross(point - pivot)
            flow[mobile] = (
                cross(_XY[mobile] - pivot)
                * np.dot(drag, velocity)
                / np.dot(velocity, velocity)
            )
            np.savez(
                root / "labels" / (key + ".npz"),
                flow=flow,
                anchor=s["anchor_mask"],
                mobile=mobile,
                neighbor=np.zeros_like(mobile),
            )
    (root / "cases.json").write_text(json.dumps(rows, indent=2) + "\n")


def center_mask(shape, center, drag, scale):
    h, w = shape[:2]
    y, x = np.indices((h, w))
    xy = np.stack(((x + 0.5) * 512 / w - 0.5, (y + 0.5) * 512 / h - 0.5), -1)
    u = drag / np.linalg.norm(drag)
    mask = (np.linalg.norm(xy - center, axis=-1) <= 24) & (
        np.abs((xy - center) @ u) <= 19 * scale
    )
    if not mask.any():
        raise ValueError("No common center cells")
    return mask


def center_score(z, response, center, drag, scale):
    h, w = z.shape[:2]
    mask = center_mask(z.shape, center, drag, scale)
    u = drag / np.linalg.norm(drag)
    gy, gx = np.gradient(z.astype(float), 512 / h, 512 / w, axis=(0, 1))

    def cosine(direction):
        t = -gx[mask] * direction[0] - gy[mask] * direction[1]
        r = response[mask]
        norm = np.linalg.norm(t) * np.linalg.norm(r)
        if not norm:
            raise ValueError("Degenerate center direction")
        return float(np.sum(t * r) / norm)

    return dict(
        cells=int(mask.sum()), parallel=cosine(u), transverse=cosine([-u[1], u[0]])
    )


def audit(root, model):
    rows = requests(root / "cases.json")
    if len(rows) != 16:
        raise ValueError("Expected eight pairs")
    pairs = []
    for i in range(16, 24):
        scenes, point, drag, center = pair(i)
        scale = np.linalg.norm(point - center) / 138
        metrics = []
        for j, kind in enumerate(("near", "far")):
            row = rows[2 * (i - 16) + j]
            key = f"pivot-{i:03d}-{kind}"
            if (
                row["id"] != key
                or not np.array_equal(row["point"], point)
                or not np.array_equal(row["drag"], drag)
                or not np.array_equal(
                    cv2.imread(row["image"])[:, :, ::-1], scenes[j]["image"]
                )
            ):
                raise ValueError("Changed pivot request")
            with np.load(root / model / (key + ".npz")) as d:
                z = d["source"]
                if (
                    d["seed"] != 31415
                    or not np.isclose(d["sigma"], 0.35)
                    or not np.array_equal(d["delta"], injection(z, point, drag))
                ):
                    raise ValueError("Changed probe parameters")
                response = d["minus"].astype(float) - d["plus"]
                metrics.append(center_score(z, response, center, drag, scale))
        near, far = metrics
        flip = near["parallel"] < 0 < far["parallel"]
        pairs.append(
            dict(
                index=i,
                center=center.tolist(),
                near=near,
                far=far,
                flip=flip,
                increased=near["parallel"] < far["parallel"],
                dominates=flip
                and all(abs(m["parallel"]) > abs(m["transverse"]) for m in metrics),
            )
        )
    summary = {
        key: sum(p[key] for p in pairs) for key in ("flip", "increased", "dominates")
    }
    (root / model / "pivot.json").write_text(
        json.dumps(dict(summary=summary, pairs=pairs), indent=2, allow_nan=False) + "\n"
    )
    print(model, summary)
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit", choices=["ideo", "qwen"])
    args = parser.parse_args()
    if args.audit:
        audit(args.root, args.audit)
    else:
        prepare(args.root)
