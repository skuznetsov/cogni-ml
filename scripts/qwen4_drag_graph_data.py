"""Recover the training part labels without changing the existing drag corpus."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from qwen4_drag_mechanisms import MECHANISMS, make_mechanism
from qwen4_drag_scenes import make_scene
from qwen4_drag_train import LABELS, compact, relative, load_tap


def edges(ids, obj, anchor):
    """Right and down. Ignore non-mobile pairs and off-grid neighbors."""
    part = np.where(obj & ~anchor, ids, 0)
    if not np.array_equal(part > 0, obj & ~anchor):
        raise ValueError("missing part owner")
    labels, cuts = [], []
    for axis in (-1, -2):
        neighbor = np.roll(part, -1, axis)
        both = (part > 0) & (neighbor > 0)
        valid = (part > 0) | (neighbor > 0)
        valid.swapaxes(axis, -1)[..., -1] = False
        labels.append(np.where(valid, both & (part == neighbor), -1).astype(np.int8))
        cuts.append(valid & both & (part != neighbor))
    return np.stack(labels, 1), np.stack(cuts, 1)


def recover(base, root):
    rows = json.loads((base / "images.json").read_text())
    with np.load(base / "labels.npz") as data:
        labels = dict(data)
    parts = []
    for i, row in enumerate(rows):
        scene = make_scene(
            row["category"], row["split"], int(row["id"].rsplit("-", 1)[1])
        )
        if any(
            not np.array_equal(scene[k], labels[k][i]) for k in LABELS
        ) or not np.array_equal(cv2.imread(row["pose"]), scene["image"][:, :, ::-1]):
            raise ValueError(f"stale source or target at {row['id']}")
        parts.append(scene["part_ids"])
    np.save(root / "parts.npy", parts)
    (root / "source_ids.json").write_text(json.dumps([r["id"] for r in rows]))
    print(f"Verified {len(parts)} source rasters and all prior drag labels", flush=True)


def prepare(base, root, vision, model):
    (root / "images").mkdir(parents=True, exist_ok=True)
    recover(base, root)
    rows = []
    labels = {k: [] for k in (*LABELS, "part_ids")}
    for i in range(24):
        for category in MECHANISMS:
            scene = make_mechanism(category, i)
            name = f"novel-{category}-{i:03}"
            path = root / "images" / f"{name}.png"
            if not cv2.imwrite(str(path), scene["image"][:, :, ::-1]):
                raise OSError(path)
            rows.append(
                dict(
                    id=name,
                    category=category,
                    split="mechanisms",
                    pose=str(path),
                    template=scene["template"],
                )
            )
            for k in labels:
                labels[k].append(scene[k])
    np.savez(root / "labels.npz", **labels)
    inputs = root / "images.json"
    inputs.write_text(json.dumps(rows, indent=2))
    with (root / "vision.jsonl").open("w") as out:
        subprocess.run(
            [vision, model, inputs, root / "taps", "--stop-at", "5"],
            stdout=out,
            check=True,
        )
    logs = [json.loads(s) for s in (root / "vision.jsonl").read_text().splitlines()][1:]
    if [r["id"] for r in logs] != [r["id"] for r in rows] or any(
        r["grid"] != [32, 32] for r in logs
    ):
        raise ValueError("incomplete block-5 extraction")
    basis = np.load(base / "basis.npy")
    features, relations = [], []
    for row in rows:
        x = load_tap(root / "taps" / (row["id"] + ".layer5.f32"))
        features.append(compact(x, basis))
        relations.append(relative(x))
    np.save(root / "features.npy", features)
    np.save(root / "relative.npy", relations)
    print(f"Extracted {len(rows)} unseen mechanisms")


def original_parts(base, root, split):
    manifest = json.loads((base / "images.json").read_text())
    if [r["id"] for r in manifest] != json.loads(
        (root / "source_ids.json").read_text()
    ):
        raise ValueError("source manifest changed")
    return np.load(root / "parts.npy")[[r["split"] == split for r in manifest]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "output", "vision", "model"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.base.resolve(), args.output.resolve(), args.vision, args.model)
