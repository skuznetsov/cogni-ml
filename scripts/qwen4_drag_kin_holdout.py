"""Prospective replication on the same families with unseen parameters."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from qwen4_drag_eval import errors
from qwen4_drag_graph_eval import checkpoint, graph_predict
from qwen4_drag_kin_data import extract
from qwen4_drag_kin_eval import load_model, predict
from qwen4_drag_mechanisms import MECHANISMS, make_mechanism
from qwen4_drag_train import LABELS, representation


def prepare(base, root, vision, model):
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    labels = {k: [] for k in LABELS}
    for index in range(1000, 1024):
        for category in MECHANISMS:
            scene = make_mechanism(category, index)
            name = f"replicate-{category}-{index}"
            path = root / "images" / (name + ".png")
            if not cv2.imwrite(str(path), scene["image"][:, :, ::-1]):
                raise OSError(path)
            for k in labels:
                labels[k].append(scene[k])
            rows.append(dict(id=name, category=category, pose=str(path)))
    np.savez(root / "labels.npz", **labels)
    extract(base, root, vision, model, rows)


@torch.inference_mode()
def compare(base, previous, root, runs):
    torch.set_num_threads(1)
    if (root / "representation.txt").read_text() != representation(
        base
    ) + "+relative-28":
        raise ValueError("stale features")
    x = np.load(root / "features.npy")
    rows = json.loads((root / "images.json").read_text())
    cat = np.array([r["category"] for r in rows])
    with np.load(root / "labels.npz") as z:
        d = dict(z)
    p, v = d["point"], d["drag"]
    old = checkpoint(base, previous, "graph")[0]
    fields = {
        "previous": graph_predict(
            old, torch.from_numpy(x[:, :28]), torch.from_numpy(p), torch.from_numpy(v)
        )[0]
    }
    for run in runs:
        for mode in ("graph", "self"):
            model = load_model(base, run, mode)[0]
            out = predict(model, mode, x, p, v)
            fields[run.name + "_" + mode] = out["pred"]
            if mode == "graph":
                fields[run.name + "_direct"] = out["direct"]
    result = {}
    for name, field in fields.items():
        per_scene = errors(d, field)["mobile"].mean(1)
        result[name] = {
            "all": float(per_scene.mean()),
            **{k: float(per_scene[cat == k].mean()) for k in MECHANISMS},
        }
    np.savez(root / "predictions.npz", **fields)
    (root / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "previous", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--extract", nargs=2, type=Path, metavar=("VISION", "MODEL"))
    parser.add_argument("--runs", nargs="+", type=Path)
    args = parser.parse_args()
    if not args.extract and not args.runs:
        parser.error("specify --extract or --runs")
    if args.extract:
        prepare(args.base, args.root.resolve(), *args.extract)
    if args.runs:
        compare(args.base, args.previous, args.root, args.runs)
