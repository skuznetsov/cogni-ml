"""Train only the nonrigid transition, with paired and shuffled FFN controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from qwen_image21_scene_draft import View, poses
from qwen_image21_scene_draft_train import Draft, SEEDS, canonical, fit, teacher_batch
from qwen_image21_scene_pivot import hinge

VARIANTS = {"joint": "plain", "aux": "ffn", "shuffle": "shuffled"}


def command(view, angle, pivot):
    pivot = np.asarray(pivot, np.float32)
    sign = np.array([view.side, 1], np.float32)
    offset = view.grid - pivot
    hard, band = hinge(offset, angle, view.side)
    t = np.deg2rad(np.float32(angle * view.side))
    data = np.concatenate(
        (
            view.features,
            view.mask[view.y, view.x, None],
            offset * sign / 32,
            (view.grid - view.palm) * sign / 32,
            hard * sign / 24,
            np.broadcast_to([np.sin(t), np.cos(t)], (64, 64, 2)),
        ),
        axis=2,
    )
    low = canonical(data, view.side).reshape(32, 2, 32, 2, -1).mean(axis=(1, 3))
    scale = band[..., None] * sign * (12 * np.sin(t))
    return torch.from_numpy(low.transpose(2, 0, 1).copy()).float(), hard, scale, band


def train(cache, root):
    rows = [r for r in poses() if r["split"] == "train"]
    samples = []
    view = None
    for r in rows:
        if view is None or r["id"] != view.ident:
            view = View(cache, r["id"], r["elbow"], r["palm"])
        x, hard, scale, band = command(view, r["angle"], r["pivot"])
        delta = view.field(r["angle"], r["pivot"]) - hard
        if np.any(delta[~band]):
            raise ValueError("nonlocal teacher")
        w = band * (0.15 + view.region[view.y, view.x])
        samples.append(
            (
                x,
                *(
                    torch.from_numpy(
                        canonical(a, view.side).transpose(2, 0, 1).copy()
                    ).float()
                    for a in (scale, delta, w[..., None])
                ),
            )
        )
    data = tuple(torch.stack(s) for s in zip(*samples))
    targets = teacher_batch(root / "deltas", rows)
    traces = {}
    for name, mode in VARIANTS.items():
        weights, traces[name] = fit(data, targets, mode, SEEDS[0])
        save_file(weights, str(root / (name + ".safetensors")))
        print(name, traces[name][-1], flush=True)
    (root / "joint.json").write_text(json.dumps(traces, indent=2) + "\n")


def load(root):
    models = {}
    for name in VARIANTS:
        net = Draft(training_head=False)
        net.load_state_dict(load_file(root / (name + ".safetensors")))
        models[name] = net.eval()
    return models


@torch.inference_mode()
def predict(model, view, angle, pivot):
    x, hard, scale, band = command(view, angle, pivot)
    pred, _ = model(x[None])
    residual = (
        F.interpolate(pred, size=64, mode="bilinear", align_corners=False)[0]
        .numpy()
        .transpose(1, 2, 0)
    )
    flow = hard + canonical(residual, view.side) * scale
    if not np.isfinite(flow).all() or np.any(flow[~band] != hard[~band]):
        raise ValueError("invalid hinge correction")
    return flow


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("root", type=Path)
    torch.set_num_threads(2)
    train(**vars(p.parse_args()))
