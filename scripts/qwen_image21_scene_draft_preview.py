"""Render held-out wrist commands, with no access to teachers or target images."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file
import torch

from qwen_image21_scene_draft import Renderer, View, poses
from qwen_image21_scene_draft_train import Draft, SEEDS, VARIANTS, predict


def methods():
    for seed in SEEDS:
        for mode in VARIANTS:
            yield mode if seed == SEEDS[0] else f"{mode}-{seed}", f"{mode}-{seed}"


def inputs(rows):
    # Explicit allowlist. No reference cuffs, target masks or other test labels.
    return [
        {k: r[k] for k in ("id", "key", "angle", "elbow", "palm")}
        for r in rows
        if r["split"] == "test"
    ]


def calibration(rows):
    offsets = []
    for row in rows:
        if row["split"] == "train":
            guess = np.mean([row["palm"], row["elbow"]], axis=0)
            offsets.append(row["pivot"] - guess)
    return np.mean(offsets, axis=0)


def summarize(samples):
    return {
        name: dict(
            zip(
                ("median", "p95"),
                np.percentile([s[name] for s in samples], [50, 95]).tolist(),
            )
        )
        for name in ("network_ms", "render_ms", "wall_ms")
    }


def run(root, cache, weights, same_clip=False):
    rows = list(poses(same_clip))
    offset = calibration(poses())
    models = {}
    for name, checkpoint in methods():
        net = Draft(training_head=False)
        net.load_state_dict(load_file(root / "nets" / f"{checkpoint}.safetensors"))
        net.eval()
        models[name] = net
    for name in (*models, "calibrated"):
        (root / name).mkdir(exist_ok=True)
    renderer = Renderer(root, weights, cache)
    cached = {}
    active = None
    cold = []
    records = []
    try:
        for command in inputs(rows):
            ident = command["id"]
            angle, key = command["angle"], command["key"]
            if ident != active:
                active = ident
                start = time.perf_counter()
                view = View(cache, ident, command["elbow"], command["palm"])
                cached[ident] = view
                first = renderer.render(view)
                cold.append(
                    dict(
                        id=ident,
                        ms=(time.perf_counter() - start) * 1000,
                        **{"native": first},
                    )
                )
            calibrated = view.field(angle, view.guess + offset * [view.side, 1])
            renderer.render(view, calibrated, root / "calibrated" / f"{key}.png")
            for name, net in models.items():
                flow, _ = predict(net, view, angle)
                renderer.render(view, flow, root / name / f"{key}.png")
        for ident, view in cached.items():
            renderer.render(view)
            # Alternating commands and methods with resident features.
            commands = [r for r in inputs(rows) if r["id"] == ident]
            for i, r in enumerate(commands):
                for name in ("coarse", "ffn") if i % 2 == 0 else ("ffn", "coarse"):
                    start = time.perf_counter()
                    if name == "coarse":
                        flow = view.field(r["angle"])
                        network = 0.0
                    else:
                        flow, network = predict(models[name], view, r["angle"])
                    response = renderer.render(view, flow)
                    wall = (time.perf_counter() - start) * 1000
                    if response["load_ms"] != 0:
                        raise ValueError("cold cache in preview loop")
                    records.append(
                        dict(
                            key=r["key"],
                            method=name,
                            wall_ms=wall,
                            render_ms=response["ms"],
                            network_ms=network,
                        )
                    )
            # After alternating poses the exact null gesture must restore all channels.
            flow, _ = predict(models["ffn"], view, 0)
            check = root / "rest.png"
            renderer.render(view, flow, check)
            if (
                check.read_bytes()
                != (root / "source" / f"{commands[0]['key']}.png").read_bytes()
            ):
                raise ValueError("stale map or nonidentity rest")
            check.unlink()
    finally:
        renderer.close()
    report = dict(
        offset=offset.tolist(),
        cold=cold,
        warm=records,
        summary={
            name: summarize([s for s in records if s["method"] == name])
            for name in ("ffn", "coarse")
        },
    )
    print(report["summary"])
    (root / "timing.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "weights"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--same-clip", action="store_true")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
