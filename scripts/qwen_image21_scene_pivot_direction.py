"""Test a frozen pair of Q readouts on unused views with arm registrations only."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from qwen_image21_scene_draft import Renderer, poses
from qwen_image21_scene_pivot import registrations
from qwen_image21_scene_pivot_query import (
    LAYERS,
    labels,
    point,
    readout,
    standardize,
    tokens,
)


def extra():
    fixture = (
        Path(__file__).resolve().parents[1]
        / "spec/fixtures/qwen_image21_scene_arms.json"
    )
    records = json.loads(fixture.read_text())
    used = {r["id"] for r in registrations()}
    return [
        (i, j, a)
        for i, r in records.items()
        if i not in used
        for j, a in enumerate(r["arms"])
        if a["clear"]
    ]


def prepare(root, cache, weights):
    inputs = []
    renderer = Renderer(root, weights, cache)
    try:
        for ident, index, a in extra():
            key = f"{ident}_arm{index}"
            path = root / "crops" / (key + ".png")
            center = np.rint(np.mean([a["palm"], a["elbow"]], axis=0)).astype(int)
            renderer.render(SimpleNamespace(ident=ident, center=center), crop=path)
            inputs.append(
                dict(
                    id=key,
                    pose=str(path),
                    center=center.tolist(),
                    noise_number=len(inputs),
                )
            )
    finally:
        renderer.close()
    (root / "direction.json").write_text(json.dumps(inputs, indent=2) + "\n")


def alignment(arm, wrist, decoy):
    direction = np.subtract(arm["palm"], arm["elbow"])
    length = np.linalg.norm(direction)
    if length < 1e-8:
        raise ValueError("zero-length arm")
    shift = np.subtract(decoy, wrist)
    along = float(direction @ shift / length)
    return dict(along=along, cosine=along / max(float(np.linalg.norm(shift)), 1e-8))


def vae_tokens(cache, ident, center):
    # Same 8x8 candidates as Q. Each cell now holds a 4x4 patch of the
    # resident 144-channel decoder features, with one L2 norm per patch.
    buf = np.memmap(
        cache / "features" / "qwen" / (ident + ".f32"),
        dtype="<f4",
        mode="r",
        shape=(192, 192, 144),
    )
    x, y = center
    if min(x, y) < 16 or max(x, y) > 176:
        raise ValueError("VAE control outside image")
    cells = (
        buf[y - 16 : y + 16, x - 16 : x + 16]
        .reshape(8, 4, 8, 4, 144)
        .transpose(0, 2, 1, 3, 4)
        .reshape(64, -1)
    )
    return cells / np.maximum(np.linalg.norm(cells, axis=1, keepdims=True), 1e-8)


def vae_control(root, cache):
    arms = registrations() + [dict(id=i, arm=j, **a) for i, j, a in extra()]
    centers = np.array(
        [np.rint(np.mean([r["elbow"], r["palm"]], axis=0)).astype(int) for r in arms]
    )
    x = np.stack([vae_tokens(cache, r["id"], c) for r, c in zip(arms, centers)])
    train = [r["id"] for r in arms if r.get("split") == "train"]
    n = len(train)
    if [r["id"] for r in arms[:n]] != train:
        raise ValueError("unexpected training order")
    predictions = []
    for offset in (0, 8):
        w = readout(x[:n], labels(train, centers[:n], offset))
        predictions.append(
            [point(s, c) for s, c in zip(standardize(x[n:] @ w), centers[n:])]
        )
    reference = {
        r["id"]: r["pivot"]
        for near in (False, True)
        for r in poses(near)
        if r["split"] == "test"
    }
    values = []
    for arm, p, d in zip(arms[n:], *predictions):
        ref = reference.get(arm["id"])
        values.append(
            dict(
                id=arm["id"],
                arm=arm.get("arm"),
                wrist=p.tolist(),
                decoy=d.tolist(),
                error_px=float(np.linalg.norm(p - ref)) if ref is not None else None,
                **alignment(arm, p, d),
            )
        )
    (root / "vae_control.json").write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n"
    )


def check(root):
    records = json.loads((root / "queries.json").read_text())
    train = [r["id"] for r in registrations() if r["split"] == "train"]
    tests = json.loads((root / "direction.json").read_text())
    if [r["id"] for r in tests] != [f"{i}_arm{j}" for i, j, _ in extra()]:
        raise ValueError("unseen split changed")
    inputs = [r for r in records if r["id"] in train] + tests
    centers = np.array([r["center"] for r in inputs])
    n = len(train)
    targets = [labels([r["id"] for r in inputs[:n]], centers[:n], dx) for dx in (0, 8)]
    scores = []
    for layer in LAYERS:
        features = np.stack(
            [tokens(root / "taps", r, c, layer, "q") for r, c in zip(inputs, centers)]
        )
        scores.append(
            [standardize(features[n:] @ readout(features[:n], y)) for y in targets]
        )
    predictions = np.mean(scores, axis=0)
    rows = []
    for k, (i, j, arm) in enumerate(extra()):
        p, d = [point(m[k], centers[n + k]) for m in predictions]
        rows.append(
            dict(
                id=i,
                arm=j,
                center=centers[n + k].tolist(),
                elbow=arm["elbow"],
                palm=arm["palm"],
                wrist=p.tolist(),
                decoy=d.tolist(),
                **alignment(arm, p, d),
            )
        )
    (root / "direction_scores.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    print(
        "New arms, toward palm, within 45 degrees:",
        len(rows),
        sum(r["along"] > 0 for r in rows),
        sum(r["cosine"] > np.sqrt(0.5) for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--vae-control", type=Path, metavar="CACHE")
    options.add_argument("--prepare", nargs=2, metavar=("CACHE", "WEIGHTS"), type=Path)
    args = p.parse_args()
    if args.prepare:
        prepare(args.root, *args.prepare)
    elif args.vae_control:
        vae_control(args.root, args.vae_control)
    else:
        check(args.root)
