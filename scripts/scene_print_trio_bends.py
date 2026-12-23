"""Stress the fixed latent path bank with an unseen lateral bend in each scene."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_dot_probe import encode
from scene_fabric_probe import field
from scene_pivot_trace import digest, read, save
from scene_print_trio import HEADS, SEEDS
from scene_print_trio_score import assign, flexible, latent, metrics


def bend(rgb, sign):
    # A uniform displacement of each scanline preserves depth and crossings.
    y, x = np.indices(rgb.shape[:2])
    t = np.clip((y - 208) / 128, 0, 1)
    delta = np.rint(sign * 40 * np.sin(np.pi * t) ** 2).astype(int)
    source = x - delta
    bounded = np.clip(source, 0, 511)
    if not np.all(rgb[(x + delta < 0) | (x + delta >= 512)] == rgb[0, 0]):
        raise ValueError("Bend would clip foreground")
    return rgb[y, bounded]


def fixtures(root):
    info = read(root / "design.json")
    work = root / "bends"
    (work / "frames").mkdir(parents=True)
    images = {}
    for key, case in info["cases"].items():
        image = root / case["frame"]
        if digest(image) != info["images"][key]:
            raise ValueError("Unexpected input frame")
        rgb = np.asarray(Image.open(image).convert("RGB"))
        dest = work / case["frame"]
        Image.fromarray(bend(rgb, 1 if case["layout"] == "A" else -1)).save(dest)
        images[key] = digest(dest)
    save(work / "design.json", dict(cases=info["cases"], images=images))


def evaluate(work, kind):
    info = read(work / "design.json")
    folder = work / kind / "encode"
    hashes = read(folder / "hashes.json")
    predictions = {str(s): {} for s in SEEDS}
    for key, case in info["cases"].items():
        p = folder / (key + ".f32")
        if digest(p) != hashes[key] or digest(work / case["frame"]) != info["images"][key]:
            raise ValueError("Unexpected encoding")
        z = field(p)
        clean = assign(latent(z, case["tops"], case["skirts"]))[0]
        for s in SEEDS:
            noisy = assign(latent(z, case["tops"], case["skirts"], s))[0]
            tracked = assign(latent(z, case["tops"], case["skirts"], s, flexible))[0]
            predictions[str(s)][key] = dict(clean=clean, continuity=noisy, flexible=tracked)
    counts = {}
    for name in ("continuity", "flexible", "clean"):
        rows = [
            (k, pred[name])
            for seed, d in predictions.items()
            if name != "clean" or seed == str(SEEDS[0])
            for k, pred in d.items()
        ]
        counts[name] = metrics(info["cases"], rows)
    return dict(
        methods=dict(
            continuity="VAE · noisy paths",
            flexible="VAE · noisy slope tracker",
            clean="VAE · clean paths",
        ),
        predictions=predictions,
        counts=counts,
        deterministic=["clean"],
        forced=[],
    )


def report(work):
    cases = read(work / "design.json")["cases"]
    models = {k: evaluate(work, k) for k in HEADS}
    save(work / "results.json", dict(cases=cases, seeds=list(SEEDS), models=models))
    for k, v in models.items():
        print(k, v["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fixtures", "encode", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--kind", choices=tuple(HEADS))
    args = parser.parse_args()
    root = args.root.resolve()
    work = root / "bends"
    if args.stage == "fixtures":
        fixtures(root)
    elif args.stage == "report":
        report(work)
    elif args.kind:
        binary = args.kind + "-probe"
        runner = work / binary
        runner.symlink_to(root / binary)
        try:
            encode(work, args.kind)
        finally:
            runner.unlink()
    else:
        parser.error("encode requires --kind")
