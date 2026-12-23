"""Fit SVD directions without using the held-out silhouettes or prior source."""

import argparse
from pathlib import Path

import numpy as np

from scene_dot_probe import BITS, key, layout_of, pooled
from scene_dot_svd import fit, evaluate
from scene_pivot_trace import digest, read, save


def summarize(values):
    """The two fits deliberately keep mean and dispersion separate."""
    train = np.array([[values[key(i, b)] for b in BITS] for i in range(2)])
    model = fit(train)
    test = np.array([[values[key(i, b)] for b in BITS] for i in (2, 3)])
    report = evaluate(model, test)
    report["scores"] = ((test - model["center"]) @ model["dual"]).tolist()
    report["original"] = ((values["original"] - model["center"]) @ model["dual"]).tolist()
    report["rank"] = model["rank"]
    for name in ("singular", "cosine", "contrast_singular"):
        report[name] = np.asarray(model[name]).tolist()
    return report, model


def analyze(root, kind, mode):
    folder = root / kind
    info = read(root / "design.json")
    attention = mode == "attention"
    directory = folder / ("trace" if attention else "encode")
    hashes = read(directory / "hashes.json")
    arrays, results, features = {}, {}, {}
    for n, sha in info["images"].items():
        if digest(root / "frames" / (n + ".png")) != sha:
            raise ValueError("Frame changed")
        if attention:
            path = directory / (n + ".trace")
            expected = hashes[n]["trace"]
        else:
            path = directory / (n + ".f32")
            expected = hashes[n]
        if digest(path) != expected:
            raise ValueError("Feature input changed")
        rows = info["rows"][str(layout_of(n))]
        for tag, x in pooled(root, kind, n, rows, attention).items():
            features.setdefault(tag + "_mean", {})[n] = np.mean(x, axis=0)
            # Sorting raw RGB makes identical histograms exactly tied, even in FP64.
            std = (np.sort(x, axis=0) if tag == "rgb" else x).std(axis=0)
            features.setdefault(tag + "_std", {})[n] = std
    for label, values in features.items():
        report, model = summarize(values)
        for field in ("axes", "center", "dual"):
            arrays[label + "_" + field] = model[field]
        results[label] = report
        print(
            kind,
            label,
            "rank",
            report["rank"],
            "hits",
            report["correct"],
            "matched",
            report["matched"][2:],
            "order",
            report["matched_order"],
            "pairs",
            report["pairs"],
            "geometry cosine",
            round(report["cosine"][2][3], 3),
            "original",
            np.round(report["original"], 2),
        )
    np.savez_compressed(folder / (mode + ".npz"), **arrays)
    save(folder / (mode + ".json"), results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    cli.add_argument("mode", choices=("encoding", "attention"))
    args = cli.parse_args()
    analyze(args.root, args.kind, args.mode)
