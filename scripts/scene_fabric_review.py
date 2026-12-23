"""Archive calibrated dress features and compare decoded native interventions."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from scene_fabric_probe import (
    FACTORS,
    PALETTE,
    TEST,
    TRAIN,
    activations,
    contrasts,
    coordinates,
    field,
    key,
    read,
    save,
)


def fit(values):
    """Estimate axes only on the calibration layouts, preserving their exact origin."""
    train = np.mean([[values[key(layout, *b)] for b in PALETTE] for layout in TRAIN], axis=0)
    center = train.mean(0)
    axes = contrasts(train)
    names = [key(TEST, *b) for b in PALETTE] + ["photo"]
    pred = coordinates(axes, [values[n] - center for n in names])
    cosine = (axes[0] @ axes[1]) / np.linalg.norm(axes, axis=1).prod()
    summary = dict(
        cosine=float(cosine),
        heldout=[int(np.sum((pred[:-1, i] > 0) == np.asarray(PALETTE)[:, i])) for i in range(2)],
        predictions=dict(zip(names, pred.tolist())),
    )
    return center, axes, summary


def archive(root, kind):
    """Compare mean and spatial dispersion at the same frozen sites and noisy input."""
    folder = root / kind
    trace = folder / "trace"
    rows = read(root / "stimuli.json")["rows"]
    selection = read(folder / "selection.json")["sites"]
    names = [key(layout, *b) for layout in (*TRAIN, TEST) for b in PALETTE] + ["photo"]
    output, arrays = {}, dict(rows=rows)
    for index in [-1] + sorted({s["index"] for s in selection.values()}):
        prefix = "input" if index == -1 else f"site{index}"
        token_values = {}
        for n in names:
            if index == -1:
                data = field(trace / (n + ".sample"))[rows]
            else:
                data = activations(trace / (n + ".trace"), kind, rows)[2 * index + 1]
            token_values[n] = np.asarray(data, dtype=float)
        for stat, pool in (("mean", np.mean), ("std", np.std)):
            label = prefix + "_" + stat
            pooled = {n: pool(x, axis=0) for n, x in token_values.items()}
            center, axes, summary = fit(pooled)
            if index != -1 and stat == "mean":
                for factor in FACTORS:
                    if selection[factor]["index"] != index:
                        continue
                    if not np.array_equal(axes, np.load(folder / (factor + "-axes.npy"))):
                        raise ValueError("Inconsistent feature directions")
                    if summary["predictions"] != read(folder / "readouts.json")[factor]:
                        raise ValueError("Inconsistent readout")
            arrays[label + "_center"] = center
            arrays[label + "_axes"] = axes
            output[label] = summary
    np.savez_compressed(folder / "directions.npz", **arrays)
    save(folder / "geometry.json", output)
    for label, item in output.items():
        print(kind, label, item["heldout"], np.round(item["predictions"]["photo"], 4))


def interior(path, rows):
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError("Expected 512px square")
        a = np.asarray(image.convert("RGB"), dtype=float)
    return a.reshape(32, 16, 32, 16, 3).transpose(0, 2, 1, 3, 4).reshape(1024, 16, 16, 3)[rows]


def decoded(root, kind):
    folder = root / kind
    rows = read(root / "stimuli.json")["rows"]

    def pixels(stem):
        return interior(folder / "decoded" / (stem + ".png"), rows)

    source = key(TEST, 0, 0)
    ref = pixels(source)
    axes = np.stack([pixels(key(TEST, 1, 0)) - ref, pixels(key(TEST, 0, 1)) - ref])
    generated = pixels("photo")
    results = {}
    for i, attr in enumerate(FACTORS):
        item = {}
        for mode in ("swap", "shuffled"):
            diff = pixels(f"{attr}-{mode}-{source}") - ref
            coefs = coordinates(axes, diff)[0]
            item[mode] = dict(
                target=float(coefs[i]), cross=float(coefs[1 - i]), mae=float(abs(diff).mean())
            )
        for mode in ("mean", "random"):
            diff = pixels(f"{attr}-{mode}-photo") - generated
            item[mode] = dict(
                blue_minus_red=float((diff[..., 2] - diff[..., 0]).mean()),
                mae=float(abs(diff).mean()),
            )
        results[attr] = item
    save(folder / "decoded.json", results)
    print(kind, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("archive", "decoded"))
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    args = cli.parse_args()
    (archive if args.stage == "archive" else decoded)(args.root, args.kind)
