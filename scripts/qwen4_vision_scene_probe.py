"""Offline palm-conditioned Qwen4 vision block probes.

Select a block by leave-one-training-frame-out mean joint distance. Each fold
fits its own spatial contrast basis and ridge readout. Test images never fit
either component. Coordinates use the original 192-pixel crop.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from qwen_image21_scene_heads import (
    basis,
    features,
    localize,
    segment_prior,
    strict_hits,
    unit,
    visible,
)
from qwen_image21_scene_influence_readout import (
    HARD,
    JOINTS,
    fit,
    gaussian,
    summarize,
)
from qwen_image21_scene_search import XY, fixtures

BLOCKS = tuple(range(27))
WIDTH = 1152


def load_tap(root, name, block):
    path = root / f"{name}.layer{block}.f32"
    x = np.fromfile(path, dtype="<f4")
    if x.size != 256 * WIDTH or not np.isfinite(x).all():
        raise ValueError(f"invalid tap {path}")
    # Native order is a sequence of 8x8 groups of 2x2 patches.
    x = x.reshape(8, 8, 2, 2, WIDTH).transpose(0, 2, 1, 3, 4).reshape(256, WIDTH)
    return unit(x - x.mean(axis=0, keepdims=True))


def donors(requests):
    primary, control = [
        json.loads((requests / f"{k}.json").read_text()) for k in ("primary", "control")
    ]
    mapping = {}
    for p, c in zip(primary, control, strict=True):
        if dict(p, id=c["id"]) != c or p["id"] in mapping:
            raise ValueError("invalid matched donor request")
        mapping[p["id"]] = c["id"]
    if len(set(mapping.values())) != len(mapping) or set(mapping) & set(
        mapping.values()
    ):
        raise ValueError("donor reuse")
    return mapping


def rows(subjects, names):
    return [(name, arm) for name in names for arm in visible(subjects, name)]


def targets(samples):
    return [
        np.stack([gaussian(XY - arm[k], 12) for k in JOINTS], axis=1)
        for _, arm in samples
    ]


def fit_probe(f, subjects, train):
    labels = {name: visible(subjects, name) for name in train}
    # Only training images and annotations enter the contrast SVD.
    axes, singular = basis({i: f[i] for i in train}, labels)
    axes = axes[:, :8]
    samples = rows(subjects, train)
    z = {i: f[i] @ axes for i in f}
    model = fit(
        [features(a["palm"], projected=z[i]) for i, a in samples],
        targets(samples),
    )
    return model, z, singular, axes


def infer(model, z, samples, mapping=None, prior=None):
    return [
        localize(model, a["palm"], z=z[mapping[i] if mapping else i], prior=prior)[0]
        for i, a in samples
    ]


def metrics(pred, samples):
    result = summarize(pred, [(i, a, None, None) for i, a in samples])
    result.update(strict_hits(pred, [(i, a, None, None) for i, a in samples]))
    distances = np.asarray(
        [
            np.linalg.norm(np.asarray(p) - [a[k] for k in JOINTS], axis=1)
            for p, (_, a) in zip(pred, samples, strict=True)
        ]
    )
    result["mean_joint_px"] = float(distances.mean())
    return result


def geometry_probe(subjects, train, test):
    tr, te = rows(subjects, train), rows(subjects, test)
    model = fit([features(a["palm"]) for _, a in tr], targets(tr))
    return metrics([localize(model, a["palm"])[0] for _, a in te], te)


def encode_readout(block, model, axes):
    mean, scale, weights = model
    return dict(
        block=block,
        axes=axes.tolist(),
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=weights.tolist(),
    )


def run(taps, requests, output, images=None, *, blocks=None):
    sweep = BLOCKS if blocks is None else tuple(blocks)
    if (
        not sweep
        or len(set(sweep)) != len(sweep)
        or any(b not in BLOCKS for b in sweep)
    ):
        raise ValueError("blocks must be distinct indices in 0..26")
    subjects, train, test = fixtures()
    mapping = donors(requests)
    if set(mapping) != set(train + test):
        raise ValueError("request and fixture frame sets differ")
    train_rows, test_rows = rows(subjects, train), rows(subjects, test)
    if len(train_rows) != 9 or len(test_rows) != 47:
        raise ValueError("unexpected fixture counts")
    output.mkdir(parents=True, exist_ok=True)
    if images is not None:
        paths = {r["id"]: r["pose"] for r in json.loads(images.read_text())}
        prompts = [
            {
                "id": i,
                "pose": paths[i],
                "palms": [a["palm"] for a in visible(subjects, i)],
            }
            for i in test
        ]
        (output / "palms.json").write_text(json.dumps(prompts, allow_nan=False) + "\n")
    results = {
        "n_train": 9,
        "n_test": 47,
        "geometry": geometry_probe(subjects, train, test),
        "layers": {},
    }
    prior = segment_prior([a for _, a in train_rows])
    geom = fit([features(a["palm"]) for _, a in train_rows], targets(train_rows))
    results["paired_geometry"] = metrics(
        [localize(geom, a["palm"], prior=prior)[0] for _, a in test_rows], test_rows
    )
    examples = {i: [] for i in HARD}
    for i, a in test_rows:
        if i in examples:
            examples[i].append({**{k: a[k] for k in ("palm", *JOINTS)}, "methods": {}})
    selection = {}
    best = None
    for block in sweep:
        f = {i: load_tap(taps, i, block) for i in train + test + list(mapping.values())}
        folds = []
        for held in train:
            keep = [i for i in train if i != held]
            model, z, _, _ = fit_probe({i: f[i] for i in keep + [held]}, subjects, keep)
            folds.append(
                metrics(
                    infer(model, z, rows(subjects, [held])), rows(subjects, [held])
                )["mean_joint_px"]
            )
        # No held-out test labels participate in block selection.
        selection[str(block)] = {
            "fold_mean_joint_px": folds,
            "mean": float(np.mean(folds)),
        }
        model, z, singular, axes = fit_probe(f, subjects, train)
        readout = encode_readout(block, model, axes)
        if blocks is not None:
            (output / f"readout-{block}.json").write_text(
                json.dumps(readout, allow_nan=False) + "\n"
            )
        key = (selection[str(block)]["mean"], block)
        if best is None or key < best[0]:
            best = (key, readout)
        pred = infer(model, z, test_rows)
        wrong = infer(model, z, test_rows, mapping)
        paired = infer(model, z, test_rows, prior=prior)
        paired_wrong = infer(model, z, test_rows, mapping, prior)
        results["layers"][str(block)] = {
            "image": metrics(pred, test_rows),
            "donor": metrics(wrong, test_rows),
            "paired_image": metrics(paired, test_rows),
            "paired_donor": metrics(paired_wrong, test_rows),
            "contrast_energy_rank8": float(
                np.sum(singular[:8] ** 2) / max(np.sum(singular**2), 1e-12)
            ),
            "arms": [
                {
                    "id": i,
                    "palm": a["palm"],
                    "targets": {k: a[k] for k in JOINTS},
                    "image": dict(zip(JOINTS, p)),
                    "donor": dict(zip(JOINTS, d)),
                    "paired_image": dict(zip(JOINTS, q)),
                    "paired_donor": dict(zip(JOINTS, w)),
                }
                for (i, a), p, d, q, w in zip(
                    test_rows, pred, wrong, paired, paired_wrong, strict=True
                )
            ],
        }
        cursor = {i: 0 for i in HARD}
        for (i, a), p in zip(test_rows, pred, strict=True):
            if i not in examples:
                continue
            for label, spatial in (
                (f"Block {block}", None),
                (f"Paired {block}", prior),
            ):
                points, scores = localize(model, a["palm"], z=z[i], prior=spatial)
                item = dict(zip(JOINTS, points))
                item.update(
                    {k + "_map": scores[:, j].tolist() for j, k in enumerate(JOINTS)}
                )
                examples[i][cursor[i]]["methods"][label] = item
            cursor[i] += 1
        del f, z
        print(
            f"block {block} train CV {selection[str(block)]['mean']:.2f}px", flush=True
        )
    # The chosen readout is the training-only fit evaluated above.
    _, readout = best
    chosen = readout["block"]
    results["selected_block"] = chosen
    for name, data in (
        ("readout.json", readout),
        ("clicks.json", [{"id": i, "palm": a["palm"]} for i, a in test_rows]),
        ("selection.json", selection),
        ("results.json", results),
        (
            "examples.json",
            {
                "frames": [{"id": i, "arms": examples[i]} for i in HARD],
                "heads": [],
                "preferred": f"Block {chosen}",
                "title": "Qwen 4 Vision",
                "subtitle": (
                    f"Block {chosen} was selected on training frames only. "
                    "Paired adds a learned elbow-to-shoulder offset. "
                    "A hit requires both joints within 12 px and closer to the selected arm."
                ),
                "blocks": list(sweep),
            },
        ),
    ):
        (output / name).write_text(json.dumps(data, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taps", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--images",
        type=Path,
        help="Capture manifest for exporting native palm requests",
    )
    parser.add_argument(
        "--blocks",
        type=int,
        nargs="+",
        metavar="N",
        help="Fit only these blocks and export a native readout-N.json for each",
    )
    args = parser.parse_args()
    run(args.taps, args.requests, args.output, args.images, blocks=args.blocks)


if __name__ == "__main__":
    main()
