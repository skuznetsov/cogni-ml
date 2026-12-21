"""Retrospective controls for the four peripheral sites in the frozen joint study."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import hy_decoy_score as decoy
from hy_insert_score import aggregate, project, report
from hy_pivot_encode import pixels
from hy_qk_probe import records
from hy_qk_score import layers, unit


def upstream(data, jobs):
    """Use the same bilinear sites, spatial centering and unit norm as Z."""
    raw, pooled, centered = [], [], []
    for key, z, w in data:
        im = pixels(jobs[key]["image"])
        rgb = im.reshape(8, 32, 8, 32, 3).mean((1, 3)).reshape(64, 3)
        raw.append(w[1:] @ z.astype(float))
        pooled.append(w[1:] @ rgb)
        centered.append(w[1:] @ (rgb - rgb.mean(0)))
    return {
        "rgb8_raw": unit(np.stack(pooled)),
        "rgb8": unit(np.stack(centered)),
        "z_raw": unit(np.stack(raw)),
    }


def measurements(root, replica, before, after, jobs):
    yield from upstream(before + after, jobs).items()
    for (i, a), (j, b) in zip(
        layers(root, before, False, inserts=True),
        layers(replica, after, False, inserts=True),
        strict=True,
    ):
        if i != j:
            raise ValueError("Inconsistent block indices")
        for name in ("z",) if i == -1 else ("h", "q", "k"):
            x = np.concatenate([a[name], b[name]])[:, 1:]
            if i == 0:
                yield name + "0", x
            yield name, x


def evaluate(parts, ids):
    """Apply the opposite-parity reference bank to each individual image."""
    ids = np.asarray(ids)
    if ids.shape != (8, 2):
        raise ValueError("Expected eight ordered pairs")
    scores = np.stack([aggregate(p)[0] for p in parts])
    pairs = scores[np.arange(8)[:, None] % 2, ids]
    return report(pairs) | {"pairs": pairs.tolist()}


def replay(result, original, replica):
    """Catch wrong fold, site, head normalization or mixing of the two panels."""
    for name in ("q", "k"):
        key = name + "_outer"
        expected = {
            (r["layout"], r["trim"], r["truth"]): r["adapted"][key]
            for r in original["cases"]
        }
        for panel, trim in (
            ("plain", ("plain", "plain")),
            ("misleading", ("rails", "ring")),
        ):
            pairs = [
                [expected[i, trim[0], "hinge"], expected[i, trim[1], "slide"]]
                for i in range(8)
            ]
            np.testing.assert_allclose(
                result[name][panel]["pairs"], pairs, rtol=0, atol=1e-12
            )
        np.testing.assert_allclose(
            result[name]["replica"]["pairs"], replica[key]["pairs"], rtol=0, atol=1e-12
        )


def run(root):
    replica = root / "replica"
    _, _, old, keys, _ = decoy.panel(root, decoy.validate)
    rows, _, new, _, _ = decoy.panel(replica, decoy.validate_holdout)
    decoy.disjoint(old, new)
    before, after = [list(records(p, False, inserts=True)) for p in (root, replica)]
    index = {k: i for i, (k, _, _) in enumerate(before + after)}
    refs = decoy.banks(index, keys, [])[1:]
    panels = {
        "plain": [[index[k] for k in keys[i, "plain"]] for i in range(8)],
        "misleading": [
            [index[keys[i, "rails"][0]], index[keys[i, "ring"][1]]] for i in range(8)
        ],
        "replica": [
            [index[k] for k in r["keys"]]
            for r in sorted(rows, key=lambda r: r["layout"])
        ],
    }
    parts = defaultdict(lambda: [[], []])
    for name, x in measurements(root, replica, before, after, old | new):
        for acc, ref in zip(parts[name], refs, strict=True):
            acc.append(project(x, ref))
    result = {
        name: {p: evaluate(acc, ids) for p, ids in panels.items()}
        for name, acc in parts.items()
    }
    replay(
        result,
        json.loads((root / "results.json").read_text()),
        json.loads((replica / "holdout.json").read_text()),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.panel), indent=2, allow_nan=False))
