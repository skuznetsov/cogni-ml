"""Score interaction of signed virtual drag and contact weakening on remote cells."""

import argparse
import json
from pathlib import Path

import numpy as np

from hy_contact_probe import inputs
from hy_contact_score import higher_wins
from hy_drag_probe import remote, BLOCKS
from hy_pivot_score import audit


def ratio(means):
    if np.any(means[2:] <= 0):
        raise ValueError("Missing sham response")
    return (means[:2] / means[2:]).tolist()


def readout(fields, scale, along, cells, grab):
    if (
        fields.shape != (BLOCKS, 2, 4, 2, 64)
        or scale.shape != (BLOCKS, 2)
        or along.shape != (BLOCKS, 2, 4)
        or not all(np.isfinite(a).all() for a in (fields, scale, along))
        or (fields < 0).any()
        or (scale <= 1e-12).any()
        or grab in np.ravel(cells)
    ):
        raise ValueError("Invalid observations or overlapping grab")
    f = fields.astype(float)
    keep = remote(cells, grab)
    squares = f[..., keep] ** 2
    # RMS across axes and cells inside each block. Divide only after layer averaging.
    by_block = np.sqrt(squares.mean(axis=(-1, -2)))
    means = by_block.mean(axis=0)
    axis_means = np.sqrt(squares.mean(axis=-1)).mean(axis=0)
    # Post-hoc locality challenge. Keep the original clean normalization.
    u = np.arange(64)
    far = keep & (np.maximum(abs(u % 8 - grab % 8), abs(u // 8 - grab // 8)) > 1)
    far_means = np.sqrt((f[..., far] ** 2).mean(axis=(-1, -2))).mean(axis=0)
    maps = np.sqrt((f[:, :, :2] ** 2).mean(axis=3)).mean(axis=0)
    scores = {}
    panels = {}
    for i, name in enumerate(("attention", "ffn")):
        scores[name] = ratio(means[i])
        scores[name + "_raw"] = means[i, :2].tolist()
        scores[name + "_sham"] = means[i, 2:].tolist()
        for j, axis in enumerate(("x", "y")):
            scores[name + "_" + axis] = ratio(axis_means[i, :, j])
        scores[name + "_far"] = ratio(far_means[i])
        panels[name] = maps[i].tolist()
    return scores, panels, by_block.transpose(1, 2, 0).tolist()


def run(root):
    jobs = {k: (j, d) for k, j, d in inputs(root)}
    rows = json.loads((root / "labels.json").read_text())
    audit([r | jobs[r["key"]][0] for r in rows], jobs)
    if {p.stem for p in (root / "maps").glob("*.npz")} != jobs.keys():
        raise ValueError("Expected exact coverage of inference queries")
    results, cases = {}, []
    for row in rows:
        key = row["key"]
        job, (_, cells, grab) = jobs[key]
        with np.load(root / "maps" / (key + ".npz")) as data:
            if cells != data["cells"].tolist() or grab != data["grab"].item():
                raise ValueError("Intervention geometry changed")
            scores, maps, profile = readout(
                data["fields"], data["scale"], data["along"], cells, grab
            )
        results[row["id"]] = scores
        cases.append(
            dict(
                **row,
                image=job["image"],
                points=job["points"],
                grab=job["grab"],
                cells=cells,
                maps=maps,
                profile=profile,
                scores=scores,
            )
        )
    report = higher_wins(rows, results)
    for name, data in (
        ("summary", report),
        ("verdicts", results),
        ("gallery", dict(cases=cases)),
    ):
        (root / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print("Complete pairs / individual wins. Unpaired clips show wins only.")
    for name, methods in report.items():
        print(
            name,
            " ".join(
                f"{k}={r.get('both', '-')}/{r['wins']}" for k, r in methods.items()
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
