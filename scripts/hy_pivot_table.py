"""Independent click-to-object check on saved one-frame Scene Lab sources."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from hy_pivot_probe import run, cosine_map


def requests(old):
    rows = [
        r for r in json.loads((old / "cases.json").read_text()) if "-sand-" in r["id"]
    ]
    if len({r["id"] for r in rows}) != 8 or len(rows) != 8:
        raise ValueError("Expected two reconstructions of two layouts with two clicks")
    sources = {}
    for r in rows:
        with np.load(old / "hy" / (r["id"] + ".npz")) as d:
            z = d["source"]
            if (
                z.shape != (16, 16, 32)
                or "target_source" in d
                or not np.array_equal(z, sources.setdefault(r["image"], z))
            ):
                raise ValueError(
                    "Expected a common one-frame source for each pair of clicks"
                )
        yield r, z


def membership(rows, old, directory):
    report = {}
    for r, z in rows:
        key = r["id"]
        grab = np.floor(np.array(r["point"]) / 32).astype(int)
        with np.load(old / "labels" / (key + ".npz")) as labels:

            def mask(name):
                return labels[name].reshape(16, 2, 16, 2).mean((1, 3)) >= 0.5

            own = mask("mobile")
            other = mask("neighbor") & ~own
            px, py = np.floor(np.array(r["point"]) / 16).astype(int)
            if not labels["mobile"][py, px] or not own[grab[1], grab[0]]:
                raise ValueError("Click must be on the mobile object")
        yy, xx = np.indices((16, 16))
        radius = np.rint(np.hypot(xx - grab[0], yy - grab[1]))
        a, b = np.where(
            (own.ravel()[:, None] & other.ravel()[None, :])
            & (radius.ravel()[:, None] == radius.ravel()[None, :])
            & (radius.ravel()[:, None] > 0)
        )
        if not len(a):
            report[key] = {"comparisons": 0}
            continue
        with np.load(directory / (key + ".npz")) as d:
            maps = {
                name: d[name].astype(float).mean(0)
                for name in d.files
                if name != "affinity"
            }
        with Image.open(r["image"]) as im:
            rgb = (
                np.array(im.convert("RGB"), np.float64)
                .reshape(16, 32, 16, 32, 3)
                .mean((1, 3))
            )
        for name, features in (("dcae", z), ("rgb", rgb)):
            x = torch.tensor(features.reshape(1, 256, -1), dtype=torch.float64)
            maps[name] = cosine_map(x)[0, grab[1] * 16 + grab[0]].numpy()
        maps["distance"] = -np.hypot(xx - grab[0], yy - grab[1]).ravel()
        rates = {
            k: float(np.mean((v[a] > v[b]) + 0.5 * (v[a] == v[b])))
            for k, v in maps.items()
        }
        report[key] = dict(comparisons=len(a), rates=rates)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    rows = list(requests(args.old))
    folder = args.root / "table-maps"
    if not args.score_only:
        run(
            [(r["id"], z, (np.array(r["point"]) / 2).tolist()) for r, z in rows],
            folder,
            torch.device("mps"),
            batch=2,
        )
    result = membership(rows, args.old, folder)
    (args.root / "membership.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
