"""Apply the preregistered readouts after model evaluation. Ties never win."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from hy_pivot_encode import pixels, requests
from hy_pivot_inputs import path_gap


def weights(points, n=8):
    grid = np.asarray(points, float)
    if grid.ndim != 2 or grid.shape[1] != 2 or not np.all((grid >= 0) & (grid < 256)):
        raise ValueError("Expected in-frame image coordinates")
    coords = (grid + 0.5) * n / 256 - 0.5
    d = np.abs(coords[:, :, None] - np.arange(n))
    v = np.maximum(1 - d, 0)
    w = (v[:, 1, :, None] * v[:, 0, None, :]).reshape(len(grid), n * n)
    return w / w.sum(axis=1, keepdims=True)


def cosine(x):
    z = x.reshape(64, -1).astype(float)
    z -= z.mean(axis=0)
    z /= np.maximum(1e-12, np.linalg.norm(z, axis=1, keepdims=True))
    return z @ z.T


def continuity(sim, points, feet, *, normalize=False):
    """Lower loss for stronger average association along the supplied posts."""
    values = []
    for p, f in zip(points, feet, strict=True):
        w = weights(np.linspace(p, f, 5))
        gram = w @ sim @ w.T
        if normalize:
            # Re-normalize interpolated embeddings. Bilinear interpolation
            # changes their lengths depending on the phase of the patch grid.
            norm = np.sqrt(np.maximum(gram.diagonal(), 1e-12))
            gram = gram / norm[:, None] / norm[None, :]
        values.append(-float(np.diag(gram, 1).mean()))
    return values


def scores(root, queries, row):
    key = row["key"]
    req = queries[key]
    if req != {"image": row["frames"][0], "grab": row["grab"]}:
        raise ValueError("Query mismatch")
    rgb = pixels(req["image"])
    z = np.load(root / "encodings" / (Path(req["image"]).stem + ".npy"))
    click = np.floor(np.asarray(req["grab"]) / 32).astype(int)
    j = click[1] * 8 + click[0]
    w = weights(row["points"])
    maps = {}
    with np.load(root / "maps" / (key + ".npz")) as f:
        mats = dict(zip(("attention", "ffn"), f["affinity"], strict=True))
        for name in (
            "attention",
            "ffn",
            "att_response",
            "ffn_response",
            "state_response",
        ):
            field = f[name].astype(float)
            if field.shape != (54, 64) or not np.isfinite(field).all():
                raise ValueError("Expected 54 blocks")
            if name in mats and not np.allclose(
                field.mean(0), mats[name][j], rtol=1e-6, atol=1e-8
            ):
                raise ValueError("Click and dense maps disagree")
            maps[name] = field.mean(0)
    mats.update(dcae=cosine(z), rgb=cosine(rgb.reshape(8, 32, 8, 32, 3).mean((1, 3))))
    for k in ("dcae", "rgb"):
        maps[k] = mats[k][j]
    # No direct readout from the token carrying the virtual impulse.
    remote = w.copy()
    remote[:, j] = 0
    if (remote.sum(1) == 0).any():
        raise ValueError("Click coincides with a candidate")
    remote /= remote.sum(1, keepdims=True)
    values = {
        k: ((remote if k.endswith("_response") else w) @ v).tolist()
        for k, v in maps.items()
    }
    if "feet" in row or row["group"].endswith("_mount"):
        feet = row.get("feet", [[x, 9] for x, y in row["points"]])
        for name, m in mats.items():
            values["path_" + name] = continuity(m, row["points"], feet)
            if name != "attention":
                values["unit_" + name] = continuity(
                    m, row["points"], feet, normalize=True
                )
        values["gap"] = path_gap(rgb, row["points"], feet)
    return values


def summarize(rows, results):
    if len({r["id"] for r in rows}) != len(rows) or set(results) != {
        r["id"] for r in rows
    }:
        raise ValueError("Missing or duplicate cases")
    groups = defaultdict(list)
    for row in rows:
        name = row["group"] if row["group"] != "bar" else row["pair"].split("-")[0]
        groups[name].append(row)
    summary = {}
    for group, items in groups.items():
        out = summary[group] = {}
        methods = results[items[0]["id"]].keys()
        if not methods or any(results[r["id"]].keys() != methods for r in items):
            raise ValueError("Inconsistent methods")
        for method in methods:
            pairs = defaultdict(dict)
            wins = ties = 0
            for row in items:
                values = results[row["id"]][method]
                if (
                    len(values) != 2
                    or not np.isfinite(values).all()
                    or row["answer"] not in (0, 1)
                ):
                    raise ValueError("Invalid readout")
                ans = row["answer"]
                ok = values[ans] < values[1 - ans]
                wins += int(ok)
                ties += int(values[0] == values[1])
                if ans in pairs[row["pair"]]:
                    raise ValueError("Duplicate paired support")
                pairs[row["pair"]][ans] = values[0] - values[1]
            entry = out[method] = dict(wins=wins, views=len(items), ties=ties)
            if group != "real":
                if any(set(v) != {0, 1} for v in pairs.values()):
                    raise ValueError("Missing counterfactual")
                # A change in margin needs both views, unlike the classifier.
                entry.update(
                    both=sum(v[0] < 0 < v[1] for v in pairs.values()),
                    direction=sum(v[0] < v[1] for v in pairs.values()),
                    pairs=len(pairs),
                )
    return summary


def audit(rows, queries):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair"]].append(row)
    if set(queries) != {r["key"] for r in rows}:
        raise ValueError("Unmatched request keys")
    for items in pairs.values():
        a = items[0]
        if a["group"] == "real":
            continue
        if len(items) != 2 or {r["answer"] for r in items} != {0, 1}:
            raise ValueError("Incomplete pair")
        b = items[1]
        if any(a.get(k) != b.get(k) for k in ("grab", "points", "group", "feet")):
            raise ValueError("Changed grab or candidates")
        if (a["key"] == b["key"]) != (a["group"] in {"hidden", "ninja", "carton"}):
            raise ValueError("Unexpected first-frame identity")


def run(root):
    q = requests(root)
    rows = json.loads((root / "cases.json").read_text())
    audit(rows, q)
    results = {r["id"]: scores(root, q, r) for r in rows}
    report = summarize(rows, results)
    for name, data in (("verdicts", results), ("summary", report)):
        (root / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    for g, ms in report.items():
        print(
            g,
            "views/both",
            " ".join(f"{k}={v['wins']}/{v.get('both', '-')}" for k, v in ms.items()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
