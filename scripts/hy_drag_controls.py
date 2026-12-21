"""Paint-direction crossover and decoder checks. Never used to choose a support."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import hy_contact_decode as decoder
import hy_drag_probe as probe
import hy_drag_score as score


def matched(root):
    rows = json.loads((root / "labels.json").read_text())
    by_id = {r["id"]: r for r in rows if r["group"] in {"paint", "plain"}}
    pairs = []
    for name, a in by_id.items():
        if a["group"] == "paint":
            b = by_id[name.replace("paint-", "plain-", 1)]
            if b["group"] != "plain" or a["answer"] != b["answer"]:
                raise ValueError("Mismatched reference view")
            pairs.append((a, b))
    if len(pairs) != 16 or len(by_id) != 32:
        raise ValueError("Incomplete paint panel")
    return pairs


def cross(root):
    """Borrow both intervention directions, preserving the original baseline."""
    jobs = {k: j for k, j, _ in probe.inputs(root)}
    folder = root / "cross"
    folder.mkdir(exist_ok=False)
    pairs = matched(root)
    donors = {}
    labels = []
    for a, b in pairs:
        x, y = a["key"], b["key"]
        if x == y or any(jobs[x][k] != jobs[y][k] for k in ("points", "feet", "grab")):
            raise ValueError("Expected equal geometry and distinct stills")
        donors.update({x: y, y: x})
        labels.extend([a, b])
    for name, data in (
        ("inputs", {k: jobs[k] for k in donors}),
        ("directions", donors),
        ("labels", labels),
    ):
        (folder / (name + ".json")).write_text(json.dumps(data, indent=2))
    probe.run(folder, torch.device("mps"), donors=donors)
    score.run(folder)


def flips(root):
    own = json.loads((root / "verdicts.json").read_text())
    other = json.loads((root / "cross" / "verdicts.json").read_text())
    for name in ("attention", "ffn"):

        def choice(scores, row):
            a, b = scores[row["id"]][name]
            return np.sign(a - b)

        table = np.array(
            [
                [[choice(own, a), choice(other, a)], [choice(other, b), choice(own, b)]]
                for a, b in matched(root)
            ]
        )
        # Table axes are example, base image and vector donor. Painted comes first.
        print(
            name,
            "own flips",
            int((table[:, 0, 0] != table[:, 1, 1]).sum()),
            "base flips at fixed directions",
            (table[:, 0] != table[:, 1]).sum(0).tolist(),
            "vector flips at fixed base",
            (table[:, :, 0] != table[:, :, 1]).sum(0).tolist(),
        )


def decompose(fields, along, cells, grab):
    """Per intervention, retain size, projection, orthogonal fraction and peak proximity."""
    keep = probe.remote(cells, grab)
    energy = (fields[..., keep] ** 2).mean(axis=(-1, -2))
    if np.any(energy + 1e-7 < along**2) or np.any(energy.sum(0) <= 0):
        raise ValueError("Invalid signed projection or zero interaction")
    orth = 1 - (along**2).sum(0) / energy.sum(0)
    field = np.sqrt((fields**2).mean(axis=-2)).mean(axis=0)
    field[..., ~keep] = -1
    peak = field.argmax(axis=-1)
    near = np.maximum(abs(peak // 8 - grab // 8), abs(peak % 8 - grab % 8)) <= 1
    return np.stack([np.sqrt(energy).mean(0), along.mean(0), orth, near], axis=-1)


def geometry(root):
    """Descriptive only. Do not use the outcome labels to select a metric."""
    rows = json.loads((root / "labels.json").read_text())
    profiles = {
        r["id"]: r["profile"]
        for r in json.loads((root / "gallery.json").read_text())["cases"]
    }
    groups = {
        "ordinary": {"near", "remote", "near_new", "remote_new"},
        "matched": {"paint", "plain"},
        "mounts": {"ninja_mount", "carton_mount"},
    }
    summary = {}
    for name, sources in groups.items():
        obs = []
        for r in rows:
            if r["group"] in sources:
                with np.load(root / "maps" / (r["key"] + ".npz")) as d:
                    obs.append(
                        decompose(
                            d["fields"].astype(float),
                            d["along"].astype(float),
                            d["cells"],
                            int(d["grab"].item()),
                        )
                    )
        a = np.stack(obs)
        bands = (
            np.array([profiles[r["id"]] for r in rows if r["group"] in sources])
            .reshape(len(obs), 2, 4, 3, 18)
            .mean(-1)
        )
        np.testing.assert_allclose(bands.mean(-1), a[:, :, :, 0], rtol=1e-10)
        result = summary[name] = {}
        for i, metric in enumerate(("attention", "ffn")):
            result[metric] = {}
            for treatment, items in (("cut", a[:, i, :2]), ("sham", a[:, i, 2:])):
                size, parallel, orthogonal = np.median(items[:, :, :3], axis=(0, 1))
                by_depth = bands[:, i, :2] if treatment == "cut" else bands[:, i, 2:]
                result[metric][treatment] = dict(
                    median_by_third=np.median(by_depth, axis=(0, 1)).tolist(),
                    median_rms=size,
                    median_projection=parallel,
                    median_orthogonal_fraction=orthogonal,
                    near_peaks=int(items[:, :, 3].sum()),
                    count=items.shape[0] * items.shape[1],
                )
    (root / "geometry.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


def decode(root):
    """Restore the grab exactly to isolate the effect of the post perturbation."""
    jobs = {k: (j, d) for k, j, d in probe.inputs(root)}
    model = decoder.load_decoder()
    measures = []
    groups = {
        "paint-00",
        "paint-01",
        "plain-00",
        "plain-01",
        "near-00",
        "remote-00",
        "photo-00-mount",
        "photo-02-mount",
    }
    for r in json.loads((root / "labels.json").read_text()):
        if r["pair"] not in groups:
            continue
        job, (views, cells, grab) = jobs[r["key"]]
        a = probe.factorial(views, cells, grab)[:, 0, 0].copy()
        a[:, grab] = views[0, grab]
        images = decoder.decode_case(model, a.reshape(5, 8, 8, 32))
        level = decoder.contrast(images, np.array(job["points"]), np.array(job["feet"]))
        for side in range(2):
            measures.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    side=side,
                    intact=side == r["answer"],
                    clean=level[0, side],
                    cut=level[1 + side, side],
                    sham=level[3 + side, side],
                )
            )
        print(r["id"], len(measures), "edits", flush=True)
    if len(measures) != len(groups) * 4:
        raise ValueError("Incomplete reconstruction controls")
    (root / "contrast.json").write_text(json.dumps(measures, indent=2, allow_nan=False))
    for name in ("cut", "sham"):
        ds = np.array([r["clean"] - r[name] for r in measures])
        print(
            name,
            "contrast fell",
            int(sum(ds > 0)),
            "of",
            len(ds),
            "median drop",
            np.median(ds),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("check", choices=("cross", "flips", "decode", "geometry"))
    args = p.parse_args()
    {"cross": cross, "flips": flips, "decode": decode, "geometry": geometry}[
        args.check
    ](args.root)
