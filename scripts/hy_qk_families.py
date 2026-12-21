"""Separate mechanism family recognition from transfer of joint constraints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from hy_pivot_encode import requests
from hy_qk_probe import records
from hy_qk_score import layers, unit, write
from qwen4_drag_mechanisms import MECHANISMS

ROLES = ("root", "elbow", "tip")


def align(root, jobs):
    labels = json.loads((root / "labels.json").read_text())
    keyed = {r["key"]: r for r in labels}
    expected = {
        (kind, split, i)
        for kind in MECHANISMS
        for split, indices in (
            ("reference", range(24)),
            ("repeat", range(1000, 1024)),
            ("transfer", range(12)),
        )
        for i in indices
    }
    if (
        len(labels) != len(jobs)
        or len(jobs) != len(expected)
        or keyed.keys() != jobs.keys()
        or len({Path(j["image"]).stem for j in jobs.values()}) != len(jobs)
        or {(r["kind"], r["split"], r["index"]) for r in labels} != expected
    ):
        raise ValueError("Incomplete or overlapping joint panel")
    return [keyed[key] | job for key, job in jobs.items()]


def class_scores(x, y, ref):
    """Average per-head cosine to class centroids. Only reference labels enter."""
    if x.ndim != 4 or len(x) != len(y) or set(y[ref]) != {0, 1, 2}:
        raise ValueError("Expected three reference classes")
    centers = np.stack(
        [unit(x[ref & (y == i)].mean(axis=0)) for i in range(len(MECHANISMS))]
    )
    return np.einsum("nphd,cphd->npc", x, centers) / x.shape[2]


def transfer(scores, y, hinge):
    """Compare only two reference families. Withhold the entire other hinge family."""
    slider = MECHANISMS.index("slider")
    other = next(i for i in range(len(MECHANISMS)) if i not in (slider, hinge))
    a, b = scores[:, hinge], scores[:, slider]
    return dict(
        withheld=MECHANISMS[other],
        hinge_hits=int(np.sum((y == other) & (a > b))),
        hinges=int(np.sum(y == other)),
        slide_hits=int(np.sum((y == slider) & (b > a))),
        slides=int(np.sum(y == slider)),
    )


def predict(scores):
    winner = scores == scores.max(axis=-1, keepdims=True)
    return np.where(winner.sum(axis=-1) == 1, winner.argmax(-1), scores.shape[-1])


def role_score(x, ref):
    # Batch each point as an independent observation. Never assign by slot number.
    samples = x.reshape(len(x) * 3, 1, *x.shape[2:])
    classes = np.tile(np.arange(3), len(x))
    return class_scores(samples, classes, ref.repeat(3)).reshape(len(x), 3, 3)


def recalibrate(x, splits, indices, bank):
    """Exploratory two-fold transfer with equal numbers of original or alternate arms."""
    out = np.zeros((len(x), 3, 3))
    for start in (0, 6):
        test = (splits == "transfer") & (indices >= start) & (indices < start + 6)
        ref = (splits == bank) & (indices >= 6 - start) & (indices < 12 - start)
        if test.sum() != 6 or ref.sum() != 6 or np.any(ref & test):
            raise ValueError("Invalid calibration fold")
        out[test] = role_score(x, ref)[test]
    return out[splits == "transfer"]


def arm_report(scores):
    if scores.shape[1:] != (3, 3) or not np.isfinite(scores).all():
        raise ValueError("Invalid arm scores")
    pred = predict(scores)
    ok = pred == np.arange(3)
    return dict(
        correct=int(ok.sum()),
        total=ok.size,
        complete=int(ok.all(-1).sum()),
        arms=len(scores),
        confusion=[np.bincount(v, minlength=4).tolist() for v in pred.T],
    )


def evaluate(scores, y):
    if scores.shape != (len(y), len(MECHANISMS)) or not np.isfinite(scores).all():
        raise ValueError("Missing or invalid class scores")
    pred = predict(scores)
    confusion = np.zeros((len(MECHANISMS), len(MECHANISMS) + 1), int)
    np.add.at(confusion, (y, pred), 1)
    return dict(
        correct=int(np.sum(pred == y)),
        total=len(y),
        confusion=confusion.tolist(),
        by_reference={
            k: transfer(scores, y, i) for i, k in enumerate(MECHANISMS) if k != "slider"
        },
    )


def run(root):
    folder = root / "types"
    jobs = requests(folder)
    rows = align(folder, jobs)
    data = list(records(folder, True))
    if [r[0] for r in data] != list(jobs):
        raise ValueError("Joint order changed")
    y = np.array([MECHANISMS.index(r["kind"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    ref = split == "reference"
    xy = np.array([r["grab"] for r in rows])
    means = np.stack([xy[ref & (y == i)].mean(0) for i in range(len(MECHANISMS))])
    arms = y == MECHANISMS.index("two_link_arm")
    arm_rows = [r for i, r in enumerate(rows) if arms[i]]
    sites = json.loads((folder / "sites.json").read_text())
    coords = np.array(
        [[sites[r["key"]][0], r["grab"], sites[r["key"]][1]] for r in arm_rows]
    )
    arm_means = coords[ref[arms]].mean(axis=0)
    collected, parts = defaultdict(list), defaultdict(list)
    few = defaultdict(list)
    arm_indices = np.array([r["index"] for r in arm_rows])
    for _, obs in layers(folder, data, True):
        for k, x in obs.items():
            p = class_scores(x[:, :2], y, ref)
            points = x[arms][:, [2, 0, 3]]
            parts[k].append(role_score(points, ref[arms]))
            for bank in ("reference", "transfer"):
                few[bank + "_" + k].append(
                    recalibrate(points, split[arms], arm_indices, bank)
                )
            collected[k].append(p[:, 0])
            collected[k + "_center"].append(p[:, 1])
    scores = {k: np.mean(a, axis=0) for k, a in collected.items()}
    scores["xy"] = -np.linalg.norm(xy[:, None] - means, axis=-1)
    part_scores = {k: np.mean(a, axis=0) for k, a in parts.items()}
    part_scores["xy"] = -np.linalg.norm(coords[:, :, None] - arm_means, axis=-1)
    summary, within = {}, {}
    for name in ("repeat", "transfer"):
        keep = split == name
        summary[name] = {k: evaluate(v[keep], y[keep]) for k, v in scores.items()}
        within[name] = {k: arm_report(v[keep[arms]]) for k, v in part_scores.items()}
        print(
            name,
            "within arm",
            [(k, v["correct"], v["complete"]) for k, v in within[name].items()],
        )
        for k, s in summary[name].items():
            print(
                name,
                k,
                s["correct"],
                s["total"],
                [
                    (r["withheld"], r["hinge_hits"], r["slide_hits"])
                    for r in s["by_reference"].values()
                ],
            )
    write(folder, "summary", summary)
    write(folder, "within", within)
    write(
        folder,
        "calibration",
        {k: arm_report(np.mean(v, axis=0)) for k, v in few.items()},
    )
    joints = {
        r["key"]: dict(
            sites=coords[i].tolist(),
            predictions={k: predict(v[i]).tolist() for k, v in part_scores.items()},
        )
        for i, r in enumerate(arm_rows)
        if r["split"] != "reference"
    }
    display = [
        r | dict(scores={k: v[i].tolist() for k, v in scores.items()})
        for i, r in enumerate(rows)
        if not ref[i]
    ]
    display.sort(key=lambda r: (r["split"], r["index"], MECHANISMS.index(r["kind"])))
    for r in display:
        if r["key"] in joints:
            r.update(joints[r["key"]])
    contacts = json.loads((root / "contacts.json").read_text())
    write(
        root,
        "gallery",
        dict(
            **contacts,
            types=display,
            kinds=MECHANISMS,
            transfer=summary,
            within=within,
            roles=ROLES,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
