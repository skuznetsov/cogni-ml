"""Compare signed single-image joint decisions and paired ordering on a fixed panel."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from hy_insert_panel import GROUPS
from hy_pivot_encode import pixels, requests
from hy_qk_probe import records
from hy_qk_score import layers, unit, write

METHODS = {
    "qk": "Q → K · all directed pairs",
    "logit": "Q → K · rotary logits",
    "qk_outer": "Q → K · drop center",
    "qk_base": "Q ↔ K · arm and base only",
    "qk_fixed": "Q → K · fixed neighbors",
    "qq": "Q ↔ Q",
    "kk": "K ↔ K",
    "hh": "H ↔ H · pre-projection",
    "zz": "Z ↔ Z · encoder",
    "q": "Q · center",
    "k": "K · center",
    "h": "H · center",
    "z": "Z · center",
    "rgb": "RGB · center crop",
    "aligned": "RGB · aligned, normalized",
    "outer": "RGB · outside insert",
}


def validate(rows, jobs, sites, images):
    """Reject label leaks, missing pairs, displaced sites and uncontrolled changes."""
    expected = {
        (group, i + 100 * (group == "reference")) for group in GROUPS for i in range(8)
    }
    if (
        len(rows) != len(expected)
        or {(r["group"], r["layout"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete layout split")
    keys = [k for r in rows for k in r["keys"]]
    if (
        set(keys) != jobs.keys()
        or jobs.keys() != sites.keys()
        or len(jobs) != 88
        or len({Path(j["image"]).stem for j in jobs.values()}) != 88
    ):
        raise ValueError("Unexpected reuse or missing image")
    geometry = {}
    dy, dx = np.indices((256, 256))
    for row in rows:
        a, b = row["keys"]
        points = sites[a]
        if (
            points != sites[b]
            or points != geometry.setdefault(row["layout"], points)
            or any(jobs[k]["grab"] != points[0] for k in (a, b))
        ):
            raise ValueError("Changed geometry within layout")
        x, y = points[0]
        dist = (dx - x) ** 2 + (dy - y) ** 2
        diff = np.any(images[a] != images[b], axis=2)
        hidden = row["group"] == "hidden"
        if (
            (a == b) != hidden
            or diff.any() == hidden
            or diff[(dist > 40**2) | (dist <= 5**2)].any()
        ):
            raise ValueError(
                "Invalid hidden pair or changes outside the insert annulus"
            )


def pixel_features(image, sites):
    (x, y), left, right = sites[:3]
    crop = image[y - 32 : y + 33, x - 32 : x + 33].astype(float)
    yy, xx = np.indices(image.shape[:2])
    outer = image[(xx - x) ** 2 + (yy - y) ** 2 > 40**2].mean(axis=0)
    c, s = unit(np.subtract(right, left))
    v, u = np.indices((72, 72), dtype=np.float32) - 35.5
    aligned = cv2.remap(
        image,
        (x + c * u - s * v).astype(np.float32),
        (y + s * u + c * v).astype(np.float32),
        cv2.INTER_LINEAR,
    ).astype(float)
    return dict(
        rgb=crop, aligned=unit((aligned - aligned.mean((0, 1))).ravel()), outer=outer
    )


def relations(a, b):
    """One dot product per ordered pair and head, without pooling heads."""
    return np.einsum("nihd,njhd->nijh", a, b)


def features(obs, reference):
    off = ~np.eye(5, dtype=bool)
    for name in ("z", "h", "q", "k"):
        if name in obs:
            x = obs[name]
            yield name, x[:, 0]
            yield name * 2, relations(x, x)[:, off]
    if "q" not in obs:
        return
    q, k = obs["q"], obs["k"]
    edges = relations(q, k)
    yield "qk", edges[:, off]
    yield "logit", obs["logits"][:, off]
    yield "qk_outer", edges[:, 1:, 1:][:, ~np.eye(4, dtype=bool)]
    yield "qk_base", np.concatenate((edges[:, 1:3, 3:], edges[:, 3:, 1:3]), axis=1)

    # Fit a second readout with no image-specific outer descriptors.
    def replace(x):
        y = x.copy()
        y[:, 1:] = x[reference.ravel(), 1:].mean(0)
        return y

    yield "qk_fixed", relations(replace(q), replace(k))[:, off]


def project(x, reference):
    """A fixed reference midpoint and a signed direction. No test-set statistics."""
    x = x.reshape(len(x), -1).astype(float, copy=False)
    h, s = x[reference].mean(0)
    d = h - s
    return (x - (h + s) / 2) @ d, d @ d


def aggregate(parts):
    numer, denom = map(np.stack, zip(*parts))
    per_block = np.divide(
        numer, denom[:, None], out=np.zeros_like(numer), where=denom[:, None] > 0
    )
    total = denom.sum()
    return numer.sum(0) / total if total > 0 else np.zeros(numer.shape[1]), per_block


def report(values):
    a, b = np.asarray(values).T
    return dict(
        hinge=int((a > 0).sum()),
        slide=int((b < 0).sum()),
        both=int(((a > 0) & (b < 0)).sum()),
        order=int((a > b).sum()),
        ties=int((a == b).sum()),
    )


def shifts(x, matched):
    """Squared descriptor changes for matched stimuli. Both classes get equal weight."""
    base = x[matched["new"]]
    return {
        g: float(np.mean((base - x[ids]) ** 2))
        for g, ids in matched.items()
        if g != "new"
    } | {"swap": float(np.mean((base[:, 0] - base[:, 1]) ** 2))}


def recenter(values, bank):
    """Exploratory threshold from the opposite layout parity, both classes included."""
    if values.shape != bank.shape or values.shape != (8, 2):
        raise ValueError("Expected eight ordered pairs in each bank")
    parity = np.arange(len(bank)) % 2
    return values - np.array([bank[parity != fold].mean() for fold in parity])[:, None]


def calibration(pairs):
    """Reestimate only the intercept. Preserve the original scores and reference axis."""
    by_layout = sorted(pairs, key=lambda p: p["layout"])
    result = {}
    for name in METHODS:
        groups = {
            g: np.array([p["scores"][name] for p in by_layout if p["group"] == g])
            for g in GROUPS[1:]
        }
        result[name] = {
            g: dict(
                fixed=report(x)["both"],
                new=report(recenter(x, groups["new"]))["both"],
                matched=report(recenter(x, x))["both"],
            )
            for g, x in groups.items()
        }
    return result


def run(root):
    jobs = requests(root)
    rows = json.loads((root / "labels.json").read_text())
    sites = json.loads((root / "sites.json").read_text())
    images = {key: pixels(job["image"]) for key, job in jobs.items()}
    validate(rows, jobs, sites, images)
    data = list(records(root, False, inserts=True))
    index = {key: i for i, (key, _, _) in enumerate(data)}
    reference = np.array(
        [[index[k] for k in r["keys"]] for r in rows if r["group"] == "reference"]
    )
    matched = {
        g: np.array(
            [
                [index[k] for k in r["keys"]]
                for r in sorted(rows, key=lambda r: r["layout"])
                if r["group"] == g
            ]
        )
        for g in ("new", "cap", "finish", "insert")
    }
    displacement = defaultdict(list)
    parts = defaultdict(list)
    rgb = [pixel_features(images[key], sites[key]) for key in index]
    for name in rgb[0]:
        parts[name].append(project(np.stack([v[name] for v in rgb]), reference))
    for _, obs in layers(root, data, False, inserts=True):
        for name, feat in features(obs, reference):
            parts[name].append(project(feat, reference))
            if name in ("qk", "q", "k", "h", "z", "logit", "qq", "kk"):
                displacement[name].append(shifts(feat, matched))
    scores, profiles = {}, {}
    for name in METHODS:
        scores[name], profiles[name] = aggregate(parts[name])
    pairs = []
    for r in rows:
        if r["group"] == "reference":
            continue
        a, b = r["keys"]
        i, j = index[a], index[b]
        pairs.append(
            dict(
                **r,
                images=[jobs[a]["image"], jobs[b]["image"]],
                sites=sites[a],
                scores={name: s[[i, j]].tolist() for name, s in scores.items()},
                profile={
                    n: (profiles[n][:, i] - profiles[n][:, j]).tolist()
                    for n in ("qk", "q", "k")
                },
            )
        )
    summary = {}
    for g in GROUPS[1:]:
        subset = [p for p in pairs if p["group"] == g]
        summary[g] = {n: report([p["scores"][n] for p in subset]) for n in METHODS}
        print(
            g, " ".join(f"{n}={v['both']}/{v['order']}" for n, v in summary[g].items())
        )
        if summary[g]["outer"]["ties"] != 8 or (
            g == "hidden" and any(v["ties"] != 8 for v in summary[g].values())
        ):
            raise ValueError("Identical inputs received different scores")
    diagnostics = {}
    for name, blocks in displacement.items():
        total = {g: sum(b[g] for b in blocks) for g in blocks[0]}
        diagnostics[name] = dict(
            rms_relative_to_swap={
                g: float(np.sqrt(v / total["swap"])) if total["swap"] else None
                for g, v in total.items()
                if g != "swap"
            },
            separation={
                g: float(scores[name][ids[:, 0]].min() - scores[name][ids[:, 1]].max())
                for g, ids in matched.items()
            },
        )
    write(root, "diagnostics", diagnostics)
    write(root, "summary", summary)
    write(
        root,
        "results",
        dict(methods=METHODS, pairs=pairs, calibration=calibration(pairs)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
