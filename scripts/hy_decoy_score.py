"""Score a crossed joint/trim panel with fixed and held-out plain references."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import hy_insert_score as ins
from hy_decoy_panel import TRIMS, axes, contacts, render
from hy_pivot_encode import pixels, requests
from hy_qk_probe import records
from hy_qk_score import layers, write

METHODS = {
    k: ins.METHODS[k] for k in ("q", "k", "qk", "logit", "h", "z", "rgb", "aligned")
}
PERIPHERAL = {
    "q_outer": "Q · four outer sites (exploratory)",
    "k_outer": "K · four outer sites (exploratory)",
}
METHODS.update(PERIPHERAL)
GROUPS = {
    "plain": ("plain", "plain"),
    "matching": ("ring", "rails"),
    "misleading": ("rails", "ring"),
    "ring": ("ring", "ring"),
    "rails": ("rails", "rails"),
    "hidden": ("hidden", "hidden"),
}


def validate(rows, jobs, sites, images):
    keys = {(r["layout"], r["trim"]): r["keys"] for r in rows}
    all_keys = {k for pair in keys.values() for k in pair}
    if (
        len(rows) != 32
        or set(keys) != {(i, t) for i in range(8) for t in TRIMS}
        or any(len(pair) != 2 for pair in keys.values())
        or not (all_keys == jobs.keys() == sites.keys() == images.keys())
        or len(jobs) != 56
        or len({Path(j["image"]).stem for j in jobs.values()}) != 56
    ):
        raise ValueError("Missing or reused case")
    yy, xx = np.indices((256, 256))
    for i in range(8):
        points = sites[keys[i, "plain"][0]]
        x, y = points[0]
        dist = (xx - x) ** 2 + (yy - y) ** 2
        protected = (dist > 60**2) | (dist <= 6**2)
        for t in TRIMS:
            a, b = keys[i, t]
            if any(sites[k] != points or jobs[k]["grab"] != [x, y] for k in (a, b)):
                raise ValueError("Changed geometry within layout")
            if (a == b) != (t == "hidden"):
                raise ValueError("Invalid opaque cover")
            for j, k in enumerate((a, b)):
                if not np.array_equal(
                    images[k][protected], images[keys[i, "plain"][0]][protected]
                ):
                    raise ValueError("Changed center or background")
                if t != "hidden":
                    p, _ = contacts(j == 0)
                    u, v = np.rint(p @ axes(points) + points[0]).astype(int).T
                    if not (images[k][v, u] == [21, 30, 38]).all():
                        raise ValueError("Obscured contact")
        plain = np.stack([images[k] for k in keys[i, "plain"]]).astype(np.int16)
        delta = plain[0] - plain[1]
        footprint = np.any(delta != 0, axis=-1)
        if not footprint.any():
            raise ValueError("Missing working surface")
        # Independent face witnesses catch swapped trim labels even when the
        # mechanical differences and background match perfectly.
        probes = np.array([[16, 0], [-16, 0], [0, 10], [0, -10]])
        u, v = np.rint(probes @ axes(points) + points[0]).astype(int).T
        for t in ("ring", "rails"):
            a, b = keys[i, t]
            change = np.any(images[a] != plain[0], axis=-1)
            if not np.array_equal(change[v, u], [t == "ring"] * 2 + [t == "rails"] * 2):
                raise ValueError("Inconsistent trim identity")
            if (change & footprint).any() or not np.array_equal(
                images[a].astype(np.int16) - images[b], delta
            ):
                raise ValueError("Overlapping or inconsistent trim")
    return keys


def panel(root, check):
    jobs = requests(root)
    rows, sites = [
        json.loads((root / f"{name}.json").read_text()) for name in ("labels", "sites")
    ]
    images = {k: pixels(j["image"]) for k, j in jobs.items()}
    checked = check(rows, jobs, sites, images)
    rgb = {k: ins.pixel_features(im, sites[k]) for k, im in images.items()}
    return rows, sites, jobs, checked, rgb


def banks(index, keys, old):
    ref = np.array(
        [
            [index[k] for k in r["keys"]]
            for r in (old or [])
            if r["group"] == "reference"
        ]
    )
    plain = np.array([[index[k] for k in keys[i, "plain"]] for i in range(8)])
    return ref, plain[1::2], plain[::2]


def peripheral(obs):
    """Diagnostic after the center failed. Preserve all four noncentral vectors in order."""
    if "q" in obs:
        for name in PERIPHERAL:
            yield name, obs[name[0]][:, 1:]


def readouts(prev, root, old, keys, rgb):
    before, after = [list(records(p, False, inserts=True)) for p in (prev, root)]
    index = {k: i for i, (k, _, _) in enumerate(before + after)}
    refs = banks(index, keys, old)
    if old is None:
        refs = refs[1:]
    parts = [defaultdict(list) for _ in refs]

    def add(name, x):
        for acc, ref in zip(parts, refs):
            acc[name].append(ins.project(x, ref))

    for name in ("rgb", "aligned"):
        add(name, np.stack([rgb[k][name] for k in index]))
    for (a, obs), (b, new) in zip(
        layers(prev, before, False, inserts=True),
        layers(root, after, False, inserts=True),
        strict=True,
    ):
        if a != b:
            raise ValueError("Inconsistent block indices")
        combined = {k: np.concatenate((obs[k], new[k])) for k in obs}
        for name, feat in peripheral(combined):
            add(name, feat)
        # Only consume features independent of the reference bank.
        for name, feat in ins.features(combined, refs[0]):
            if name in METHODS:
                add(name, feat)
    scores = [{n: ins.aggregate(acc[n])[0] for n in METHODS} for acc in parts]
    return index, scores


def statistics(by_trim):
    """Rows are layouts, columns are independent hinge and slide predictions."""
    if set(by_trim) != set(TRIMS) or any(
        x.shape != (8, 2) or not np.isfinite(x).all() for x in by_trim.values()
    ):
        raise ValueError("Invalid score table")
    if not np.array_equal(*by_trim["hidden"].T):
        raise ValueError("Inconsistent hidden scores")
    plain = by_trim["plain"]
    correct = plain * [1, -1] > 0
    groups = {}
    all_hits = np.ones(8, bool)
    for g, (t, u) in GROUPS.items():
        a, b = by_trim[t][:, 0], by_trim[u][:, 1]
        pair = np.column_stack((a, b))
        hit = pair * [1, -1] > 0
        groups[g] = ins.report(pair) | dict(
            reversed=int(((a < 0) & (b > 0)).sum()),
            changed=int((np.sign(plain) != np.sign(pair)).sum()),
            lost=int((correct & ~hit).sum()),
            gained=int((~correct & hit).sum()),
            retained_pairs=int((correct.all(1) & hit.all(1)).sum()),
        )
        if g != "hidden":
            all_hits &= hit.all(1)
    ring, rails = by_trim["ring"], by_trim["rails"]
    # Main effects within a layout. Their difference is exactly the conflict margin.
    joint = ((ring[:, 0] - ring[:, 1]) + (rails[:, 0] - rails[:, 1])) / 2
    trim = (ring - rails).mean(1)
    return dict(
        groups=groups,
        all_six=int(all_hits.sum()),
        stronger_trim=int((abs(trim) > abs(joint)).sum()),
        joint=joint.tolist(),
        trim=trim.tolist(),
    )


def validate_holdout(rows, jobs, sites, images):
    if (
        len(rows) != 8
        or sorted(r["layout"] for r in rows) != list(range(8))
        or len(jobs) != 16
        or any(r["trim"] != "misleading" or len(r["keys"]) != 2 for r in rows)
        or {k for r in rows for k in r["keys"]} != jobs.keys()
        or sites.keys() != jobs.keys()
    ):
        raise ValueError("Incomplete holdout")
    for row in rows:
        for j, k in enumerate(row["keys"]):
            image, pts = render(
                row["layout"], j == 0, ("rails", "ring")[j], seed_offset=31789
            )
            if (
                pts != sites[k]
                or jobs[k]["grab"] != pts[0]
                or not np.array_equal(image, images[k])
            ):
                raise ValueError("Wrong holdout pose, joint or trim")


def disjoint(old_jobs, jobs):
    if old_jobs.keys() & jobs.keys() or {
        Path(j["image"]).stem for j in old_jobs.values()
    } & {Path(j["image"]).stem for j in jobs.values()}:
        raise ValueError("Reference and test panels overlap")


def replicate(prev, root):
    _, _, old_jobs, keys, old_rgb = panel(prev, validate)
    rows, _, jobs, _, rgb = panel(root, validate_holdout)
    disjoint(old_jobs, jobs)
    index, scores = readouts(prev, root, None, keys, old_rgb | rgb)
    result = {}
    for name in ("q", "k", *PERIPHERAL, "aligned"):
        pairs = [
            [float(scores[r["layout"] % 2][name][index[k]]) for k in r["keys"]]
            for r in sorted(rows, key=lambda r: r["layout"])
        ]
        result[name] = ins.report(pairs) | dict(pairs=pairs)
        print(name, ins.report(pairs))
    write(root, "holdout", result)


def run(prev, root):
    old, _, old_jobs, _, old_rgb = panel(prev, ins.validate)
    rows, sites, jobs, keys, rgb = panel(root, validate)
    disjoint(old_jobs, jobs)
    index, scores = readouts(prev, root, old, keys, old_rgb | rgb)
    cases = []
    for row in rows:
        i, t = row["layout"], row["trim"]
        for truth, k in zip(("hinge", "slide"), row["keys"]):

            def values(bank):
                return {n: float(scores[bank][n][index[k]]) for n in METHODS}

            cases.append(
                dict(
                    layout=i,
                    trim=t,
                    truth=truth,
                    image=jobs[k]["image"],
                    sites=sites[k],
                    scores=values(0),
                    adapted=values(1 + i % 2),
                )
            )
    summary = {}
    for mode in ("scores", "adapted"):
        summary[mode] = {}
        for n in METHODS:
            lookup = {(c["layout"], c["trim"], c["truth"]): c[mode][n] for c in cases}
            stats = statistics(
                {
                    t: np.array(
                        [
                            [lookup[i, t, h] for h in ("hinge", "slide")]
                            for i in range(8)
                        ]
                    )
                    for t in TRIMS
                }
            )
            summary[mode][n] = stats
            print(
                mode,
                n,
                *(f"{g}={v['both']}/{v['order']}" for g, v in stats["groups"].items()),
                "all",
                stats["all_six"],
                "stronger trim",
                stats["stronger_trim"],
            )
    write(root, "results", dict(methods=METHODS, cases=cases))
    write(root, "summary", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Reuse plain reference folds from the first decoy panel",
    )
    args = parser.parse_args()
    if args.holdout:
        replicate(args.reference, args.root)
    else:
        run(args.reference, args.root)
