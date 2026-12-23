"""Select post-RoPE attention readouts on calibration scenes only."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from scene_pivot_trace import LAYERS, WIDTH, digest, read, save
from scene_print_links import HEADS, layout

QUERIES = ("bodice", "upper", "bodice_minus_bar", "upper_minus_bar")


def load(work, name, key, kind, hashes):
    ids = layout(name)
    rows = sorted(sum(ids.values(), []))
    path = work / (key + ".trace")
    if (
        digest(path) != hashes[key]["trace"]
        or digest(work / (key + ".sample")) != hashes[key]["input"]
    ):
        raise ValueError("Unverified Q/K")
    sample = np.fromfile(work / (key + ".sample"), "<f4").reshape(1024, -1)
    if sample[ids["left"]].tobytes() != sample[ids["right"]].tobytes():
        raise ValueError("Unequal candidate tokens")
    x = np.fromfile(path, "<f4").reshape(
        LAYERS[kind], 2, len(rows), HEADS[kind], WIDTH[kind] // HEADS[kind]
    )
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite trace")
    return {site: np.take(x, np.searchsorted(rows, r), axis=2) for site, r in ids.items()}


def odds(q, k):
    """Mean per-query log odds. All other keys cancel within a softmax row."""

    def mass(name):
        logits = np.einsum("lqhd,lkhd->lhqk", q, k[name][:, 1], dtype=np.float64) / np.sqrt(
            q.shape[-1]
        )
        return logsumexp(logits, axis=-1).mean(-1)

    return mass("right") - mass("left")


def maps(q, k):
    raw = {site: odds(q[site][:, 0], k) for site in ("bodice", "upper", "bar", "wall")}
    return np.stack(
        [
            raw["bodice"],
            raw["upper"],
            raw["bodice"] - raw["bar"],
            raw["upper"] - raw["bar"],
            raw["bar"],
            raw["wall"],
        ]
    )


def choose(calibration, count=8):
    """Maximize the worst signed margin, with at most one query per head."""
    a = calibration[:, : len(QUERIES)]
    if not np.isfinite(a).all() or len(a) == 0:
        raise ValueError("Missing calibration")
    minimum = a.min(axis=0)
    query = minimum.argmax(axis=0)
    ranking = np.argsort(-minimum.max(axis=0).ravel(), kind="stable")
    return [
        (int(query[layer, h]), int(layer), int(h))
        for layer, h in (np.unravel_index(i, query.shape) for i in ranking[:count])
    ]


def summarize(a):
    return dict(
        correct=int((a > 0).sum()),
        total=len(a),
        mean_log_odds=float(a.mean()),
        signed_margins=a.tolist(),
    )


def measure(m, selected):
    chosen = np.stack([m[:, i, layer, h] for i, layer, h in selected], axis=1)
    i, layer, h = selected[0]
    return dict(
        global_bodice=summarize(m[:, 0].mean((1, 2))),
        global_upper=summarize(m[:, 1].mean((1, 2))),
        global_selected_query=summarize(m[:, i].mean((1, 2))),
        single=summarize(chosen[:, 0]),
        top8=summarize(chosen.mean(1)),
        top_head_screen=summarize(m[:, 4, layer, h]),
        top_head_top_edge=summarize(m[:, 5, layer, h]),
    )


def score(root, kind):
    base = root / "links"
    work = base / kind / "trace"
    hashes = read(work / "hashes.json")
    design = read(base / "design.json")["cases"]

    def get(key):
        return load(work, design[key]["name"], key, kind, hashes)

    train = [key for key, item in design.items() if item["train"]]
    test = [key for key, item in design.items() if not item["train"] and not item["blank"]]

    def signed(keys, mode):
        results = []
        for key in keys:
            a = get(key)
            b = get(key + "-blank") if mode != "intact" else a
            q, k = {"intact": (a, a), "blank": (b, b), "blank_q": (b, a), "blank_k": (a, b)}[mode]
            results.append(maps(q, k) * design[key]["sign"])
        return np.stack(results)

    calibration = signed(train, "intact")
    selected = choose(calibration)
    sites = [dict(query=QUERIES[i], layer=layer, head=h) for i, layer, h in selected]
    save(base / kind / "selection.json", dict(train=train, sites=sites))
    data = dict(train=train, test=test, sites=sites, calibration=measure(calibration, selected))
    for mode in ("intact", "blank", "blank_q", "blank_k"):
        data[mode] = measure(signed(test, mode), selected)
    save(base / kind / "attention.json", data)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=tuple(HEADS))
    args = cli.parse_args()
    score(args.root, args.kind)
