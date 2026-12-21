"""Compare pre-RoPE directions, post-RoPE logits and upstream controls."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from hy_contact_fixtures import flank_width
from hy_contact_score import higher_wins
from hy_pivot_encode import pixels
from hy_pivot_score import audit
from hy_qk_probe import BLOCKS, HEADS, DEPTH, STATIONS, records, signature


def write(root, name, obj):
    (root / f"{name}.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def layers(root, data, types, *, inserts=False):
    sig = [signature(*r) for r in data]
    folder = root / "maps"
    paths = [folder / f"{b:02d}.npz" for b in range(BLOCKS)]
    if set(paths) != set(folder.glob("*.npz")):
        raise ValueError("Missing or extra block")
    z = np.stack([w @ (x.astype(float) - x.mean(0, dtype=float)) for _, x, w in data])
    yield -1, {"z": unit(z[:, :, None, :])}
    n = len(data)
    if inserts:
        points, extra = 5, {"logits": (n, 5, 5, HEADS)}
    elif types:
        points, extra = 4, {}
    else:
        points, extra = 2 * STATIONS + 1, {"edges": (n, 2, 2, HEADS)}
    for b, path in enumerate(paths):
        with np.load(path) as f:
            if f["block"].item() != b or not np.array_equal(sig, f["signature"]):
                raise ValueError("Stale or reordered measurements")
            obs = {}
            for k in ("q", "k", "h", *extra):
                a = f[k]
                shape = extra.get(k, (n, points, HEADS * DEPTH))
                if (
                    a.dtype != np.float32
                    or a.shape != shape
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"Invalid block {b} observation {k}")
                if k in extra:
                    obs[k] = a.astype(float)
                else:
                    obs[k] = unit(
                        a.astype(float).reshape(n, points, 1 if k == "h" else HEADS, -1)
                    )
            yield b, obs


def split(rows, jobs):
    audit([r | jobs[r["key"]] for r in rows], jobs)
    ref = [r for r in rows if r["group"] in ("near", "remote")]
    test = [r for r in rows if r["group"] not in ("near", "remote")]
    if (
        len(ref) != 32
        or len({r["key"] for r in ref}) != 32
        or sum(r["group"] == "near" for r in ref) != 16
        or {Path(jobs[r["key"]]["image"]).stem for r in ref}
        & {Path(jobs[r["key"]]["image"]).stem for r in test}
    ):
        raise ValueError("Invalid reference split")
    return ref, test


def role(x, pairs):
    """Index reference pairs by pair, answer. Exclude both views for head ranking."""
    oriented = x[pairs, [0, 1]] - x[pairs, [1, 0]]
    means = oriented.mean(axis=1)
    direction = means.mean(axis=0)
    excluded = (means.sum(axis=0) - means) / (len(pairs) - 1)
    margins = np.einsum("iaphd,iphd->iaph", oriented, excluded)
    score = np.einsum("naphd,phd->naph", x, direction)
    return score, margins


def choose(margins):
    """Reference-only lexicographic ranking, keeping the first block and head on ties."""
    ok = np.stack(margins) > 0  # block, pair, view, head
    both, wins = ok.all(2).sum(1), ok.sum((1, 2))
    rank = both * (2 * ok.shape[1] + 1) + wins
    b, h = np.unravel_index(rank.argmax(), rank.shape)
    return dict(block=int(b), head=int(h), both=int(both[b, h]), wins=int(wins[b, h]))


def pair_indices(rows, indices):
    groups = defaultdict(lambda: [None, None])
    for row in rows:
        groups[row["pair"]][row["answer"]] = indices[row["key"]]
    return np.asarray(list(groups.values()), dtype=int)


def comparisons(test, jobs, index):
    picked = {r["id"]: r["key"] for r in test}
    for g in ("paint", "plain"):
        yield g + "_swap", pair_indices([r for r in test if r["group"] == g], index).T
    repaint = []
    for name, k in picked.items():
        if name.startswith("paint-"):
            other = picked[name.replace("paint-", "plain-")]
            if any(jobs[k][f] != jobs[other][f] for f in ("grab", "points", "feet")):
                raise ValueError("Unmatched recoloring")
            repaint.append([index[k], index[other]])
    yield "repaint", np.array(repaint).T


def run(root):
    jobs = json.loads((root / "inputs.json").read_text())
    ref, test = split(json.loads((root / "labels.json").read_text()), jobs)
    data = list(records(root, False))
    index = {key: i for i, (key, _, _) in enumerate(data)}
    pairs = pair_indices(ref, index)
    banks = {
        g: pair_indices([r for r in ref if r["group"] == g], index)
        for g in ("near", "remote")
    }
    changes = dict(comparisons(test, jobs, index))
    scores, margins, distances = defaultdict(list), defaultdict(list), defaultdict(list)
    for _, obs in layers(root, data, False):
        for k, value in obs.items():
            if k == "edges":
                for d, name in enumerate(("q_to_k", "k_to_q")):
                    scores[name].append(value[:, d])
                continue
            x = value[:, :-1].reshape(len(data), 2, STATIONS, *value.shape[2:])
            adjacent = np.einsum("naphd,naphd->naph", x[:, :, 1:], x[:, :, :-1])
            scores[k + "_continuity"].append(adjacent.mean(axis=2))
            per, held = role(x, pairs)
            # Negative controls for the location and reference composition.
            scores[k + "_path_no_pin"].append(per[:, :, 1:].mean(axis=2))
            scores[k + "_path_foot"].append(per[:, :, -1])
            for g, bank in banks.items():
                restricted, _ = role(x, bank)
                scores[k + "_path_" + g].append(restricted.mean(axis=2))
            for suffix, fn in (
                ("_pin", lambda a: a[:, :, 0]),
                ("_path", lambda a: a.mean(axis=2)),
            ):
                scores[k + suffix].append(fn(per))
                if k in ("q", "k"):
                    margins[k + suffix].append(fn(held))
            for name, (a, b) in changes.items():
                distance = 1 - np.einsum("naphd,naphd->naph", x[a], x[b])
                distances[k + "_" + name].append(distance.mean((0, 1, 3)))
    mean, profile, selection = {}, {}, {}
    for name, values in scores.items():
        a = np.stack(values)
        per_block = a.mean(axis=-1)
        mean[name] = per_block.mean(axis=0)
        if name in margins:
            profile[name] = (per_block[:, :, 0] - per_block[:, :, 1]).T
            s = selection[name] = choose(margins[name])
            mean[name + "_head"] = a[s["block"], :, :, s["head"]]
    cases = []
    for row in test:
        key = row["key"]
        i, job = index[key], jobs[key]

        def read(values):
            return {
                k: v[i].tolist()
                for k, v in values.items()
                if job["feet"] is not None
                or ("_path" not in k and "_continuity" not in k)
            }

        geom = {k: job[k] for k in ("image", "points", "grab", "feet")}
        values = read(mean)
        if job["feet"] is not None:
            values["width"] = flank_width(
                pixels(job["image"]), job["points"], job["feet"]
            )
        cases.append(dict(**row, **geom, scores=values, profile=read(profile)))
    report = higher_wins(test, {c["id"]: c["scores"] for c in cases})
    diffs = {k: np.mean(v, axis=0).tolist() for k, v in distances.items()}
    a, b = changes["repaint"]
    flips = {
        k: int(np.sum(np.sign(v[a, 0] - v[a, 1]) != np.sign(v[b, 0] - v[b, 1])))
        for k, v in mean.items()
    }
    write(root, "changes", dict(mean_cosine_distance=diffs, repaint_flips=flips))
    write(root, "selection", selection)
    if any(
        v["both"] for g in ("hidden", "ninja", "carton") for v in report[g].values()
    ):
        raise ValueError("A duplicated input resolved opposite labels")
    write(root, "summary", report)
    write(root, "contacts", dict(cases=cases))
    for group, result in report.items():
        print(
            group,
            " ".join(
                f"{k}={v['wins']}/{v.get('both', '-')}" for k, v in result.items()
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
