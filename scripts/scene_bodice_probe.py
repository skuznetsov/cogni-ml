"""Read loose tops from local packed VAE tokens, with no reference image."""

import argparse
from pathlib import Path

import numpy as np

from scene_dot_probe import encode
from scene_fabric_probe import field
from scene_pivot_trace import SIGMA, digest, read, save
from scene_print_occluded_score import solve
from scene_print_trio import SEEDS

VIEWS = ("upper", "full", "far")
RUNS = ("clean", *map(str, SEEDS))


def load_fields(root, kind, info):
    enc = root / kind / "encode"
    hashes = read(enc / "hashes.json")
    if hashes.keys() != info["images"].keys():
        raise ValueError("Wrong encoding set")
    fields = {}
    for name, expected in info["images"].items():
        p = enc / (name + ".f32")
        if digest(root / "frames" / (name + ".png")) != expected or digest(p) != hashes[name]:
            raise ValueError("Changed frame or field")
        z = field(p)
        if z.shape != (1024, {"qwen": 64, "ideo": 128}[kind]):
            raise ValueError("Wrong packing")
        fields[name] = z
    return fields


def patches(z, tops, far=False):
    """Only the supplied anchors and 24 packed vectors per top enter a readout."""
    g = z.reshape(32, 32, -1)
    out = []
    for x, y in tops:
        if y != 160 or x % 16 or not 48 <= x <= 464:
            raise ValueError("Unexpected top anchor")
        row = 4 if far else 8
        out.append(g[row : row + 4, x // 16 - 3 : x // 16 + 3].reshape(24, -1))
    if len(out) != 3:
        raise ValueError("Expected three candidates")
    return np.stack(out)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def features(p):
    """Weight the normalized local vectors and their spatial affinities equally."""
    x = unit(p.astype(np.float64))
    gram = x @ x.swapaxes(-1, -2)
    a = unit(x.reshape(*x.shape[:-2], -1))
    b = unit(gram.reshape(*gram.shape[:-2], -1))
    return np.concatenate((a, b), axis=-1) / np.sqrt(2)


def target(c):
    return c["truth"].index(-1) if -1 in c["truth"] else -1


def readout(kernel, rows, fit, test, cases):
    def indices(group):
        return (3 * np.asarray(group)[:, None] + np.arange(3)).ravel()

    labels = [cases[rows[i][1]]["truth"] for i in fit]
    y = np.where(np.asarray(labels) == -1, 1.0, -1.0).ravel()
    return solve(kernel, indices(fit), indices(test), y).reshape(-1, 3)


def margin(scores):
    top = np.sort(scores, axis=-1)
    return top[..., -1] - top[..., -2]


def cutoff(scores, labels):
    """Maximize mean of exact loose selection and correct complete rejection."""
    labels = np.asarray(labels)
    partial = labels >= 0
    if not partial.any() or partial.all():
        raise ValueError("Both partial and complete controls required")
    gap = margin(scores)
    correct = scores.argmax(axis=1) == labels
    # Prefer the more conservative threshold in a tie.
    levels = np.unique(np.r_[0.0, gap])
    # A threshold on a sample itself can turn a tiny noise change into a detection.
    grid = np.r_[(levels[1:] + levels[:-1]) * 0.5, levels[-1]]
    counts = (gap[:, None] > grid) & correct[:, None]
    hits = counts[partial].sum(0) * (~partial).sum()
    nulls = (gap[~partial, None] <= grid).sum(0) * partial.sum()
    return float(grid[np.flatnonzero((hits + nulls) == (hits + nulls).max())[-1]])


def decision(score, threshold):
    best = int(np.argmax(score))
    return dict(scores=score.tolist(), best=best, pred=best if margin(score) > threshold else -1)


def calibrate(kernel, rows, fit, cases):
    """Tune rejection on training scenes only, holding out both cut and texture."""
    values = np.empty((len(fit), 3))
    groups = {}
    for j, i in enumerate(fit):
        s, name, _ = rows[i]
        c = cases[name]
        groups.setdefault((s, c["cut"], c["background"]), []).append(j)
    for (s, cut, bg), group in groups.items():
        sub = []
        for i in fit:
            seed, name, _ = rows[i]
            c = cases[name]
            if c["cut"] != cut and c["background"] != bg and (s == "clean" or seed != s):
                sub.append(i)
        values[group] = readout(kernel, rows, sub, [fit[j] for j in group], cases)
    return cutoff(values, [target(cases[rows[i][1]]) for i in fit])


def training_cases(cases):
    """Collapse identical hidden/visible complete controls before training."""
    train = [k for k, c in cases.items() if c["split"] == "train"]
    held = [k for k, c in cases.items() if c["split"] == "test"]
    if len(train) + len(held) != len(cases) or not train or not held:
        raise ValueError("Invalid split")
    for key in ("cut", "background", "upper", "image", "pair"):
        if {cases[k][key] for k in train} & {cases[k][key] for k in held}:
            raise ValueError("Train/test overlap in " + key)
    return [k for k in train if cases[k]["condition"] == "hidden" or target(cases[k]) >= 0]


def run_fold(fields, cases, seed, far=False):
    train = training_cases(cases)
    held = [k for k, c in cases.items() if c["split"] == "test"]
    others = ["clean"] if seed == "clean" else [str(s) for s in SEEDS if str(s) != seed]
    view = "far" if far else "upper"
    rows = [(s, k, view) for s in others for k in train]
    fit = list(range(len(rows)))
    views = ["far"] if far else ["upper", "full"]
    rows.extend((seed, k, v) for k in held for v in views if v != "full" or cases[k]["image"])
    shape = next(iter(fields.values())).shape
    noise = {
        s: np.random.default_rng(int(s)).standard_normal(shape, dtype=np.float32)
        for s in [*others, seed]
        if s != "clean"
    }
    raw = []
    for s, k, v in rows:
        c = cases[k]
        z = fields[c["image" if v == "full" else "upper"]]
        local = patches(z, c["tops"], far)
        if s != "clean":
            local = (1 - SIGMA) * local + SIGMA * patches(noise[s], c["tops"], far)
        raw.append(local)
    x = features(np.concatenate(raw))
    kernel = (1 + x @ x.T) ** 2 / 4
    threshold = calibrate(kernel, rows, fit, cases)
    test = list(range(len(fit), len(rows)))
    scores = readout(kernel, rows, fit, test, cases)
    out = {k: {} for k in held}
    for i, values in zip(test, scores):
        _, k, v = rows[i]
        out[k][v] = decision(values, threshold)
    return out, threshold


def counts(cases, predictions, names, runs, view):
    result = dict(partial=0, forced=0, exact=0, missed=0, complete=0, rejected=0)
    for s in runs:
        for k in names:
            d = predictions[s][k][view]
            truth = target(cases[k])
            if truth < 0:
                result["complete"] += 1
                result["rejected"] += int(d["pred"] == -1)
            else:
                result["partial"] += 1
                result["forced"] += int(d["best"] == truth)
                result["exact"] += int(d["pred"] == truth)
                result["missed"] += int(d["pred"] == -1)
    return result


def summary(cases, predictions):
    metrics = {}
    for condition in ("visible", "hidden", "late", "sway"):
        names = [
            k for k, c in cases.items() if c["split"] == "test" and c["condition"] == condition
        ]
        views = ("upper", "far") if condition == "sway" else VIEWS
        metrics[condition] = {
            run: {v: counts(cases, predictions, names, seeds, v) for v in views}
            for run, seeds in [("noisy", RUNS[1:]), *((s, [s]) for s in RUNS)]
        }
    return metrics


def gap_response(fields, cases):
    """Relative change in clean tokens when a single visible gap opens."""
    result = {}
    for far in (False, True):
        same, other = [], []
        for c in cases.values():
            if c["split"] != "test" or c["condition"] != "hidden" or target(c) == -1:
                continue
            paired = cases[c["pair"] + "-visible"]
            if paired["truth"] != c["truth"] or paired["tops"] != c["tops"]:
                raise ValueError("Unmatched gap control")
            h, v = [patches(fields[d["upper"]], c["tops"], far).astype(float) for d in (c, paired)]
            ratio = np.linalg.norm(h - v, axis=(1, 2)) / np.maximum(
                np.linalg.norm(h, axis=(1, 2)), 1e-12
            )
            for j, value in enumerate(ratio):
                (same if j == target(c) else other).append(value)
        result["far" if far else "edge"] = {
            label: dict(
                n=len(values),
                changed=int(np.count_nonzero(values)),
                median=float(np.median(values)),
            )
            for label, values in (("loose", same), ("connected", other))
        }
    return result


def report(root):
    direct = read(root / "design.json")
    late = read(root / "late/design.json")
    sway = read(root / "sway/design.json")
    cases = direct["cases"] | late["cases"] | sway["cases"]
    if len(cases) != 288 or len(training_cases(cases)) != 84:
        raise ValueError("Incomplete design")
    out = dict(seeds=list(SEEDS), sigma=float(SIGMA), models={})
    for kind in ("qwen", "ideo"):
        fields = load_fields(root, kind, direct)
        fields.update(load_fields(root / "late", kind, late))
        fields.update(load_fields(root / "sway", kind, sway))
        predictions, thresholds = {}, {}
        for seed in RUNS:
            pred, edge_cutoff = run_fold(fields, cases, seed)
            other, far_cutoff = run_fold(fields, cases, seed, far=True)
            for key in pred:
                pred[key].update(other[key])
            predictions[seed] = pred
            thresholds[seed] = dict(edge=edge_cutoff, far=far_cutoff)
        scores = summary(cases, predictions)
        for s in RUNS:
            # With identical observations for three different loose tops at a
            # fixed missing slot, every deterministic forced choice scores 1/3.
            if any(m["forced"] != 12 or m["partial"] != 36 for m in scores["late"][s].values()):
                raise ValueError("Failed the indistinguishable-input control")
        for mode, times in scores.items():
            print(kind, mode, times["noisy"], times["clean"]["upper"], flush=True)
        out["models"][kind] = dict(
            gap_response=gap_response(fields, cases),
            thresholds=thresholds,
            metrics=scores,
            predictions=predictions,
        )
    save(root / "results.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["encode", "report"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--kind", choices=["qwen", "ideo"])
    args = cli.parse_args()
    if args.stage == "encode":
        if not args.kind:
            cli.error("--kind is required for encoding")
        encode(args.root, args.kind)
    else:
        report(args.root)
