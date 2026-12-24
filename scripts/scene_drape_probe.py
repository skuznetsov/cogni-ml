"""Separate route-directed displacement from drape in local native VAE fields."""

import argparse
from pathlib import Path

import numpy as np

from scene_bodice_probe import cutoff, decision, features, load_fields, readout, target
from scene_drape_fixtures import CONDITIONS, pull
from scene_pivot_trace import SIGMA, digest, read, save
from scene_print_occluded_score import RIDGE
from scene_print_trio import SEEDS

RUNS = [*map(str, SEEDS), "clean"]
METHODS = ("baseline", "augmented", "total", "centered", "common", "relative")


def registered(z, tops):
    """Orient all three 6 x 4 sampling windows using the observed anchor line."""
    anchors = np.asarray(tops, dtype=np.float64)
    if anchors.shape != (3, 2) or not np.isfinite(anchors).all():
        raise ValueError("Invalid anchors")
    axes = anchors[np.argsort(anchors[:, 0])]
    axis = axes[2] - axes[0]
    if axis[0] < 64:
        raise ValueError("Degenerate anchor line")
    ex = axis / np.linalg.norm(axis)
    ey = np.array([-ex[1], ex[0]])
    if abs((axes[1] - axes[0]) @ ey) > 1e-5:
        raise ValueError("Non-collinear anchors")
    # Sample at token centers. With no roll this is the original v67 window.
    dy, dx = np.mgrid[-2:2, -3:3]
    offsets = (dx.ravel()[:, None] + 0.5) * ex + (dy.ravel()[:, None] + 0.5) * ey
    xy = anchors[:, None] / 16 + offsets - 0.5
    if np.min(xy) < 0 or np.max(xy) >= 31:
        raise ValueError("Window outside latent grid")
    x, y = np.floor(xy).astype(int).transpose(2, 0, 1)
    fx, fy = (xy - np.floor(xy)).astype(np.float32).transpose(2, 0, 1)[..., None]
    g = z.reshape(32, 32, -1)
    return (1 - fy) * ((1 - fx) * g[y, x] + fx * g[y, x + 1]) + fy * (
        (1 - fx) * g[y + 1, x] + fx * g[y + 1, x + 1]
    )


def load(root, previous, kind, info, challenge):
    fields = load_fields(root, kind, info)
    for folder in (".", "sway"):
        old = previous / folder
        meta = read(old / "design.json")
        archived = load_fields(old, kind, meta)
        for name, (src, h) in info["archived"].items():
            if src == folder:
                if h != meta["images"][name] or digest(root / "frames" / (name + ".png")) != h:
                    raise ValueError("Wrong archived frame")
                fields[name] = archived[name]
    if set(fields) != {c["upper"] for c in info["cases"].values()}:
        raise ValueError("Unexpected field inventory")
    if challenge is not None:
        validate_challenge(challenge, info["cases"])
        extra = load_fields(root / "challenge", kind, challenge)
        for key, name in challenge["sentinels"].items():
            if (
                name != info["cases"][key]["upper"]
                or extra.pop(name).tobytes() != fields[name].tobytes()
            ):
                raise ValueError("Encoder replay differs from previous run")
        fields.update(extra)
    return fields


def validate_challenge(challenge, cases):
    extras = challenge["cases"]
    sentinels = set(challenge["sentinels"].values())
    if (
        len(sentinels) != 3
        or len(extras) != 72
        or set(challenge["images"]) != set(extras) | sentinels
    ):
        raise ValueError("Incomplete reversal or replay set")
    seen = set()
    for k, c in extras.items():
        src = cases[c["source"]]
        j = c["index"]
        mode = c["mode"]
        signed = c["signed"]
        if (
            src["split"] != "test"
            or src["condition"] != "both"
            or -1 in src["truth"]
            or src["tops"] != c["tops"]
            or j not in range(3)
            or k != c["upper"]
            or abs(signed) != {"small": 3, "large": 14, "cancel": 8}[mode]
            or c["pair"] != f"{src['cut']}-{src['background']}-{j}-{mode}"
            or k != c["pair"] + ("-pos" if signed > 0 else "-neg")
        ):
            raise ValueError("Invalid reversal")
        drape = src["drift"].copy()
        if mode == "cancel":
            drape[j] = -signed
        if c["drift"] != drape:
            raise ValueError("Unmatched drape")
        seen.add((src["cut"], src["background"], j, mode, signed))
    if len(seen) != 72:
        raise ValueError("Unbalanced reversal set")


def validate(cases):
    train = [k for k, c in cases.items() if c["split"] == "train"]
    test = [k for k, c in cases.items() if c["split"] == "test"]
    for key in ("upper", "pair", "cut", "background"):
        if {cases[k][key] for k in train} & {cases[k][key] for k in test}:
            raise ValueError("Training overlap in " + key)
    if len(train) != 276 or len(test) != 288 or len(train) + len(test) != len(cases):
        raise ValueError("Incomplete split")
    for k in test:
        c = cases[k]
        original = cases[c["pair"] + "-hidden"]
        if any(c[x] != original[x] for x in ("truth", "cut", "background")):
            raise ValueError("Unmatched assignment")
    pairs = {cases[k]["pair"] for k in test}
    if len(pairs) != 48 or {p + "-" + c for p in pairs for c in CONDITIONS} != set(test):
        raise ValueError("Incomplete intervention pairs")
    control = {}
    for pair in pairs:
        roll, local, both, late = (
            cases[pair + "-" + m] for m in ("roll", "independent", "both", "late")
        )
        if (
            roll["tops"] != both["tops"]
            or roll["roll"] != both["roll"]
            or local["drift"] != both["drift"]
            or local["roll"]
            or any(roll["drift"])
        ):
            raise ValueError("Unmatched roll or drape")
        obs = (late["upper"], late["tops"])
        if control.setdefault((late["cut"], late["background"]), obs) != obs:
            raise ValueError("Ambiguity control depends on assignment")
    for cond in CONDITIONS:
        group = [cases[k] for k in test if cases[k]["condition"] == cond]
        if len(group) != 48 or sum(target(c) < 0 for c in group) != 12:
            raise ValueError("Wrong condition balance")
    return train, test


def kernel_matrix(fields, inputs, rows):
    """Only the observed image ID and three projected points enter sampling."""
    noise = {}
    patches = []
    for seed, key in rows:
        name, anchors = inputs[key]
        z = fields[name]
        if seed != "clean":
            if seed not in noise:
                noise[seed] = np.random.default_rng(int(seed)).standard_normal(
                    z.shape, dtype=np.float32
                )
            z = (1 - SIGMA) * z + SIGMA * noise[seed]
        patches.append(registered(z, anchors))
    x = features(np.concatenate(patches))
    return (1 + x @ x.T) ** 2 / 4


def geometry(kernel, rows, fit, test, cases):
    """Learn the total bend and the nuisance term in the garment frame."""
    obs = [cases[rows[i][1]] for i in fit]
    drape = np.array([c["drift"] for c in obs], dtype=float).ravel()
    total = np.concatenate([pull(c) for c in obs]) + drape
    y = np.stack((total, drape), axis=1)
    a = (3 * np.asarray(fit)[:, None] + np.arange(3)).ravel()
    b = (3 * np.asarray(test)[:, None] + np.arange(3)).ravel()
    if np.intersect1d(a, b).size:
        raise ValueError("Overlapping rows")
    system = np.ones((len(a) + 1, len(a) + 1))
    system[:-1, :-1] = kernel[np.ix_(a, a)] + RIDGE * np.eye(len(a))
    system[-1, -1] = 0
    coef = np.linalg.solve(system, np.vstack((y, [0, 0])))
    return (kernel[np.ix_(b, a)] @ coef[:-1] + coef[-1]).reshape(-1, 3, 2)


def components(est):
    total, drape = np.moveaxis(est, -1, 0)
    return dict(
        total=total,
        centered=total - total.mean(axis=-1, keepdims=True),
        common=total - drape.mean(axis=-1, keepdims=True),
        relative=total - drape,
    )


def predict(kernel, rows, fit, test, cases):
    base = [i for i in fit if cases[rows[i][1]]["condition"] in ("hidden", "visible")]
    aug = [i for i in fit if cases[rows[i][1]]["condition"] != "visible"]
    est = geometry(kernel, rows, aug, test, cases)
    scores = dict(
        baseline=readout(kernel, rows, base, test, cases),
        augmented=readout(kernel, rows, aug, test, cases),
    )
    scores.update({k: -np.abs(v) for k, v in components(est).items()})
    return scores, est


def absolute_cutoff(scores, labels):
    """Secondary check. Is the lowest predicted pull small in absolute units?"""
    labels = np.asarray(labels)
    partial = labels >= 0
    if not partial.any() or partial.all() or not np.isfinite(scores).all():
        raise ValueError("Incomplete absolute calibration")
    strength = -scores.max(axis=1)
    levels = np.unique(strength)
    grid = np.r_[0.0, (levels[:-1] + levels[1:]) / 2, np.nextafter(levels[-1], np.inf)]
    accept = strength[:, None] < grid
    good = labels == scores.argmax(axis=1)
    utility = (good[:, None] & accept).sum(0) * (~partial).sum()
    utility += (~accept[~partial]).sum(0) * partial.sum()
    return float(grid[np.argmax(utility)])


def calibrate(kernel, rows, fit, cases):
    # Out-of-fold scores use the opposite cut, opposite texture and another
    # noise seed. All perturbations of one assignment stay on the same side.
    groups = {}
    for i in fit:
        s, k = rows[i]
        c = cases[k]
        groups.setdefault((s, c["cut"], c["background"]), []).append(i)
    estimates = {m: np.full((len(fit), 3), np.nan) for m in METHODS}
    for (s, cut, bg), eval_rows in groups.items():
        sub = [
            i
            for i in fit
            if cases[rows[i][1]]["cut"] != cut
            and cases[rows[i][1]]["background"] != bg
            and (s == "clean" or s != rows[i][0])
        ]
        vals, _ = predict(kernel, rows, sub, eval_rows, cases)
        for m in METHODS:
            estimates[m][eval_rows] = vals[m]
    thresholds = {}
    for m in METHODS:
        keys = [
            i
            for i in fit
            if (
                cases[rows[i][1]]["condition"] in ("hidden", "visible")
                if m == "baseline"
                else cases[rows[i][1]]["condition"] != "visible"
            )
        ]
        values = estimates[m][keys]
        if not np.isfinite(values).all():
            raise ValueError("Missing calibration scores")
        labels = [target(cases[rows[i][1]]) for i in keys]
        thresholds[m] = cutoff(values, labels)
        if m == "relative":
            thresholds["absolute"] = absolute_cutoff(values, labels)
    return thresholds


def run_fold(fields, cases, extras, seed):
    train, test = validate(cases)
    other = ["clean"] if seed == "clean" else [s for s in RUNS[:-1] if s != seed]
    rows = [(s, k) for s in other for k in train]
    fit = list(range(len(rows)))
    names = test + list(extras)
    rows.extend((seed, k) for k in names)
    inputs = {k: (c["upper"], c["tops"]) for k, c in (cases | extras).items()}
    kernel = kernel_matrix(fields, inputs, rows)
    thresholds = calibrate(kernel, rows, fit, cases)
    scores, est = predict(kernel, rows, fit, list(range(len(fit), len(rows))), cases)
    pred, geom, rev = {}, {}, {}
    for i, k in enumerate(names):
        if k in extras:
            rev[k] = est[i].tolist()
            continue
        pred[k] = {m: decision(scores[m][i], thresholds[m]) for m in METHODS}
        relative = pred[k]["relative"]
        accept = -max(relative["scores"]) < thresholds["absolute"]
        pred[k]["absolute"] = dict(relative, pred=relative["best"] if accept else -1)
        geom[k] = est[i].tolist()
    return pred, geom, rev, thresholds


def metrics(cases, pred, geom, seeds, cond):
    names = [k for k, c in cases.items() if c["split"] == "test" and c["condition"] == cond]
    rows = [(s, k) for s in seeds for k in names]
    out = {}
    for method in (*METHODS, "absolute"):
        partial, full = [], []
        for s, k in rows:
            t = target(cases[k])
            p = pred[s][k][method]
            if t < 0:
                full.append(p["pred"] != -1)
            else:
                partial.append((p["best"] == t, p["pred"] == t, p["pred"] == -1))
        forced, exact, missed = map(int, np.sum(partial, axis=0))
        out[method] = dict(
            forced=forced,
            exact=exact,
            missed=missed,
            wrong=len(partial) - exact - missed,
            partial=len(partial),
            false=int(sum(full)),
            complete=len(full),
        )
    if cond != "late":
        actual = np.array([pull(cases[k]) for s, k in rows])
        drift = np.array([cases[k]["drift"] for s, k in rows])
        est = np.array([geom[s][k] for s, k in rows])
        r = components(est)["relative"]
        base = np.array([geom[s][cases[k]["pair"] + "-hidden"] for s, k in rows])
        stats = dict(
            mae=float(np.abs(r - actual).mean()),
            uncorrected_mae=float(np.abs(est[..., 0] - actual).mean()),
            drift_mae=float(np.abs(est[..., 1] - drift).mean()),
            common_mae=float(np.abs((est[..., 1] - drift).mean(axis=1)).mean()),
            paired_change=float(np.abs(r - components(base)["relative"]).mean()),
        )
        connected = np.array([cases[k]["truth"] for s, k in rows]) >= 0
        for name, mask in (
            ("near", connected & (np.abs(actual) <= 4)),
            ("far", connected & (np.abs(actual) > 4)),
        ):
            stats[name] = dict(
                sign=int((actual[mask] * r[mask] > 0).sum()),
                n=int(mask.sum()),
                mae=float(np.abs(actual[mask] - r[mask]).mean()),
            )
        out["geometry"] = stats
    return out


def reversal_metrics(extras, rev, seeds):
    out = {}
    for mode in ("small", "large", "cancel"):
        pairs = sorted({c["pair"] for c in extras.values() if c["mode"] == mode})
        values = []
        for s in seeds:
            for pair in pairs:
                neg, pos = (pair + "-" + sign for sign in ("neg", "pos"))
                c = extras[pos]
                j = c["index"]
                a, b = [components(np.array(rev[s][k]))["relative"] for k in (neg, pos)]
                mag = c["signed"]
                values.append(
                    [
                        a[j] < 0 < b[j],
                        b[j] > a[j],
                        (b[j] - a[j]) / (2 * mag),
                        np.abs(np.delete(b - a, j)).mean(),
                        (abs(a[j] + mag) + abs(b[j] - mag)) / 2,
                    ]
                )
        v = np.array(values)
        out[mode] = dict(
            n=len(v),
            both_signs=int(v[:, 0].sum()),
            ordered=int(v[:, 1].sum()),
            median_gain=float(np.median(v[:, 2])),
            spill=float(v[:, 3].mean()),
            mae=float(v[:, 4].mean()),
        )
    return out


def check_baseline(cases, predictions, old, seed):
    n = 0
    for k, p in predictions.items():
        if cases[k]["condition"] not in ("hidden", "sway"):
            continue
        ref = old["predictions"][seed][k]["upper"]
        got = p["baseline"]
        if (
            ref["pred"] != got["pred"]
            or ref["best"] != got["best"]
            or not np.allclose(ref["scores"], got["scores"], atol=1e-9, rtol=0)
        ):
            raise ValueError("Archived baseline changed on " + k)
        n += 1
    if n != 96:
        raise ValueError("Incomplete replay")


def evaluate(root, previous, kind, *, include_challenge=True):
    info = read(root / "design.json")
    challenge = read(root / "challenge" / "design.json") if include_challenge else None
    old = read(previous / "results.json")["models"][kind]
    fields = load(root, previous, kind, info, challenge)
    cases = info["cases"]
    extras = challenge["cases"] if include_challenge else {}
    preds, geom, rev, thresholds = {}, {}, {}, {}
    for seed in RUNS:
        preds[seed], geom[seed], rev[seed], thresholds[seed] = run_fold(fields, cases, extras, seed)
        check_baseline(cases, preds[seed], old, seed)
        print(kind, seed, "baseline verified", flush=True)
    data = dict(predictions=preds, estimates=geom, thresholds=thresholds, metrics={})
    if extras:
        data.update(reversals=rev, direction={})
    for label, seeds in [(s, [s]) for s in RUNS] + [("noisy", RUNS[:-1])]:
        data["metrics"][label] = {c: metrics(cases, preds, geom, seeds, c) for c in CONDITIONS}
        if extras:
            data["direction"][label] = reversal_metrics(extras, rev, seeds)
        for m in METHODS:
            if data["metrics"][label]["late"][m]["forced"] != 12 * len(seeds):
                raise ValueError("Indistinguishable control failed")
    print(kind, *METHODS, flush=True)
    for c, items in data["metrics"]["noisy"].items():
        print(c, *(items[m]["forced"] for m in METHODS), flush=True)
    if extras:
        print(data["direction"]["noisy"], flush=True)
    return data


def report(root, previous):
    out = dict(seeds=list(SEEDS), sigma=float(SIGMA), methods=[*METHODS, "absolute"], models={})
    for kind in ("qwen", "ideo"):
        out["models"][kind] = evaluate(root, previous, kind)
    save(root / "results.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    report(args.root, args.previous)
