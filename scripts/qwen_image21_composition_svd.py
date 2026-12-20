"""Fit shared scalar latent corrections and measure their native VAE decodes.

The source-only command never opens a held-out joint image or joint latent.
The probe stage explicitly consumes held-out answers for oracle controls.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import qwen_image21_composition as comp

RANKS = (8, 16, 32)
PANELS = {"fit": ("f", 32), "fixture": ("s", 6), "novel": ("n", 4), "shifted": ("t", 4)}
METHODS = ("global", "blind", "full", "predict")


def fit_basis(deltas, n):
    """Uncentered SVD on whole flattened scenes, one scalar per basis vector."""
    if deltas.ndim != 2 or n > min(deltas.shape) or n < 1:
        raise ValueError("Insufficient observations or features")
    _, s, vt = np.linalg.svd(deltas.astype(float), full_matrices=False)
    if (
        not np.isfinite(s).all()
        or s[n - 1] <= np.finfo(float).eps * max(deltas.shape) * s[0]
    ):
        raise ValueError("Underdetermined basis")
    return vt[:n], np.cumsum(s**2) / (s @ s)


def project(delta, basis, k, mask=None):
    if k <= 0 or k > len(basis):
        raise ValueError("Invalid rank")
    modes = basis[:k]
    if mask is None:
        return (modes @ delta) @ modes
    # Masking breaks orthonormality. Solve on valid coordinates only.
    restricted = modes[:, mask].T
    coef = np.linalg.lstsq(restricted, delta[mask], rcond=None)[0]
    result = np.zeros_like(delta, dtype=float)
    result[mask] = restricted @ coef
    return result


def channel_energy(delta, n):
    """Within one scene, rank k here costs k vectors per axis, not k scalars."""
    s = np.linalg.svd(delta, compute_uv=False)
    if not (s @ s > 0):
        raise ValueError("Missing channel signal")
    return np.cumsum(s[:n] ** 2) / (s @ s)


def capture(before, after):
    denom = np.square(before.astype(float)).sum()
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("No baseline error")
    return float(1 - np.square(after.astype(float)).sum() / denom)


def features(a, b, bg):
    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-12)

    a, b, bg = (x.astype(float) for x in (a, b, bg))
    return np.column_stack((unit(a - bg), unit(b - bg), unit(bg), np.ones(len(bg))))


def ridge(x, coefficients):
    return x.T @ np.linalg.solve(x @ x.T + 0.03 * np.eye(len(x)), coefficients)


def schedule(root):
    prefix, n = PANELS[root.name]
    rows = json.loads((root / "data/rows.json").read_text())
    expected = {
        (f"{prefix}{str(i) if prefix == 's' else f'{i:02d}'}_{g}", i, g, pair[0])
        for i in range(n)
        for g, pair in comp.GAPS.items()
    }
    if (
        len(rows) != len(expected)
        or {(r["key"], r["setting"], r["regime"], r["gap"]) for r in rows} != expected
    ):
        raise ValueError("Wrong split or schedule")
    return rows


def panel(root, model, rows, arm):
    return np.stack(
        [
            comp.read_z(root / model / "z" / f"{r['key']}_{arm}.f32", model).ravel()
            for r in rows
        ]
    )


def source(root, model, rows):
    a, b, bg = (panel(root, model, rows, s) for s in ("a", "b", "bg"))
    return comp.add(a, b, bg), features(a, b, bg)


def remote_mask(root, row, model):
    zones = comp.zones(*comp.masks(root, row), row["gap"])
    return np.repeat(~zones["union1"].ravel(), comp.CHANNELS[model])


def fingerprints(items):
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in items]


def train(base, model):
    root = base / "fit"
    rows = schedule(root)
    summed, x = source(root, model, rows)
    targets = panel(root, model, rows, "ab")
    delta = targets.astype(float) - summed
    remote = np.stack([remote_mask(root, r, model) for r in rows])
    arrays, spectrum = {}, {}
    for mode, d in [("full", delta), ("global", delta * remote)]:
        basis, energy = fit_basis(d, max(RANKS))
        arrays[mode] = basis
        arrays[mode + "_w"] = ridge(x, d @ basis.T)
        spectrum[mode] = energy.tolist()
    out = root / model
    with (out / "basis.npz").open("xb") as f:
        np.savez(f, **arrays)
    comp.save_json(
        out / "train.json",
        dict(spectrum=spectrum, targets=fingerprints(targets), sources=fingerprints(x)),
    )


def digest(folder):
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.glob("*.f32"))
    }


def save_z(path, values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    with path.open("xb") as f:
        values.astype("<f4").tofile(f)


def predict(root, model):
    """Lock source predictions before any oracle regions are supplied."""
    rows = schedule(root)
    train_dir = root.parent / "fit" / model
    meta = json.loads((train_dir / "train.json").read_text())
    summed, x = source(root, model, rows)
    if set(fingerprints(x)) & set(meta["sources"]):
        raise ValueError("Duplicate training input")
    d = root / model
    out = d / "latent"
    out.mkdir()
    remote_out = d / "remote_prediction"
    remote_out.mkdir()
    for row, z in zip(rows, summed):
        save_z(out / f"{row['key']}_sum.f32", z)
    with np.load(train_dir / "basis.npz") as basis:
        for mode in ("full", "global"):
            coeff = x @ basis[mode + "_w"]
            for k in RANKS:
                correction = coeff[:, :k] @ basis[mode][:k]
                for row, z, c in zip(rows, summed, correction):
                    if mode == "global":
                        save_z(remote_out / f"{row['key']}_blind{k}.f32", z + c)
                    else:
                        save_z(out / f"{row['key']}_predict{k}.f32", z + c)
    comp.save_json(d / "source.json", dict(full=digest(out), remote=digest(remote_out)))


def verify_source(d):
    locked = json.loads((d / "source.json").read_text())
    pred = {
        k: v for k, v in digest(d / "latent").items() if "_predict" in k or "_sum" in k
    }
    if pred != locked["full"] or digest(d / "remote_prediction") != locked["remote"]:
        raise ValueError("Source-only result changed")


def probe(root, model):
    d = root / model
    verify_source(d)
    rows = schedule(root)
    train_dir = root.parent / "fit" / model
    meta = json.loads((train_dir / "train.json").read_text())
    targets = panel(root, model, rows, "ab")
    if set(fingerprints(targets)) & set(meta["targets"]):
        raise ValueError("Duplicate joint latent in test and training")
    out = d / "latent"
    with np.load(train_dir / "basis.npz") as basis:
        full, background = basis["full"], basis["global"]
    diagnostics = {}
    for row, target in zip(rows, targets):
        key = row["key"]
        remote = remote_mask(root, row, model)
        total = comp.read_z(out / f"{key}_sum.f32", model).ravel()
        base = np.where(remote, total, target)
        save_z(out / f"{key}_remote.f32", base)
        delta = target.astype(float) - total
        mat = delta[remote].reshape(-1, comp.CHANNELS[model])
        diagnostics[key] = dict(
            channel=channel_energy(mat, max(RANKS)).tolist(), cells=len(mat)
        )
        for k in RANKS:
            save_z(out / f"{key}_full{k}.f32", total + project(delta, full, k))
            save_z(
                out / f"{key}_global{k}.f32",
                base + project(delta, background, k, remote),
            )
            forecast = comp.read_z(
                d / "remote_prediction" / f"{key}_blind{k}.f32", model
            ).ravel()
            save_z(out / f"{key}_blind{k}.f32", np.where(remote, forecast, target))
    comp.save_json(d / "probe.json", diagnostics)
    comp.save_json(d / "locked.json", digest(out))


def move_correction(old_sum, old_prediction, new_sum):
    """Move a previously predicted residual down three packed rows without wrapping."""
    if old_sum.shape != old_prediction.shape or old_sum.shape != new_sum.shape:
        raise ValueError("Incompatible grids")
    moved = new_sum.copy()
    moved[3:] += old_prediction[:-3] - old_sum[:-3]
    return moved


def transport(base, model):
    """Use the previous estimate and known joint displacement, without either answer."""
    previous = base / "novel"
    current = base / "shifted"
    for root in (previous, current):
        verify_source(root / model)
    d = current / model / "carried"
    out = d / "latent"
    out.mkdir(parents=True)
    for row in schedule(current):
        key = row["key"]
        prefix = previous / model / "latent"
        old = "n" + key[1:]
        old_sum = comp.read_z(prefix / f"{old}_sum.f32", model)
        new_sum = comp.read_z(current / model / "latent" / f"{key}_sum.f32", model)
        for k in RANKS:
            pred = comp.read_z(prefix / f"{old}_predict{k}.f32", model)
            save_z(out / f"{key}_carry{k}.f32", move_correction(old_sum, pred, new_sum))
    comp.save_json(d / "locked.json", digest(out))


def meets_goal(candidate, baseline):
    """Exploratory thresholds on paired scenes or panel medians."""
    return bool(
        candidate["captured"] >= 0.90
        and candidate["object_mae"] <= 0.5 * baseline["object_mae"]
        and candidate["remote_mae"] <= baseline["remote_mae"]
        and candidate["alpha_mae"] <= baseline["alpha_mae"]
    )


def compare(root, model, row, methods=METHODS):
    d = root / model
    key = row["key"]
    a, b = comp.masks(root, row)
    zones = comp.zones(a, b, row["gap"])
    target = comp.read_z(d / "z" / f"{key}_ab.f32", model).astype(float)
    joint = comp.png(d / "png" / f"{key}_ab.png")
    raw = comp.png(root / "data/frames" / f"{key}_ab.png")

    def evaluate(arm):
        folder = d / "carried" if arm.startswith("carry") else d
        candidate = comp.read_z(folder / "latent" / f"{key}_{arm}.f32", model)
        image = comp.png(folder / "png" / f"{key}_{arm}.png")
        m = comp.decoded(image, joint, raw, a | b, zones)
        m["max_rgb"] = int(abs(image[..., :3].astype(float) - joint[..., :3]).max())
        return target - candidate, m

    results, before = {}, {}
    for arm in ("sum", "remote"):
        before[arm], results[arm] = evaluate(arm)
    if np.any(before["remote"][zones["union1"]]):
        raise ValueError("Remote baseline changed the object region")
    for name in methods:
        inner_exact = name in ("global", "blind")
        base = "remote" if inner_exact else "sum"
        last = 0.0
        for k in RANKS:
            arm = f"{name}{k}"
            residual, m = evaluate(arm)
            if inner_exact and np.any(residual[zones["union1"]]):
                raise ValueError("Changed inner cells in a remote-only diagnostic")
            m["captured"] = capture(before[base], residual)
            if name in ("full", "global") and m["captured"] + 1.0e-6 < last:
                raise ValueError("Nested oracle projection increased error")
            last = m["captured"]
            m["goal"] = meets_goal(m, results[base])
            results[arm] = m
    return results


def summarize(cases):
    out = {}
    for arm in cases[0]:
        metrics = [r[arm] for r in cases]
        summary = comp.medians(
            [{k: v for k, v in m.items() if k != "goal"} for m in metrics]
        )
        if arm not in ("sum", "remote"):
            base = "remote" if arm.startswith(("global", "blind")) else "sum"
            summary["goals"] = sum(m["goal"] for m in metrics)
            summary["median_goal"] = meets_goal(summary, out[base])
            summary["object_wins"] = sum(
                r[arm]["object_mae"] < r[base]["object_mae"] for r in cases
            )
            summary["worst_object_delta"] = max(
                r[arm]["object_mae"] - r[base]["object_mae"] for r in cases
            )
            summary["min_captured"] = min(m["captured"] for m in metrics)
        out[arm] = dict(n=len(cases), **summary)
    return out


def score(root, model, carried=False):
    d = root / model
    verify_source(d)
    if carried:
        d = d / "carried"
    if digest(d / "latent") != json.loads((d / "locked.json").read_text()):
        raise ValueError("Latents modified after projection")
    rows = schedule(root)
    methods = ("carry",) if carried else METHODS
    records = {r["key"]: compare(root, model, r, methods) for r in rows}
    groups = {"all": summarize(list(records.values()))}
    for regime in comp.GAPS:
        groups[regime] = summarize(
            [records[r["key"]] for r in rows if r["regime"] == regime]
        )
    comp.save_json(d / "score.json", records)
    comp.save_json(d / "summary.json", groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("train", "predict", "probe", "score", "transport", "score-transport"),
    )
    parser.add_argument("base", type=Path)
    parser.add_argument("model", choices=comp.CHANNELS)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.base, args.model)
    elif args.stage == "transport":
        transport(args.base, args.model)
    elif args.stage == "score-transport":
        score(args.base / "shifted", args.model, carried=True)
    else:
        operation = {"predict": predict, "probe": probe, "score": score}[args.stage]
        for name in ("fixture", "novel", "shifted"):
            operation(args.base / name, args.model)


if __name__ == "__main__":
    main()
