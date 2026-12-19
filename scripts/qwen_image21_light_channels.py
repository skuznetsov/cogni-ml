#!/usr/bin/env python3
"""Read out light direction on Yale and probe cast-shadow channels by substitution."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

CHANNELS = {"qwen": 64, "ideogram": 128}
SPLITS = {"train": set(range(1, 30)) - {14}, "val": set(range(30, 34)),
          "test": set(range(34, 40))}
SCALE = np.array([60., 45.])
LAMBDAS = (0.001, 0.01, 0.1, 1., 10.)


def load_data(root, codec):
    rows = json.loads((root / "input/rows.json").read_text())
    groups = {}
    keys = set()
    for row in rows:
        ident, split, key = row["id"], row["split"], row["key"]
        angle = (row["az"], row["el"])
        if (ident not in SPLITS.get(split, ()) or key in keys
                or not key.replace("_", "").isalnum()
                or angle in groups.setdefault(ident, {})):
            raise ValueError("Invalid or duplicate row")
        keys.add(key)
        groups[ident][angle] = key
    if set(groups) != set.union(*SPLITS.values()):
        raise ValueError("Incomplete identity roster")
    angles = sorted(groups[1])
    if len(angles) != 30 or any(sorted(g) != angles for g in groups.values()):
        raise ValueError("Unbalanced directions")
    channels = CHANNELS[codec]
    features, energies = {}, []
    total, squares, count = np.zeros(channels), np.zeros(channels), 0
    for ident in sorted(groups):
        images = []
        for angle in angles:
            path = root / "z" / codec / (groups[ident][angle] + ".f32")
            if path.stat().st_size != 12 * 12 * channels * 4:
                raise ValueError(f"Wrong latent size: {path}")
            x = np.fromfile(path, dtype="<f4").reshape(12, 12, channels)
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite latent: {path}")
            images.append(x)
        x = np.stack(images).astype(np.float64)
        # 3 by 3 spatial averages, each covering a 4 by 4 region.
        features[ident] = x.reshape(30, 3, 4, 3, 4, channels).mean((2, 4)).reshape(30, 9, channels)
        if ident in SPLITS["train"]:
            energies.append(((x - x.mean(axis=0)) ** 2).mean((0, 1, 2)))
            total += x.sum((0, 1, 2))
            squares += (x * x).sum((0, 1, 2))
            count += np.prod(x.shape[:3])
    variance = np.maximum(squares / count - (total / count) ** 2, 0)
    energy = np.mean(energies, axis=0)
    standardized = energy / np.maximum(variance, 1e-12)
    result = {}
    for split, ids in SPLITS.items():
        result[split] = np.concatenate([features[i] for i in sorted(ids)])
    targets = {s: np.tile(np.asarray(angles, dtype=float), (len(ids), 1))
               for s, ids in SPLITS.items()}
    return result, targets, energy, standardized


def concentration(energy):
    order = np.argsort(-energy, kind="stable")
    cumulative = np.cumsum(energy[order]) / max(float(energy.sum()), 1e-30)
    return {"ranking": order.tolist(), "top8_share": float(cumulative[min(7, len(order)-1)]),
            "channels_for_90pct": int(np.searchsorted(cumulative, 0.9) + 1) if energy.sum() else 0,
            "energy": energy.tolist()}


def ridge_probe(features, targets, channels):
    # Standardize spatial features using train statistics only. No identity
    # labels or paired views are required to predict a single image.
    matrices = [features[s][:, :, channels].reshape(len(features[s]), -1)
                for s in ("train", "val", "test")]
    train, val, test = matrices
    mean, std = train.mean(0), np.maximum(train.std(0), 1e-6)
    train, val, test = [(x - mean) / std for x in matrices]
    y = targets["train"] / SCALE
    intercept = y.mean(0)
    y = y - intercept
    # Solve the smaller of the primal and dual systems once per feature set.
    dual = train.shape[1] > train.shape[0]
    gram = train @ train.T if dual else train.T @ train
    eigenvalues, vectors = np.linalg.eigh(gram / len(train))
    eigenvalues = np.maximum(eigenvalues, 0)
    rhs = vectors.T @ (y if dual else train.T @ y / len(train))
    best = None
    for penalty in LAMBDAS:
        coef = vectors @ (rhs / (eigenvalues[:, None] + penalty))
        if dual:
            coef = train.T @ coef / len(train)
        prediction = (val @ coef + intercept) * SCALE
        loss = float(np.mean(((prediction - targets["val"]) / SCALE) ** 2))
        if best is None or loss < best[0]:
            best = loss, penalty, coef
    _, penalty, coef = best
    prediction = (test @ coef + intercept) * SCALE
    return {"lambda": penalty, **score(prediction, targets["test"], targets["train"].mean(0))}


def score(prediction, truth, baseline):
    return {"mae_degrees": np.abs(prediction - truth).mean(0).tolist(),
            "normalized_mse": float(np.mean(((prediction - truth) / SCALE) ** 2)),
            "r2_vs_train_mean": float(1 - np.sum(((prediction - truth) / SCALE) ** 2)
                                      / np.sum(((baseline - truth) / SCALE) ** 2))}


def analyze(root, codec, seed, draws):
    features, targets, raw, standardized = load_data(root, codec)
    raw_stats, std_stats = concentration(raw), concentration(standardized)
    order = np.asarray(std_stats["ranking"])
    n = len(order)
    subsets = {"all": np.arange(n), "top1": order[:1], "top4": order[:4],
               "top8": order[:8], "drop_top8": order[8:]}
    rng = np.random.default_rng(seed)
    for size in (1, 4, 8):
        for draw in range(draws):
            subsets[f"random{size}_{draw}"] = rng.choice(n, size, replace=False)
    results = {name: {"channels": idx.tolist(), **ridge_probe(features, targets, idx)}
               for name, idx in subsets.items()}
    baseline = np.broadcast_to(targets["train"].mean(0), targets["test"].shape)
    results["constant"] = score(baseline, targets["test"], targets["train"].mean(0))
    return {"codec": codec, "raw": raw_stats, "standardized": std_stats,
            "ranking": "train standardized within-identity light variance",
            "probes": results}


def yale_analysis(args):
    report = {"seed": args.seed, "draws": args.draws, "lambdas": LAMBDAS,
              "split_ids": {s: sorted(ids) for s, ids in SPLITS.items()},
              "results": [analyze(args.root, c, args.seed, args.draws) for c in CHANNELS]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def read_cast_rows(root):
    rows = json.loads((root / "rows.json").read_text())
    keys, pairs = set(), {}
    for row in rows:
        key, pair, split = row["key"], row["pair"], row["split"]
        if (not re.fullmatch(r"[a-zA-Z0-9_-]+", key)
                or key in keys or split not in ("train", "val", "test")):
            raise ValueError("Invalid cast row")
        keys.add(key)
        pairs.setdefault(pair, []).append(row)
    for group in pairs.values():
        if (len(group) != 2 or {r["pos"] for r in group} != {"a", "b"}
                or len({r["split"] for r in group}) != 1):
            raise ValueError("Invalid or split cast pair")
    return rows, pairs


def read_cast_latent(root, codec, key, state):
    channels = CHANNELS[codec]
    path = root / "z" / codec / f"{key}_{state}.f32"
    if path.stat().st_size != 12 * 12 * channels * 4:
        raise ValueError(f"Wrong latent size: {path}")
    value = np.fromfile(path, dtype="<f4").reshape(12, 12, channels)
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite latent: {path}")
    return value


def intervention(clean, lit, selected, mode):
    if clean.shape != lit.shape or mode not in ("top", "rest", "random", "yale"):
        raise ValueError("Invalid intervention")
    result = lit.copy() if mode == "rest" else clean.copy()
    result[..., selected] = clean[..., selected] if mode == "rest" else lit[..., selected]
    return result


def basis(gram):
    """Uncentered channel SVD of train deltas. Zero change must stay zero."""
    return np.linalg.eigh(gram)[1][:, ::-1].copy()


def project(delta, directions, rank):
    axes = directions[:, :rank]
    return (delta @ axes) @ axes.T


RANKS = (1, 8)


def cast_analysis(root, codec, seed):
    rows, pairs = read_cast_rows(root)
    channels = CHANNELS[codec]
    totals = {split: np.zeros(channels) for split in ("train", "val", "test")}
    gram = {s: np.zeros((channels, channels)) for s in totals}
    counts = {split: 0 for split in totals}
    clean_sum, clean_sq, clean_count = np.zeros(channels), np.zeros(channels), 0
    for row in rows:
        split = row["split"]
        clean = read_cast_latent(root, codec, row["key"], "clean").astype(np.float64)
        lit = read_cast_latent(root, codec, row["key"], "lit").astype(np.float64)
        delta = (lit - clean).reshape(-1, channels)
        gram[split] += delta.T @ delta
        totals[split] += ((lit - clean) ** 2).sum((0, 1))
        counts[split] += 12 * 12
        if split == "train":
            clean_sum += clean.sum((0, 1))
            clean_sq += (clean * clean).sum((0, 1))
            clean_count += 12 * 12
    if not all(counts.values()):
        raise ValueError("Missing cast split")
    variance = np.maximum(clean_sq / clean_count - (clean_sum / clean_count) ** 2, 1e-12)
    raw = {s: totals[s] / counts[s] for s in totals}
    normalized = {s: raw[s] / variance for s in totals}
    order = np.argsort(-normalized["train"], kind="stable")
    top = order[:8]
    random = np.random.default_rng(seed).choice(channels, 8, replace=False)
    yale_path = root / "channels" / "yale.json"
    yale = json.loads(yale_path.read_text())
    yale_codec = next(r for r in yale["results"] if r["codec"] == codec)
    yale_top = yale_codec["standardized"]["ranking"][:8]
    out = root / "channels" / "cast" / codec
    out.mkdir(parents=True, exist_ok=True)
    (out / "z").mkdir(exist_ok=True)
    directions = basis(gram["train"])
    np.save(out / "basis.npy", directions)
    for row in rows:
        if row["split"] != "test":
            continue
        key = row["key"]
        clean = read_cast_latent(root, codec, key, "clean")
        path = root / "runs" / codec / "z" / f"{key}_pred.f32"
        pred = np.fromfile(path, dtype="<f4").reshape(clean.shape)
        if not np.isfinite(pred).all():
            raise ValueError("Invalid model output")
        # Compare the same prediction restricted to eight axes vs eight mixtures.
        intervention(clean, pred, top, "top").astype("<f4").tofile(out / "z" / f"{key}_axes8.f32")
        for rank in RANKS:
            value = clean + project(pred - clean, directions, rank)
            value.astype("<f4").tofile(out / "z" / f"{key}_rank{rank}.f32")
    positions = []
    held_pairs = sorted(k for k, group in pairs.items() if group[0]["split"] == "test")[:8]
    if len(held_pairs) != 8:
        raise ValueError("Need eight held-out pairs")
    for pair in held_pairs:
        for row in sorted(pairs[pair], key=lambda r: r["pos"]):
            key = row["key"]
            positions.append(key)
            clean = read_cast_latent(root, codec, key, "clean")
            lit = read_cast_latent(root, codec, key, "lit")
            for mode, selected in (("top", top), ("rest", top), ("random", random), ("yale", yale_top)):
                intervention(clean, lit, selected, mode).astype("<f4").tofile(
                    out / "z" / f"{key}_{mode}.f32")

    def share(energy):
        return float(energy[top].sum() / max(float(energy.sum()), 1e-30))

    def retention(g):
        energy = np.diag(directions.T @ g @ directions)
        return {str(k): float(energy[:k].sum() / max(np.trace(g), 1e-30)) for k in RANKS}

    report = dict(codec=codec, seed=seed, ranking="train mean squared delta / clean channel variance",
                  clean_variance=variance.tolist(), top8=top.tolist(), random8=random.tolist(),
                  yale_top8=yale_top, overlap=sorted(set(top.tolist()) & set(yale_top)),
                  positions=positions, splits={
                      s: dict(retained=retention(gram[s]), raw_energy=raw[s].tolist(), normalized_energy=normalized[s].tolist(),
                              raw_top8_share=share(raw[s]), normalized_top8_share=share(normalized[s]),
                              positions=counts[s] // (12 * 12)) for s in totals})
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def score_cast(root, codec):
    from qwen_image21_cast_score import read_image, score_pair, summarize
    _, groups = read_cast_rows(root)
    out = root / "channels" / "cast" / codec
    manifest = json.loads((out / "report.json").read_text())
    test = sorted(k for k, g in groups.items() if g[0]["split"] == "test")
    held = test[:8]
    keys = [r["key"] for k in held for r in sorted(groups[k], key=lambda r: r["pos"])]
    if manifest["codec"] != codec or len(keys) != 16 or manifest["positions"] != keys:
        raise ValueError("Intervention manifest does not match test pairs")
    oracle = ("top", "rest", "random", "yale")
    projected = ("axes8",) + tuple(f"rank{k}" for k in RANKS)
    scores = {method: {} for method in oracle + projected}
    for pair in test:
        methods = oracle + projected if pair in held else projected
        poses = {}
        for row in groups[pair]:
            key = row["key"]
            base = root / "runs" / codec / "png"
            pose = {m: read_image(base / f"{key}_{m}.png") for m in ("clean", "lit")}
            pose.update({m: read_image(out / "png" / f"{key}_{m}.png") for m in methods})
            pose["receiver"] = read_image(root / "masks" / f"{key}_receiver.png", mask=True) > 0.5
            pose["shadow"] = read_image(root / "masks" / f"{key}_shadow.png", mask=True)
            poses[row["pos"]] = pose
        for method in methods:
            scores[method][pair] = score_pair(poses, method)
    report = {m: dict(pooled=summarize(s), pairs=s) for m, s in scores.items()}
    (out / "decoded.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    yale = actions.add_parser("yale", help="Fit direction probes from the Yale latent cache")
    yale.add_argument("root", type=Path)
    yale.add_argument("--output", type=Path, required=True)
    yale.add_argument("--seed", type=int, default=8461)
    yale.add_argument("--draws", type=int, default=5)
    for action, help_text in (("cast", "Write oracle substitutions and project global predictions"),
                              ("score", "Measure decoded substitutions")):
        sub = actions.add_parser(action, help=help_text)
        sub.add_argument("root", type=Path)
        sub.add_argument("codec", choices=CHANNELS)
        if action == "cast":
            sub.add_argument("--seed", type=int, default=8461)
    args = parser.parse_args()
    if args.action == "yale":
        if args.draws < 1:
            parser.error("--draws must be positive")
        yale_analysis(args)
    elif args.action == "cast":
        cast_analysis(args.root, args.codec, args.seed)
    else:
        score_cast(args.root, args.codec)


if __name__ == "__main__":
    main()
