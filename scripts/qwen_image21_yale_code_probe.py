#!/usr/bin/env python3
"""Measure variation and residual lighting in frozen single-view Yale codes."""
import argparse
import json
from pathlib import Path

import numpy as np


def structure(code, reference):
    """Compare within-person variation and separation in one codec's units."""
    if (code.shape != reference.shape or code.ndim < 3 or min(code.shape[:2]) < 2 or
            not np.isfinite(code).all() or not np.isfinite(reference).all()):
        raise ValueError("Expected finite matching person, light and feature dimensions")
    code = code.astype(np.float64)
    reference = reference.astype(np.float64)
    means = code.mean(axis=1, keepdims=True)
    true = reference.mean(axis=1, keepdims=True)
    between = means - means.mean(axis=0)
    signal = true - true.mean(axis=0)
    energy = np.mean(signal ** 2)
    if energy <= 0:
        raise ValueError("No reference identity variation")
    return dict(within_rms=float(np.sqrt(np.mean((code - means) ** 2))),
                between_rms=float(np.sqrt(np.mean(between ** 2))),
                identity_gain=float(np.mean(signal * between) / energy),
                mean_error_rms=float(np.sqrt(np.mean((means - true) ** 2))),
                single_to_mean_rms=float(np.sqrt(np.mean((code - true) ** 2))))


def angle_probe(groups, angles):
    """Fit direction on training people. Select ridge strength on validation only."""
    angles = np.asarray(angles, dtype=np.float64)
    arrays = [x.reshape(-1, np.prod(x.shape[2:])) for x in groups]
    if (len(groups) != 3 or angles.ndim != 2 or angles.shape[1] != 2 or
            not np.isfinite(angles).all() or
            any(x.shape[1] != len(angles) or not np.isfinite(x).all() for x in groups)):
        raise ValueError("Invalid angle probe input")
    y = [np.tile(angles, (len(x), 1)) for x in groups]
    intercept = y[0].mean(axis=0)
    center = arrays[0].mean(axis=0, dtype=np.float64).astype(np.float32)
    train = arrays[0] - center
    gram, val, test = [(x - center) @ train.T for x in arrays]
    scale = max(1e-12, float(np.diag(gram).mean()))
    spectrum, vectors = np.linalg.eigh(gram.astype(np.float64) / scale)
    rhs = vectors.T @ (y[0] - intercept)
    best = float("inf")
    for strength in (0.001, 0.01, 0.1, 1., 10., 100.):
        weights = vectors @ (rhs / (np.maximum(0, spectrum[:, None]) + strength)) / scale
        error = np.mean((val @ weights + intercept - y[1]) ** 2)
        if error < best:
            best, selected, fitted = error, strength, weights
    residual = test @ fitted + intercept - y[2]
    total = np.sum((y[2] - intercept) ** 2)
    if total <= 0:
        raise ValueError("Need different illumination directions")
    return dict(ridge=selected, test_mae_deg=np.abs(residual).mean(axis=0).tolist(),
                constant_mae_deg=np.abs(y[2] - intercept).mean(axis=0).tolist(),
                test_r2=float(1 - np.sum(residual ** 2) / total))


def reference_indices(angles, targets):
    """Exclude every evaluated light and its opposite from the 24-view panel."""
    excluded = set(targets) | {(-a, e) for a, e in targets}
    keep = [i for i, pair in enumerate(angles) if pair not in excluded]
    if len(angles) != 30 or len(set(angles)) != 30 or len(keep) != 24:
        raise ValueError("Expected 24 independent references and six bilateral lights")
    return keep


def save_controls(out, model, z, mu, std, groups, angles):
    """Emit multi-view controls separately from all single-view predictions."""
    import mlx.core as mx
    from qwen_image21_yale_relight import SCALE, SPLITS, TARGETS

    keep = reference_indices(angles, TARGETS)
    panel = mx.array(z[:, keep])
    people = sorted(SPLITS["test"])
    requests = mx.array(np.tile(np.asarray(TARGETS, np.float32) / SCALE, (len(people), 1)))
    codes = mx.stack([mx.mean(model.analyze(person)[0], axis=0) for person in panel])
    for name, shared in (("pool24", codes), ("mean24", mx.mean(panel, axis=1))):
        pred = np.asarray(model.render(mx.repeat(shared, len(TARGETS), axis=0), requests)) * std + mu
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite multi-view prediction")
        folder = out / (name + "-z")
        folder.mkdir(exist_ok=True)
        rows = []
        for i, p in enumerate(pred):
            person = people[i // len(TARGETS)]
            a, e = TARGETS[i % len(TARGETS)]
            key, src = groups[person][a, e], groups[person][-a, e]
            p.astype("<f4").tofile(folder / f"{key}-pred.f32")
            rows.append(dict(key=key, id=person, split="test", az=a, el=e, control=name,
                             reference_angles=[angles[j] for j in keep],
                             source=f"../../input/frames/{src}.png", target=f"../../input/frames/{key}.png",
                             mean=f"test/{key}-mean.png", noop=f"test/{src}.png",
                             oracle=f"test/{key}.png", pred=f"{name}/{key}-pred.png"))
        (out / f"{name}-manifest.json").write_text(json.dumps(rows, indent=2) + "\n")


def run(root, codec, controls=False):
    import mlx.core as mx
    from qwen_image21_yale_relight import (
        CHANNELS, SPLITS, CanonicalRelight, hashes, load, manifest,
    )
    out = root / "runs" / codec
    groups, angles = manifest(root)
    meta = json.loads((out / "selection.json").read_text())
    if (meta["codec"] != codec or meta["architecture"] != "canonical"
            or meta["hashes"] != hashes(out) or meta["angles"] != list(map(list, angles))
            or any(meta[k] != sorted(SPLITS[k]) for k in ("train", "val"))):
        raise ValueError("Wrong model, weights or split")
    model = CanonicalRelight(CHANNELS[codec])
    model.load_weights(str(out / "net.safetensors"))
    model.eval()
    with np.load(out / "stats.npz") as stats:
        mu, std = stats["mean"], stats["std"]
    raw, codes, seen = [], [], {}
    for split in ("train", "val", "test"):
        z = (load(root, codec, groups, angles, split, seen) - mu) / std
        if split == "val" and seen != meta["digests"]:
            raise ValueError("Training or validation inputs changed")
        raw.append(z)
        # Each view is encoded independently. No view pooling at inference.
        codes.append(np.stack([np.asarray(model.analyze(mx.array(person))[0]) for person in z]))
    if controls:
        save_controls(out, model, raw[-1], mu, std, groups, angles)
    return {name: dict(**structure(x[-1], raw[-1]), **angle_probe(x, angles))
            for name, x in (("input", raw), ("code", codes))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=("qwen", "ideogram"))
    parser.add_argument("--controls", action="store_true",
                        help="Also write two 24-view controls for native decoding")
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.codec, args.controls), indent=2, allow_nan=False))
