#!/usr/bin/env python3
"""Run a frozen Yale head on unseen people and a pre-aligned sweater portrait."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen_image21_yale_relight import (
    CHANNELS, SCALE, SPLITS, TARGETS, CanonicalRelight, Relight, hashes, indices, latent, load, manifest, pairs,
)


def resize_grid(z, size):
    """Linear interpolation at token centers. Applies only to latent tensors."""
    if z.ndim != 3 or z.shape[0] != z.shape[1] or size < 1:
        raise ValueError("Expected a square HWC grid and a positive output side")
    n = z.shape[0]
    u = np.clip((np.arange(size) + 0.5) * n / size - 0.5, 0, n - 1)
    lo = u.astype(int)
    hi = (lo + 1).clip(max=n-1)
    w = (u - lo).astype(np.float32)
    a = z[lo] * (1 - w[:, None, None]) + z[hi] * w[:, None, None]
    return a[:, lo] * (1 - w[None, :, None]) + a[:, hi] * w[None, :, None]


def infer(model, stats, source, target, audit=None):
    x = mx.array((source - stats["mean"]) / stats["std"])
    delta, direction = model(x, mx.array(np.asarray(target, np.float32) / SCALE))
    # Verify the same-coordinate control on the actual input batch.
    anchor, _ = model(x, direction)
    anchor = np.asarray(anchor)
    if not np.isfinite(anchor).all():
        raise ValueError("Nonfinite same-light prediction")
    nonzero = int(np.count_nonzero(anchor))
    if nonzero and not (isinstance(model, CanonicalRelight) and model.readout == "direct"):
        raise ValueError("Same-light identity failed")
    if audit is not None:
        audit.update(same_angle_nonzero=nonzero, same_angle_standardized_rmse=float(
            np.sqrt(np.mean(np.square(anchor, dtype=np.float64)))))
    pred = np.asarray(delta) * stats["std"]
    if not (np.isfinite(pred).all() and np.isfinite(np.asarray(direction)).all()):
        raise ValueError("Nonfinite model prediction")
    return pred, np.asarray(direction) * SCALE


def save(path, values):
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite prediction at {path}")
    np.asarray(values, dtype="<f4").tofile(path)


def portrait(model, stats, original, out, *, whole_frame=False):
    # The fixture is a known 512px frontal portrait. Do not use this locator
    # for other inputs. Only the head's delta is resampled and tapered.
    if original.shape[:2] != (32, 32):
        raise ValueError("Expected the 512px portrait")
    region = np.s_[11:21, 11:21]
    z = original if whole_frame else resize_grid(original[region], 12)
    edits = {"neutral": (0, 0), "reverse": (-35, 15)}
    if isinstance(model, CanonicalRelight):
        edits["opposite"] = (35, 15)
    delta, src = infer(model, stats, np.stack([z] * len(edits)), list(edits.values()))
    folder = out / "girl-z"
    folder.mkdir(exist_ok=True)
    save(folder / "base.f32", original)
    if whole_frame:
        # Extrapolation control for a model trained on tight face crops.
        # One source direction and one requested light for the entire frame.
        for name, d in zip(edits, delta):
            save(folder / f"{name}.f32", original + d)
        return dict(estimated_source=src[0].tolist(), targets=edits, roi_xyxy_tokens=[0, 0, 32, 32])
    edge = np.minimum(np.arange(10), np.arange(9, -1, -1))
    window = np.sin(0.5 * np.pi * np.minimum((edge + 0.5) / 2.5, 1)) ** 2
    weight = np.outer(window, window).astype(np.float32)
    for name, d in zip(edits, delta):
        result = original.copy()
        result[region] += resize_grid(d, 10) * weight[..., None]
        save(folder / f"{name}.f32", result)
    return dict(estimated_source=src[0].tolist(), targets=edits, roi_xyxy_tokens=[11, 11, 21, 21])


def apply(root, codec, person, *, whole_frame=False):
    groups, angles = manifest(root)
    out = root / "runs" / codec
    meta = json.loads((out / "selection.json").read_text())
    if (meta["codec"] != codec or meta["hashes"] != hashes(out)
            or meta["angles"] != [list(v) for v in angles]
            or meta["train"] != sorted(SPLITS["train"]) or meta["val"] != sorted(SPLITS["val"])):
        raise ValueError("Checkpoint, codec, roster or angle mismatch")
    model = Relight.from_metadata(CHANNELS[codec], meta)
    model.load_weights(str(out / "net.safetensors"))
    model.eval()
    with np.load(out / "stats.npz", allow_pickle=False) as data:
        stats = dict(data)
    heldout = load(root, codec, groups, angles, "test", meta["digests"].copy())
    source, target = pairs(heldout, angles)
    roster = sorted(SPLITS["test"])
    requested = np.tile(np.asarray(TARGETS, np.float32), (len(roster), 1))
    audit = {}
    delta, estimated = infer(model, stats, source, requested, audit)
    pred = source + delta
    i, j = indices(angles)
    population = stats["population"]
    control = source + np.tile(population[j] - population[i], (len(roster), 1, 1, 1))
    residual = np.mean((source - target) ** 2)
    def relative(z):
        return float(np.sqrt(np.mean((z - target) ** 2) / residual))

    folder = out / "test-z"
    folder.mkdir(exist_ok=True)
    rows = []
    for n, (p, mean_pred, true, src) in enumerate(zip(pred, control, target, estimated)):
        a, e = TARGETS[n % len(TARGETS)]
        ident = roster[n // len(TARGETS)]
        key, src_key = groups[ident][a, e], groups[ident][-a, e]
        save(folder / f"{key}.f32", true)
        save(folder / f"{key}-pred.f32", p)
        save(folder / f"{key}-mean.f32", mean_pred)
        rows.append(dict(key=key, id=ident, split="test", az=a, el=e, estimated_source=src.tolist(),
                         source=f"../../input/frames/{src_key}.png", target=f"../../input/frames/{key}.png",
                         pred=f"test/{key}-pred.png", mean=f"test/{key}-mean.png",
                         noop=f"test/{src_key}.png", oracle=f"test/{key}.png"))
    (out / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "mean-manifest.json").write_text(json.dumps([dict(r, pred=r["mean"]) for r in rows], indent=2) + "\n")
    result = dict(test_people=roster, transfers=len(rows), model_rrmse=relative(pred),
                  known_light_mean_rrmse=relative(control), **audit,
                  source_angle_mae=np.abs(estimated - requested * [-1, 1]).mean(0).tolist())
    if person:
        result["portrait"] = portrait(model, stats, latent(person, CHANNELS[codec], side=32),
                                      out, whole_frame=whole_frame)
    print(json.dumps(result, indent=2))
    (out / "test.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("--sweater", type=Path, help="512px original portrait in decoder packing")
    p.add_argument("--whole-frame", action="store_true",
                   help="Test the frozen head on all portrait tokens in a separate run directory")
    args = p.parse_args()
    if args.whole_frame and not args.sweater:
        p.error("--whole-frame requires --sweater")
    apply(args.root, args.codec, args.sweater, whole_frame=args.whole_frame)
