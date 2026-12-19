#!/usr/bin/env python3
"""Score frozen Yale relighters across source lights in standardized latent space.

Usage: python3 scripts/qwen_image21_yale_consistency.py ROOT CODEC
Reports pooled and per-person metrics to stdout. Uses the same six source
directions for every target, selected across the sorted non-target directions.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def metrics(pred, target):
    """Predictions have shape [person,target,source,...], targets omit source.

    All values are in training-standardized latent units. Centering across
    targets removes each person's target-independent prediction.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (pred.ndim < 4 or target.shape != pred.shape[:2] + pred.shape[3:]
            or pred.shape[0] < 1 or min(pred.shape[1:3]) < 2):
        raise ValueError("Expected people, at least two targets and at least two sources")
    if not (np.isfinite(pred).all() and np.isfinite(target).all()):
        raise ValueError("Nonfinite predictions or targets")
    mean_pred = pred.mean(axis=2)
    dispersion = np.mean((pred - mean_pred[:, :, None]) ** 2)
    error = np.mean((pred - target[:, :, None]) ** 2)
    centered_pred = mean_pred - mean_pred.mean(axis=1, keepdims=True)
    centered_target = target - target.mean(axis=1, keepdims=True)
    signal = np.mean(centered_target ** 2)

    def ratio(value):
        return float(value / signal) if signal > 0 else None

    def rms_ratio(value):
        return float(np.sqrt(value / signal)) if signal > 0 else None

    return dict(source_dispersion_rmse=float(np.sqrt(dispersion)),
                target_rmse=float(np.sqrt(error)),
                target_signal_rms=float(np.sqrt(signal)),
                dispersion_over_signal=rms_ratio(dispersion),
                target_error_over_signal=rms_ratio(error),
                response_error_over_signal=rms_ratio(np.mean((centered_pred - centered_target) ** 2)),
                response_gain=ratio(np.mean(centered_pred * centered_target)))


def source_angles(angles, targets):
    candidates = [a for a in angles if a not in targets]
    if len(candidates) < 6:
        raise ValueError("Need six distinct non-target source directions")
    return [candidates[i] for i in np.linspace(0, len(candidates) - 1, 6, dtype=int)]


def run(root, codec, examples=None):
    # Keep the metric functions usable without MLX for CPU-only tests.
    import mlx.core as mx
    from qwen_image21_yale_relight import (
        CHANNELS, SCALE, SPLITS, TARGETS, Relight, hashes, load, manifest,
    )

    groups, angles = manifest(root)
    out = root / "runs" / codec
    meta = json.loads((out / "selection.json").read_text())
    if (meta["codec"] != codec or meta["hashes"] != hashes(out)
            or meta["angles"] != [list(a) for a in angles]
            or meta["train"] != sorted(SPLITS["train"])
            or meta["val"] != sorted(SPLITS["val"])):
        raise ValueError("Checkpoint, codec, roster or angle mismatch")
    with np.load(out / "stats.npz", allow_pickle=False) as data:
        mean, std = data["mean"], data["std"]
    channels = CHANNELS[codec]
    if (mean.shape != (channels,) or std.shape != (channels,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError("Invalid normalization statistics")
    roster = sorted(SPLITS["test"])
    heldout = load(root, codec, groups, angles, "test", meta["digests"].copy())
    sources = source_angles(angles, TARGETS)
    src_idx = [angles.index(a) for a in sources]
    dst_idx = [angles.index(a) for a in TARGETS]
    model = Relight.from_metadata(channels, meta)
    model.load_weights(str(out / "net.safetensors"))
    model.eval()
    predictions = []
    if examples is not None:
        examples.mkdir(parents=True, exist_ok=False)
    for ident, person in zip(roster, heldout):
        # Batch one target at a time to bound inference memory.
        source = person[src_idx]
        x = mx.array((source - mean) / std)
        per_target = []
        for target in TARGETS:
            requested = np.tile(np.asarray(target, np.float32) / SCALE, (len(sources), 1))
            delta, direction = model(x, mx.array(requested))
            delta = np.asarray(delta)
            if not np.isfinite(np.asarray(direction)).all() or not np.isfinite(delta).all():
                raise ValueError("Nonfinite prediction or source direction")
            if examples is not None and target == (-35, 15):
                # Keep the two extremes of the fixed source set for a visual comparison.
                for j in (0, len(sources) - 1):
                    path = examples / f"{groups[ident][sources[j]]}-to-{groups[ident][target]}.f32"
                    (source[j] + delta[j] * std).astype("<f4").tofile(path)
            per_target.append((source - mean) / std + delta)
        predictions.append(per_target)
    pred = np.asarray(predictions)
    target = (heldout[:, dst_idx] - mean) / std
    return dict(codec=codec, people=roster, targets=TARGETS, sources=sources,
                pooled=metrics(pred, target),
                by_person={str(ident): metrics(pred[i:i+1], target[i:i+1])
                           for i, ident in enumerate(roster)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=("qwen", "ideogram"))
    parser.add_argument("--examples", type=Path,
                        help="New directory for two extreme sources relit to (-35, 15) per person")
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.codec, args.examples), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
