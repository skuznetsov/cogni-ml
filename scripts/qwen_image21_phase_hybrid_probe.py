"""Matched ablation of transported features and source-phase localization."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_feature_teacher import moves
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_hybrid import solve, repeat_weights, validate_seed
from qwen_image21_phase_refine import aligned, support


def footprint(reference, dx, dy):
    """Allocate each window's weight uniformly to its 12 contributing samples."""
    target = aligned(reference, reference, dx, dy)[0]
    wx, wy = repeat_weights(target)
    result = np.zeros(reference.shape[1:3], dtype="d")
    overlap = result[
        max(-dy, 0) : result.shape[0] - max(dy, 0),
        max(-dx, 0) : result.shape[1] - max(dx, 0),
    ]
    for axis, band in enumerate((wx, wy)):
        view = overlap.T if axis else overlap
        w = np.asarray(band[0], dtype="d")
        for i in range(12):
            view[:, i : i + w.shape[1]] += w / 12
    return result


def run(root, codec, weights, dest, lr):
    """Zero both sides of the projected loss. Keep every other term unchanged."""
    rows = moves(json.loads((root / "rows.json").read_text()))
    decode = decoder_for(codec, weights)
    dest.mkdir(parents=True, exist_ok=False)
    for row in rows:
        key, dx, dy = row["key"], row["dx"], row["dy"]
        if (dx or dy) % (16 if codec == "qwen" else 8) == 0:
            continue
        s = read_z(root / "z" / codec / f"{key}_a.f32", CHANNELS[codec])
        gated, seed = [
            read_z(root / "out" / codec / f"{key}_{arm}.f32", CHANNELS[codec])
            for arm in ("gated", "refined")
        ]
        source = mx.array(s[None])
        rgb, act = decode(source, return_features=True)
        ref = mx.clip(rgb[..., :3], 0, 1)
        mask = support(ref, dx, dy)
        active = np.asarray(mask)[0, ..., 0]
        validate_seed(s, gated, seed, active)
        proj = mx.zeros((act.shape[-1], 32))
        _, _, final, _, _ = solve(
            decode,
            source,
            mx.array(seed[None]),
            ref,
            act @ proj,
            proj,
            mask,
            dx,
            dy,
            hybrid=True,
            lr=lr,
        )
        z = np.asarray(final[0], dtype="<f4")
        validate_seed(s, gated, z, active)
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite ablation")
        z.tofile(dest / f"{key}_without_field.f32")
        np.save(dest / f"{key}_footprint.npy", footprint(ref, dx, dy))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--lr", type=float, required=True)
    args = p.parse_args()
    run(args.root, args.codec, args.weights, args.dest, args.lr)
