#!/usr/bin/env python3
"""Measure fixed-region lateral shadow motion on saved Yale relighting pairs.

Usage: python3 scripts/qwen_image21_yale_shadow_motion.py manifest.json > results.json

Images are 192x192 grayscale luminance in [0,1]. In the fixed nose window,
Gaussian smoothing (sigma 2) suppresses pixel noise. Each row is centered
before measuring darkness below its mean. The darkness centroid gives a
horizontal location in pixels. Eligibility uses real source and target only:
both must have RMS row contrast >= 0.02 and centroid displacement >= 2 px.
These fixed heuristic thresholds are not fitted to predictions.

The signed displacement is measured from the real source. Placement error
compares the candidate centroid with the target centroid. Low-contrast
candidates have no reliable centroid and receive a full window-width penalty
in the penalized placement error. Contrast ratio and row-profile MAE expose
flat outputs and mismatched shadow structure. Two directional projections
measure how much old darkness disappears and new darkness forms. A value
of one matches the requested change along that direction. Orthogonal errors
can remain. This spatial proxy depends on alignment, facial texture and
lighting gradients. Oracle denotes the decoded target image.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from qwen_image21_evaluate_yale_relight import load_image

BOX = (76, 82, 116, 116)
MIN_CONTRAST = 0.02
MIN_SHIFT = 2.0
METHODS = ("pred", "noop", "oracle")


def describe(image):
    x0, y0, x1, y1 = BOX
    patch = gaussian_filter(image[y0:y1, x0:x1], 2, mode="reflect")
    profile = patch - patch.mean(axis=1, keepdims=True)
    contrast = float(np.sqrt(np.mean(profile ** 2)))
    darkness = np.maximum(-profile, 0).sum(axis=0)
    mass = float(darkness.sum())
    center = float(np.dot(darkness, np.arange(x0, x1)) / mass) if mass > 1e-12 else None
    return profile, contrast, center


def darkness_transfer(source, target, candidate):
    """Project actual onto desired changes of below-row-mean darkness."""
    s, t, c = (np.maximum(-p, 0) for p in (source, target, candidate))
    desired = t - s
    achieved = c - s

    def projection(part):
        energy = float(np.sum(part ** 2))
        return float(np.sum(achieved * part)) / energy if energy > 1e-12 else None

    return projection(np.minimum(desired, 0)), projection(np.maximum(desired, 0))


def measure(source, target, candidate):
    sp, sc, sx = describe(source)
    tp, tc, tx = describe(target)
    cp, cc, cx = describe(candidate)
    eligible = (sc >= MIN_CONTRAST and tc >= MIN_CONTRAST and
                sx is not None and tx is not None and abs(tx - sx) >= MIN_SHIFT)
    reliable = cx is not None and cc >= max(MIN_CONTRAST, 0.25 * tc)
    error = abs(cx - tx) if eligible and reliable else None
    shift = cx - sx if eligible and reliable else None
    lift, cast = darkness_transfer(sp, tp, cp) if eligible else (None, None)
    return {
        "eligible": bool(eligible),
        "old_darkness_removed": lift, "new_darkness_added": cast,
        "candidate_reliable": bool(reliable),
        "source_center_px": sx, "target_center_px": tx, "candidate_center_px": cx,
        "target_shift_px": tx - sx if eligible else None,
        "candidate_shift_px": shift,
        "direction_correct": bool(shift * (tx - sx) > 0) if shift is not None else None,
        "placement_error_px": error,
        "penalized_placement_error_px": (error if reliable else float(BOX[2] - BOX[0])) if eligible else None,
        "contrast_ratio": cc / tc if tc >= MIN_CONTRAST else None,
        "profile_mae": float(np.mean(np.abs(cp - tp))),
    }


def score(row, base):
    images = {k: load_image(base / row[k]) for k in ("source", "target", *METHODS)}
    return {"key": row["key"], "id": row["id"], "az": row["az"], "el": row["el"],
            "metrics": {m: measure(images["source"], images["target"], images[m]) for m in METHODS}}


def summary(rows):
    out = {}
    for method in METHODS:
        ms = [r["metrics"][method] for r in rows]
        stats = {"eligible": sum(m["eligible"] for m in ms),
                 "eligible_unreliable": sum(m["eligible"] and not m["candidate_reliable"] for m in ms)}
        for key in ("direction_correct", "placement_error_px", "penalized_placement_error_px",
                    "contrast_ratio", "profile_mae", "old_darkness_removed", "new_darkness_added"):
            vals = [float(m[key]) for m in ms if m[key] is not None]
            stats[key] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None}
        out[method] = stats
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if not isinstance(manifest, list) or not manifest or len({r["key"] for r in manifest}) != len(manifest):
        parser.error("manifest must be a nonempty array with unique keys")
    rows = [score(r, args.manifest.parent) for r in manifest]
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["id"])].append(row)
    print(json.dumps({"count": len(rows), "box_xyxy": BOX, "min_contrast": MIN_CONTRAST,
                      "min_shift_px": MIN_SHIFT, "pooled": summary(rows),
                      "by_subject": {k: summary(v) for k, v in sorted(groups.items())},
                      "pairs": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
