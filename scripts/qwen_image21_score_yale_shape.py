#!/usr/bin/env python3
"""Supplemental fixed-region shape and eye-peak probes for Yale relighting.

Usage: python3 scripts/qwen_image21_score_yale_shape.py runs/qwen/manifest.json > /tmp/qwen-shape.json
       python3 scripts/qwen_image21_score_yale_shape.py --self-test

Reads images only. Paths resolve against the manifest directory. Uses the
manifest's source/target/pred/mean/noop/oracle fields. In this lab noop must
point to the source VAE decode and oracle to the target VAE decode. All images
must be 192x192, including 12-pixel horizontal padding on both sides.

Nose shape is the residual after independently fitting and subtracting an
unweighted affine intensity plane over a fixed nose crop. Shape MAE and
finite-difference gradient MAE compare these residuals to the real target.
Signed transfer projects the residual change from decoded noop onto the real
target residual change from decoded noop. One indicates aligned change of the
target magnitude, zero indicates no aligned change. Orthogonal errors can
remain. Plane removal rejects planar shading but also removes genuine low
frequency nose shadows. Edges include texture and alignment error.

Eye peaks are positive differences of Gaussian-smoothed luminance at sigma
1 and 3 pixels, local maxima above 0.06 on [0,1] luminance. Only the strongest
unambiguous real-target peak in each fixed eye window is scored. A second
peak at least 85% as strong makes that eye ambiguous and excludes it.
A hit requires a candidate within 3 pixels of the target peak. Multiple
candidate peaks can inflate hits, so report unmatched peaks and a stricter
check using only the strongest predicted peak.
These peaks can be reflections, skin, noise or codec artifacts. The detector
cannot establish that a peak is a physical catchlight. Thresholds are fixed
heuristics and must not be tuned on held-out results. Subject and pooled
summaries are descriptive, with correlated pairs and no significance claim.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, label

from qwen_image21_evaluate_yale_relight import REGIONS, load_image

NOSE = REGIONS["nose"]
EYES = (REGIONS["left_eye"], REGIONS["right_eye"])
THRESHOLD = 0.06
RADIUS = 3


def crop(im, box):
    x0, y0, x1, y1 = box
    return im[y0:y1, x0:x1]


_y, _x = np.mgrid[-1:1:complex(NOSE[3] - NOSE[1]), -1:1:complex(NOSE[2] - NOSE[0])]
_plane = np.stack([np.ones_like(_x), _x, _y], axis=-1).reshape(-1, 3)
_fit = np.linalg.pinv(_plane)


def residual(im):
    a = crop(im, NOSE)
    return a - (_plane @ (_fit @ a.ravel())).reshape(a.shape)


def gradient_error(a, b):
    return float((np.mean(np.abs(np.diff(a, axis=0) - np.diff(b, axis=0))) +
                  np.mean(np.abs(np.diff(a, axis=1) - np.diff(b, axis=1)))) / 2)


def peaks(im):
    high = gaussian_filter(im, 1) - gaussian_filter(im, 3)
    eyes = []
    for box in EYES:
        patch = crop(high, box)
        mask = (patch >= THRESHOLD) & (patch == maximum_filter(patch, size=5))
        # Ignore window boundary maxima whose neighborhood extends outside.
        mask[:2] = mask[-2:] = False
        mask[:, :2] = mask[:, -2:] = False
        components, n = label(mask)
        candidates = []
        for i in range(1, n + 1):
            yy, xx = np.where(components == i)
            j = int(np.argmax(patch[yy, xx]))
            candidates.append((int(xx[j] + box[0]), int(yy[j] + box[1]), float(patch[yy[j], xx[j]])))
        eyes.append(sorted(candidates, key=lambda p: -p[2]))
    return eyes


def score(row, base):
    names = ("pred", "mean", "noop", "oracle")
    images = {name: load_image(base / row[name]) for name in (*names, "target")}
    target = images["target"]
    t = residual(target)
    b = residual(images["noop"])
    delta = t - b
    denom = float(np.sum(delta * delta))
    target_peaks = peaks(target)
    metrics = {}
    for name in names:
        im = images[name]
        r = residual(im)
        m = {
            "nose_shape_mae": float(np.mean(np.abs(r - t))),
            "nose_edge_mae": gradient_error(r, t),
            "nose_signed_transfer": float(np.sum((r - b) * delta) / denom) if denom > 1e-12 else None,
        }
        pp = peaks(im)
        eligible = hits = top1 = unmatched = 0
        for truth, pred in zip(target_peaks, pp):
            if not truth or (len(truth) > 1 and truth[1][2] >= .85 * truth[0][2]):
                continue
            eligible += 1
            x, y, _ = truth[0]
            near = [(px - x)**2 + (py - y)**2 <= RADIUS**2 for px, py, _ in pred]
            hits += int(any(near))
            top1 += int(bool(near) and near[0])
            # At most one prediction can be matched to the selected target.
            unmatched += len(pred) - int(any(near))
        m.update(eye_eligible=eligible, eye_hits=hits, eye_top1_hits=top1, eye_unmatched=unmatched)
        metrics[name] = m
    return {"key": row["key"], "id": row["id"], "az": row["az"], "el": row["el"],
            "target_peak_counts": [len(p) for p in target_peaks], "metrics": metrics}


def summary(rows):
    result = {}
    for name in ("pred", "mean", "noop", "oracle"):
        vals = [r["metrics"][name] for r in rows]
        d = {}
        for metric in ("nose_shape_mae", "nose_edge_mae", "nose_signed_transfer"):
            v = [x[metric] for x in vals if x[metric] is not None]
            d[metric] = {"n": len(v), "mean": float(np.mean(v)) if v else None}
        for metric in ("eye_eligible", "eye_hits", "eye_top1_hits", "eye_unmatched"):
            d[metric] = sum(v[metric] for v in vals)
        d["eye_hit_rate"] = d["eye_hits"] / d["eye_eligible"] if d["eye_eligible"] else None
        result[name] = d
    paired = {}
    for baseline in ("noop", "mean", "oracle"):
        paired[baseline] = {}
        for metric in ("nose_shape_mae", "nose_edge_mae"):
            gains = [r["metrics"][baseline][metric] - r["metrics"]["pred"][metric] for r in rows]
            paired[baseline][metric] = {
                "n": len(gains), "mean_baseline_minus_pred": float(np.mean(gains)),
                "pred_better": sum(g > 0 for g in gains),
            }
    result["paired"] = paired
    return result


def self_test():
    y, x = np.mgrid[0:192, 0:192]
    plane = .3 + x * .001 + y * .0005
    assert np.max(np.abs(residual(plane))) < 1e-12
    shadow = plane + .2 * (x > 95)
    assert np.mean(np.abs(residual(shadow))) > .01
    assert gradient_error(residual(shadow), residual(plane)) > 0
    spot = np.full((192, 192), .3)
    spot[48, 48] = 1
    p = peaks(spot)[0]
    assert p and p[0][:2] == (48, 48)
    assert not peaks(np.full((192, 192), .3))[0]
    spot[48, 63] = .8
    p = peaks(spot)[0]
    assert len(p) == 2 and p[0][:2] == (48, 48) and p[0][2] > p[1][2]
    print("shape and peak self-tests passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.manifest is None:
        parser.error("manifest required")
    manifest = json.loads(args.manifest.read_text())
    if not manifest or len({r["key"] for r in manifest}) != len(manifest):
        parser.error("Expected a nonempty set of unique keys")
    rows = [score(row, args.manifest.parent) for row in manifest]
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["id"])].append(row)
    print(json.dumps({"count": len(rows), "nose_xyxy": NOSE, "eyes_xyxy": EYES,
                      "pooled": summary(rows),
                      "by_subject": {k: {"count": len(v), "summary": summary(v)}
                                     for k, v in sorted(groups.items())},
                      "pairs": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
