#!/usr/bin/env python3
"""Score decoded cast-shadow responses. Usage: SCRIPT ROOT {qwen,ideogram}

Gate (both poses): centroid error <= 10 px, displacement error <= 12 px
and positive displacement dot product, core contrast 0.4–1.6 times lit,
old-only darkness <= max(0.35 times other-pose lit darkness, 0.025),
new-only darkness >= 0.4 times lit new-only darkness, and outside RGB MAE
<= 0.035. Intensities are normalized to [0,1]. A reliable centroid requires
at least 0.25 times lit signal mass and 0.4 times lit core contrast.
Core masks use shadow >= 0.65 and the opposite pose <= 0.05. The clear
region excludes both shadows (> 0.05). Reference centers use raw mask
fractions. Centroid weights retain positive darkness above 15% of the
95th percentile of lit core darkness. Coverage IoU uses darkness normalized
by that same percentile. Missing or unusable reference signals fail the gate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

LUMA = np.array([0.2126, 0.7152, 0.0722])
METHODS = ("lit", "pred", "local", "swap")


def read_image(path, mask=False):
    with Image.open(path) as image:
        return np.asarray(image.convert("L" if mask else "RGB"), dtype=float) / 255


def mean_at(values, region):
    return float(values[region].mean()) if np.any(region) else None


def centroid(weights):
    mass = float(weights.sum())
    if mass <= 0:
        return None
    y, x = np.indices(weights.shape)
    return np.array([(weights * x).sum() / mass, (weights * y).sum() / mass])


def distance(a, b):
    return None if a is None or b is None else float(np.linalg.norm(a - b))


def darkness(clean, candidate):
    return (clean - candidate) @ LUMA


def pose_score(clean, candidate, lit, receiver, shadow, other, other_lit_darkness):
    own = receiver & (shadow >= 0.65) & (other <= 0.05)
    old = receiver & (other >= 0.65) & (shadow <= 0.05)
    clear = receiver & (shadow <= 0.05) & (other <= 0.05)
    d = darkness(clean, candidate)
    ld = darkness(clean, lit)
    core_lit, clear_lit = mean_at(ld, own), mean_at(ld, clear)
    core, clear_d = mean_at(d, own), mean_at(d, clear)
    contrast = None if core is None or clear_d is None else core - clear_d
    lit_contrast = None if core_lit is None or clear_lit is None else core_lit - clear_lit
    peak = float(np.percentile(ld[own], 95)) if own.any() else 0.0
    reference = centroid(shadow * receiver)
    threshold = max(0.0, 0.15 * peak)
    weights = np.where(receiver & (d > threshold), np.maximum(d, 0), 0)
    lit_weights = np.where(receiver & (ld > threshold), np.maximum(ld, 0), 0)
    mass, lit_mass = float(weights.sum()), float(lit_weights.sum())
    valid = (peak > 0 and lit_contrast is not None and lit_contrast > 0
             and lit_mass > 0 and contrast is not None
             and mass >= 0.25 * lit_mass and contrast >= 0.4 * lit_contrast)
    center = centroid(weights) if valid else None
    old_d, old_lit = mean_at(d, old), mean_at(other_lit_darkness, old)
    ratio = contrast / lit_contrast if lit_contrast and contrast is not None else None
    outside = mean_at(np.abs(clean - candidate).mean(axis=-1), clear)
    coverage = np.clip(d / peak, 0, 1) * receiver if peak > 0 else np.zeros_like(d)
    target = shadow * receiver
    union = float(np.maximum(coverage, target).sum())
    iou = float(np.minimum(coverage, target).sum() / union) if union else None
    new_ok = core is not None and core_lit is not None and core_lit > 0 and core >= 0.4 * core_lit
    old_ok = old_d is not None and old_lit is not None and old_d <= max(0.35 * old_lit, 0.025)
    checks = {
        "reliable": bool(valid),
        "center": center is not None and distance(center, reference) is not None and distance(center, reference) <= 10,
        "strength": ratio is not None and 0.4 <= ratio <= 1.6,
        "old_clears": bool(old_ok),
        "new_present": bool(new_ok),
        "outside": outside is not None and outside <= 0.035,
    }
    return {
        "center": center.tolist() if center is not None else None,
        "reference_center": reference.tolist() if reference is not None else None,
        "center_error_px": distance(center, reference),
        "core_contrast": contrast, "lit_core_contrast": lit_contrast,
        "strength_ratio": ratio, "new_core_darkness": core,
        "lit_new_core_darkness": core_lit, "old_core_darkness": old_d,
        "lit_old_core_darkness": old_lit, "outside_rgb_mae": outside,
        "soft_iou": iou, "signal_mass": mass, "lit_signal_mass": lit_mass,
        "checks": checks,
    }


def score_pair(poses, method):
    results = {}
    for pos, other in (("a", "b"), ("b", "a")):
        p = poses[pos]
        q = poses[other]
        results[pos] = pose_score(p["clean"], p[method], p["lit"], p["receiver"],
                                  p["shadow"], q["shadow"], darkness(q["clean"], q["lit"]))
    a, b = results["a"], results["b"]
    pred = None if a["center"] is None or b["center"] is None else np.array(b["center"]) - a["center"]
    ref = None if a["reference_center"] is None or b["reference_center"] is None else np.array(b["reference_center"]) - a["reference_center"]
    error = distance(pred, ref)
    dot = float(pred @ ref) if pred is not None and ref is not None else None
    checks = {"displacement": error is not None and error <= 12,
              "direction": dot is not None and dot > 0}
    passed = all(checks.values()) and all(all(p["checks"].values()) for p in results.values())
    return {"pass": passed, "checks": checks, "displacement_error_px": error,
            "direction_dot": dot, "poses": results}


def summarize(pairs):
    values = list(pairs.values())
    poses = [p for pair in values for p in pair["poses"].values()]

    def average(items):
        usable = [x for x in items if x is not None]
        return {"mean": float(np.mean(usable)) if usable else None, "n": len(usable)}

    return {"pairs": len(values), "passed": sum(p["pass"] for p in values),
            "displacement_error_px": average(p["displacement_error_px"] for p in values),
            **{key: average(p[key] for p in poses) for key in
               ("center_error_px", "strength_ratio", "outside_rgb_mae", "soft_iou")}}


def run(root, codec):
    rows = json.loads((root / "rows.json").read_text())
    groups = {}
    for row in rows:
        if row["split"] != "test":
            continue
        pair, pos = str(row["pair"]), row["pos"]
        group = groups.setdefault(pair, {})
        if pos not in ("a", "b") or pos in group:
            raise ValueError(f"Invalid or duplicate pose in pair {pair}")
        key = row["key"]
        png = root / "runs" / codec / "png"
        p = {name: read_image(png / f"{key}_{name}.png") for name in ("clean", *METHODS)}
        p.update({name: read_image(root / "masks" / f"{key}_{name}.png", mask=True)
                  for name in ("receiver", "shadow")})
        p["receiver"] = p["receiver"] > 0.5
        group[pos] = p
    if not groups:
        raise ValueError("No test pairs")
    results = {}
    for method in METHODS:
        pairs = {}
        for pair, poses in sorted(groups.items()):
            if set(poses) != {"a", "b"}:
                raise ValueError(f"Incomplete pair {pair}")
            pairs[pair] = score_pair(poses, method)
        results[method] = {"pooled": summarize(pairs), "pairs": pairs}
    return {"codec": codec, "split": "test", "methods": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=("qwen", "ideogram"))
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.codec), allow_nan=False))


if __name__ == "__main__":
    main()
