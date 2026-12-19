#!/usr/bin/env python3
"""Evaluate known-geometry marked scenes. Usage: SCRIPT ROOT {qwen,ideogram}

RGB errors use [0,1]. Controls b and a are the decoded target and stale input.
Thresholds below are fixed before evaluation. Scores are descriptive per frame.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

LUMA = np.array([0.2126, 0.7152, 0.0722])
COLORS = ("red", "green", "blue")
METHODS = ("b", "a", "shift", "geometry", "residual", "context")
THRESHOLDS = dict(rgb_mae=0.08, mark_error_px=3.0, old_residual_ratio=0.25,
                  shadow_iou=0.55, shadow_strength_min=0.65,
                  shadow_strength_max=1.35, min_shadow_mass=30,
                  min_reference_loss=0.015, min_mark_mass=12)


def read_rgb(path):
    with Image.open(path) as image:
        a = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    if a.shape != (192, 192, 3):
        raise ValueError(f"Expected 192x192 RGB: {path}")
    return a


def expand(mask, radius=2):
    return ndimage.binary_dilation(mask, iterations=radius)


def centroid(mask):
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean()]) if len(x) else None


def mae(a, b, mask):
    return float(np.abs(a - b)[mask].mean()) if mask.any() else None


def detect_marks(candidate, allowed):
    """Blind full-frame color segmentation and connected components."""
    detections = {}
    for i, name in enumerate(COLORS):
        primary = candidate[..., i]
        other = np.max(np.delete(candidate, i, axis=2), axis=2)
        color = allowed & (primary > 0.45) & (primary - other > 0.32) & (primary > 1.65 * other)
        labels, n = ndimage.label(color, structure=np.ones((3, 3)))
        detections[name] = []
        for label in range(1, n + 1):
            component = labels == label
            if component.sum() >= 6:
                detections[name].append(centroid(component))
    return detections


def mark_score(candidate, marks, allowed):
    detections = detect_marks(candidate, allowed)
    per_color = {}
    errors = []
    spurious = 0
    hits = 0
    eligible_count = 0
    detected_count = 0
    for i, name in enumerate(COLORS):
        target_mask = marks[..., i] > 0.5
        visible = target_mask & allowed
        mass = int(target_mask.sum())
        eligible = mass >= THRESHOLDS["min_mark_mass"] and visible.sum() >= 0.8 * mass
        points = detections[name]
        if not eligible:
            per_color[name] = dict(eligible=False, detected_count=len(points), error_px=None)
            continue
        eligible_count += 1
        detected_count += len(points)
        target = centroid(visible)
        distances = [float(np.linalg.norm(p - target)) for p in points]
        error = min(distances) if distances else None
        matched = error is not None and error <= THRESHOLDS["mark_error_px"]
        hits += int(matched)
        spurious += len(points) - int(matched)
        if matched:
            errors.append(error)
        per_color[name] = dict(eligible=True, detected_count=len(points),
                               error_px=error, matched=matched)
    return dict(recall=hits / eligible_count if eligible_count else None,
                eligible_count=eligible_count, detected_count=detected_count,
                spurious_count=spurious, max_error_px=max(errors) if errors else None,
                per_color=per_color)


def receiver_score(clear, reference, candidate, shadow, receiver):
    mask = shadow * receiver
    mass = float(mask.sum())
    core = (mask > 0.5)
    ref_loss = (clear - reference) @ LUMA
    loss = (clear - candidate) @ LUMA
    strength = float(ref_loss[core].mean()) if core.any() else 0.0
    eligible = mass >= THRESHOLDS["min_shadow_mass"] and strength >= THRESHOLDS["min_reference_loss"]
    result = dict(eligible=bool(eligible), mass_px=mass, reference_luma_loss=strength,
                  soft_iou=None, strength_ratio=None)
    if not eligible:
        return result
    # Compare attenuation footprints over the entire receiver, including old shadow.
    peak = float(np.percentile(ref_loss[core], 95))
    if peak <= 0:
        result["eligible"] = False
        return result
    expected = np.clip(ref_loss / peak, 0, 1) * receiver
    observed = np.clip(loss / peak, 0, 1) * receiver
    union = np.maximum(expected, observed).sum()
    result.update(soft_iou=float(np.minimum(expected, observed).sum() / union) if union else None,
                  strength_ratio=float(loss[core].mean() / strength))
    return result


def score(a, b, clear, candidate, mask_a, mask_b, marks, fixed):
    y, x = np.indices(a.shape[:2])
    interior = (x >= 2) & (x < 190) & (y >= 2) & (y < 190)
    occluder = fixed[..., 0] > 0.01
    allowed = interior & ~expand(occluder)
    obj_a, obj_b = mask_a[..., 2] > 0.01, mask_b[..., 2] > 0.01
    object_core = (mask_b[..., 2] > 0.95) & allowed
    fixed_core = (fixed[..., 0] > 0.95) & interior
    mark_core = (marks.max(axis=2) > 0.5) & allowed
    exposed = (mask_a[..., 2] > 0.95) & ~expand(obj_b) & allowed
    shadow_a = np.maximum(mask_a[..., 0], mask_a[..., 1])
    shadow_b = np.maximum(mask_b[..., 0], mask_b[..., 1])
    unchanged = allowed & ~expand(obj_a | obj_b | (shadow_a > 0.01) | (shadow_b > 0.01))
    # Exclude object boundaries and target shadow from old-only clearance.
    old = (shadow_a > 0.5) & (shadow_b <= 0.01) & ~expand(obj_a | obj_b) & allowed
    old_ref_loss = np.maximum((clear - a) @ LUMA, 0)
    old_loss = np.maximum((clear - candidate) @ LUMA, 0)
    denom = float(old_ref_loss[old].sum())
    old_score = dict(mass_px=int(old.sum()), residual_ratio=float(old_loss[old].sum() / denom)
                     if denom > 0.01 else None, rgb_mae=mae(candidate, b, old))
    # Erode the slab boundary and all object/occluder boundaries.
    slab = fixed[..., 1] > 0.5
    safe_slab = ndimage.binary_erosion(slab, iterations=2)
    safe_table = ndimage.binary_erosion(~slab, iterations=2)
    receiver_base = allowed & ~expand(obj_b)
    receivers = {
        "slab": receiver_score(clear, b, candidate, mask_b[..., 0], receiver_base & safe_slab),
        "table": receiver_score(clear, b, candidate, mask_b[..., 1], receiver_base & safe_table),
    }
    mark = mark_score(candidate, marks, allowed)
    errors = dict(object_rgb_mae=mae(candidate, b, object_core),
                  marks_rgb_mae=mae(candidate, b, mark_core),
                  fixed_rgb_mae=mae(candidate, b, fixed_core),
                  unchanged_rgb_mae=mae(candidate, b, unchanged),
                  exposed_rgb_mae=mae(candidate, b, exposed))
    detail = (mark["eligible_count"] == 3 and mark["recall"] == 1 and mark["spurious_count"] == 0
              and mark["max_error_px"] is not None
              and mark["max_error_px"] <= THRESHOLDS["mark_error_px"]
              and all(v is not None and v <= THRESHOLDS["rgb_mae"] for v in errors.values()))
    old_pass = (old_score["residual_ratio"] is not None
                and old_score["residual_ratio"] <= THRESHOLDS["old_residual_ratio"]
                and old_score["rgb_mae"] is not None
                and old_score["rgb_mae"] <= THRESHOLDS["rgb_mae"])
    new_pass = all(s["eligible"] and s["soft_iou"] >= THRESHOLDS["shadow_iou"]
                   and THRESHOLDS["shadow_strength_min"] <= s["strength_ratio"]
                   <= THRESHOLDS["shadow_strength_max"] for s in receivers.values())
    return dict(frame_rgb_mae=float(np.abs(candidate - b).mean()), **errors, marks=mark,
                old_shadow=old_score, receivers=receivers,
                passes=dict(detail=bool(detail), old_shadow=bool(old_pass),
                            new_shadow=bool(new_pass), all=bool(detail and old_pass and new_pass)))


def engraving_gain(candidate, raw, pose):
    """Post-hoc contrast of the 2-pixel engraving against the raw fixture.

    Center each column to suppress brightness offsets. This signed diagnostic
    is deliberately outside the original pass criteria.
    """
    x, y = pose["x"], pose["y"]

    def stripe(image):
        values = image[y-13:y+13, x-21:x-19] @ LUMA
        if values.shape != (26, 2):
            raise ValueError("Engraving strip outside frame")
        return values - values.mean(axis=0)

    reference = stripe(raw)
    energy = np.square(reference).sum()
    if energy < 1e-8:
        return None
    return float((stripe(candidate) * reference).sum() / energy)


def average(values):
    values = [float(v) for v in values if v is not None]
    return dict(n=len(values), mean=float(np.mean(values)) if values else None)


def run(root, codec):
    rows = [r for r in json.loads((root / "rows.json").read_text()) if r["split"] == "test"]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique test keys")
    png, masks = root / "png" / codec, root / "masks"
    cases = {}
    for row in rows:
        key = row["key"]
        images = {name: read_rgb(png / f"{key}_{name}.png")
                  for name in (*METHODS, "clear")}
        ma, mb, marks, fixed = [read_rgb(masks / f"{key}_{suffix}.png")
                                for suffix in ("a", "b", "marks", "fixed")]
        raw = read_rgb(root / "oracle" / f"{key}_b.png")
        cases[key] = {method: score(images["a"], images["b"], images["clear"], images[method],
                                    ma, mb, marks, fixed) for method in METHODS}
        for method in METHODS:
            cases[key][method]["engraving_gain"] = engraving_gain(images[method], raw, row["b"])
    pooled = {}
    for method in METHODS:
        scores = [case[method] for case in cases.values()]
        pooled[method] = {
            **{k: average(s[k] for s in scores) for k in
               ("frame_rgb_mae", "object_rgb_mae", "marks_rgb_mae", "fixed_rgb_mae",
                "unchanged_rgb_mae", "exposed_rgb_mae")},
            "engraving_gain": average(s["engraving_gain"] for s in scores),
            "marks": {k: average(s["marks"][k] for s in scores)
                      for k in ("recall", "detected_count", "spurious_count", "max_error_px")},
            "old_shadow": {k: average(s["old_shadow"][k] for s in scores)
                           for k in ("mass_px", "residual_ratio", "rgb_mae")},
            "receivers": {name: {
                "eligible": sum(s["receivers"][name]["eligible"] for s in scores),
                **{k: average(s["receivers"][name][k] for s in scores)
                   for k in ("mass_px", "soft_iou", "strength_ratio", "reference_luma_loss")}}
                for name in ("slab", "table")},
            "passes": {k: sum(s["passes"][k] for s in scores)
                       for k in ("detail", "old_shadow", "new_shadow", "all")}}
    return dict(codec=codec, split="test", thresholds=THRESHOLDS, pooled=pooled, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=("qwen", "ideogram"))
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.codec), allow_nan=False))


if __name__ == "__main__":
    main()
