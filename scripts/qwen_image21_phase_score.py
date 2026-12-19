#!/usr/bin/env python3
"""Score held-out rigid pendant scenes against decoded B and raw B."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

try:
    from qwen_image21_marked_score import (
        COLORS,
        average,
        centroid,
        engraving_gain,
        expand,
        mae,
        read_rgb,
    )
except ModuleNotFoundError:
    from scripts.qwen_image21_marked_score import (
        COLORS,
        average,
        centroid,
        engraving_gain,
        expand,
        mae,
        read_rgb,
    )

THRESHOLDS = dict(
    rgb_mae=0.08,
    mark_error_px=3.0,
    color_iou=0.55,
    engraving_gain_min=0.5,
    engraving_gain_max=1.5,
    engraving_mae=0.08,
    min_component_px=6,
)


def color_components(image, channel):
    """Segment the entire frame without target geometry."""
    primary = image[..., channel]
    other = np.max(np.delete(image, channel, axis=2), axis=2)
    mask = (primary > 0.45) & (primary - other > 0.32) & (primary > 1.65 * other)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= THRESHOLDS["min_component_px"]
    keep[0] = False
    return [labels == i for i in np.flatnonzero(keep)]


def score(reference, raw, candidate, object_mask, marks, pose, dx, dy):
    per_color = {}
    hits = extras = 0
    errors = []
    for i, color in enumerate(COLORS):
        components = color_components(candidate, i)
        raw_components = color_components(raw, i)
        observed = np.logical_or.reduce(components) if components else np.zeros(marks.shape[:2], bool)
        expected = (
            np.logical_or.reduce(raw_components) if raw_components else np.zeros(marks.shape[:2], bool)
        )
        union = int((observed | expected).sum())
        iou = float((observed & expected).sum() / union) if union else None
        target = centroid(marks[..., i] > 0.5)
        distances = (
            [float(np.linalg.norm(centroid(c) - target)) for c in components]
            if target is not None
            else []
        )
        error = min(distances) if distances else None
        matched = error is not None and error <= THRESHOLDS["mark_error_px"]
        hits += int(matched)
        extras += len(components) - int(matched)
        if matched:
            errors.append(error)
        per_color[color] = dict(
            error_px=error, matched=bool(matched), detected_count=len(components), iou=iou
        )
    mark = dict(
        recall=hits / 3,
        spurious_count=extras,
        max_error_px=max(errors) if errors else None,
        per_color=per_color,
    )
    obj = object_mask[..., 2] > 0.95
    mark_mask = marks.max(axis=2) > 0.5
    old = ndimage.shift(object_mask[..., 2], (-dy, -dx), order=0, mode="constant") > 0.01
    unchanged = ~expand((object_mask[..., 2] > 0.01) | old)
    errors = dict(
        frame_rgb_mae=float(np.abs(candidate - reference).mean()),
        object_rgb_mae=mae(candidate, reference, obj),
        marks_rgb_mae=mae(candidate, reference, mark_mask),
        unchanged_rgb_mae=mae(candidate, reference, unchanged),
    )
    x, y = pose["x"], pose["y"]
    if not (21 <= x < 192 and 13 <= y <= 179):
        raise ValueError("Engraving strip outside frame")
    stripe = np.zeros(marks.shape[:2], bool)
    stripe[y - 13 : y + 13, x - 21 : x - 19] = True
    gain = engraving_gain(candidate, raw, pose)
    stripe_mae = mae(candidate, reference, stripe)
    detail = (
        hits == 3
        and extras == 0
        and all(v["iou"] is not None and v["iou"] >= THRESHOLDS["color_iou"] for v in per_color.values())
        and all(
            errors[k] is not None and errors[k] <= THRESHOLDS["rgb_mae"]
            for k in ("object_rgb_mae", "marks_rgb_mae")
        )
    )
    engraving = (
        gain is not None
        and THRESHOLDS["engraving_gain_min"] <= gain <= THRESHOLDS["engraving_gain_max"]
        and stripe_mae <= THRESHOLDS["engraving_mae"]
    )
    return dict(
        **errors,
        marks=mark,
        engraving_gain=gain,
        engraving_mae=stripe_mae,
        passes=dict(detail=bool(detail), engraving=bool(engraving), joint=bool(detail and engraving)),
    )


def summarize(scores):
    metrics = (
        "frame_rgb_mae",
        "object_rgb_mae",
        "marks_rgb_mae",
        "unchanged_rgb_mae",
        "engraving_gain",
        "engraving_mae",
    )
    return dict(
        n=len(scores),
        **{k: average(s[k] for s in scores) for k in metrics},
        marks={
            k: average(s["marks"][k] for s in scores)
            for k in ("recall", "spurious_count", "max_error_px")
        },
        per_color={
            c: {
                k: average(s["marks"]["per_color"][c][k] for s in scores)
                for k in ("iou", "error_px", "detected_count")
            }
            for c in COLORS
        },
        passes={k: sum(s["passes"][k] for s in scores) for k in ("detail", "engraving", "joint")},
    )


def run(root, codec, methods):
    methods = list(dict.fromkeys(["b", *methods]))
    rows = [r for r in json.loads((root / "rows.json").read_text()) if r["split"] == "test"]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique test keys")
    cases = {}
    for row in rows:
        key = row["key"]
        png = root / "png" / codec
        reference = read_rgb(png / f"{key}_b.png")
        raw = read_rgb(root / "oracle" / f"{key}_b.png")
        obj = read_rgb(root / "masks" / f"{key}_b.png")
        marks = read_rgb(root / "masks" / f"{key}_marks.png")
        cases[key] = {}
        for method in methods:
            suffix = "a" if method == "stale" else method
            candidate = reference if method == "b" else read_rgb(png / f"{key}_{suffix}.png")
            cases[key][method] = score(
                reference, raw, candidate, obj, marks, row["b"], row["dx"], row["dy"]
            )
    pooled = {m: summarize([c[m] for c in cases.values()]) for m in methods}
    groups = {
        g: {m: summarize([cases[r["key"]][m] for r in rows if r["group"] == g]) for m in methods}
        for g in sorted({r["group"] for r in rows})
    }
    return dict(
        codec=codec, split="test", thresholds=THRESHOLDS, pooled=pooled, groups=groups, cases=cases
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=("qwen", "ideogram"))
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.codec, args.methods), allow_nan=False))


if __name__ == "__main__":
    main()
