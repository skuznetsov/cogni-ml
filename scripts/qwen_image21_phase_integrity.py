#!/usr/bin/env python3
"""Audit frozen pendant predictions against matched controls. RGB MAEs use [0, 1].

Usage: SCRIPT ROOT {qwen,ideogram} PREDICTIONS OUTPUT_JSON --arms NAME ...
       [--keys KEY ...]

ROOT contains rows.json, png/MODEL/KEY_{a,b}.png, oracle/KEY_b.png and
masks/KEY_{b,marks}.png. Predictions are PREDICTIONS/KEY_ARM.png. All
requested arms must exist for every selected test key. aligned_a translates
the decoded source by the recorded displacement using nearest edge fill.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from qwen_image21_phase_score import score, read_rgb, expand
    from qwen_image21_phase_detail_audit import stripe
except ModuleNotFoundError:
    from scripts.qwen_image21_phase_score import score, read_rgb, expand
    from scripts.qwen_image21_phase_detail_audit import stripe


def read_rgba(path):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.float64) / 255
    if rgba.shape != (192, 192, 4):
        raise ValueError(f"Expected 192x192 RGBA: {path}")
    return rgba[..., :3], rgba[..., 3]


def aperture(image, pose, threshold=150):
    """Measure the 4-connected non-gold component at the expected opening."""
    x, y = pose["x"] + 23, pose["y"] - 10
    tile = image[y - 8 : y + 9, x - 8 : x + 9] * 255
    if tile.shape != (17, 17, 3):
        raise ValueError("Opening outside frame")
    gold = (tile[..., 1] > threshold) & (tile[..., 0] > 190)
    labels, _ = ndimage.label(~gold)
    label = labels[8, 8]
    component = labels == label if label else np.zeros_like(gold)
    border = bool(
        component[0].any()
        or component[-1].any()
        or component[:, 0].any()
        or component[:, -1].any()
    )
    area = int(component.sum())
    bg = np.median(image[:8] * 255, axis=(0, 1))
    distance = float(np.max(np.abs(tile[8, 8] - bg)))
    passed = bool(label and not border and 3 <= area <= 60 and distance <= 30)
    return component, dict(
        pass_=passed,
        enclosed=bool(label and not border),
        area=area,
        center_bg_linf=distance,
    )


def integrity(source, reference, raw, candidate, object_mask, marks, row, alpha=None):
    """Legacy score plus independent geometry and visibility diagnostics."""
    pose = row["b"]
    legacy = score(
        reference, raw, candidate, object_mask, marks, pose, row["dx"], row["dy"]
    )
    geom = object_mask[..., 2] > 0.5
    x, y = pose["x"] + 23, pose["y"] - 10
    hole = (ndimage.binary_fill_holes(geom) & ~geom)[y - 8 : y + 9, x - 8 : x + 9]
    component, topology = aperture(candidate, pose)
    raw_component, raw_topology = aperture(raw, pose)
    # Match the historical area probe: failed topology has zero measured area.
    measured = component if topology["pass_"] else np.zeros_like(component)
    if not raw_topology["pass_"]:
        raw_component = np.zeros_like(raw_component)

    def iou(a, b):
        union = int((a | b).sum())
        return float((a & b).sum() / union) if union else None

    topology.update(
        true_area=int(hole.sum()),
        measured_area=int(measured.sum()),
        iou=iou(measured, hole),
        raw_iou=iou(raw_component, hole),
    )
    topology["threshold_passes"] = {
        str(t): aperture(candidate, pose, t)[1]["pass_"] for t in (140, 150, 160, 170)
    }
    region = object_mask[..., 2] > 0.01
    old = (
        ndimage.shift(
            object_mask[..., 2], (-row["dy"], -row["dx"]), order=0, mode="constant"
        )
        > 0.01
    )
    static = ~expand(region | old)
    near = static & expand(region | old, 8)
    vacated = old & ~expand(region)

    def masked_mae(a, b, mask):
        return float(np.abs(a - b)[mask].mean()) if mask.any() else None

    delta = np.abs(candidate - source)
    visibility = dict(
        alpha_min=float(alpha.min()) if alpha is not None else None,
        sub240=int((alpha < 240 / 255).sum()) if alpha is not None else None,
        sub200=int((alpha < 200 / 255).sum()) if alpha is not None else None,
        alpha_low=float((alpha < 250 / 255).mean()) if alpha is not None else None,
        background_reference_mae=legacy["unchanged_rgb_mae"],
        background_source_mae=masked_mae(candidate, source, static),
        background_changed=float(np.any(delta[static] > 0, axis=-1).mean())
        if static.any()
        else None,
        background_gt5=float(np.any(delta[static] > 5.001 / 255, axis=-1).mean())
        if static.any()
        else None,
        near_raw_mae=masked_mae(candidate, raw, near),
        vacated_raw_mae=masked_mae(candidate, raw, vacated),
        raw_object_mae=masked_mae(candidate, raw, object_mask[..., 2] > 0.95),
        source_strip_mae=float(
            np.abs(stripe(source, row["a"]) - stripe(candidate, pose)).mean()
        ),
        raw_strip_mae=float(np.abs(stripe(raw, pose) - stripe(candidate, pose)).mean()),
    )
    opaque = bool(alpha.min() >= 240 / 255) if alpha is not None else None
    combined = bool(legacy["passes"]["joint"] and topology["pass_"] and opaque)
    return dict(
        legacy=legacy,
        topology=topology,
        visibility=visibility,
        opaque=opaque,
        combined=combined,
    )


def summarize(cases):
    """Equal-row means, excluding undefined values, and explicit pass counts."""

    def means(records):
        keys = set().union(*(r.keys() for r in records))
        result = {}
        for k in sorted(keys):
            values = [r[k] for r in records if r.get(k) is not None]
            result[k] = dict(
                mean=float(np.mean(values)) if values else None, n=len(values)
            )
        return result

    return dict(
        n=len(cases),
        combined=sum(c["combined"] for c in cases),
        opaque=sum(c["opaque"] is True for c in cases),
        legacy=means(
            [
                {
                    k: v
                    for k, v in c["legacy"].items()
                    if isinstance(v, (float, int)) or v is None
                }
                for c in cases
            ]
        ),
        passes={
            k: sum(c["legacy"]["passes"][k] for c in cases)
            for k in ("detail", "engraving", "joint")
        },
        topology=means(
            [
                {k: v for k, v in c["topology"].items() if k != "threshold_passes"}
                for c in cases
            ]
        ),
        threshold_passes={
            str(t): sum(c["topology"]["threshold_passes"][str(t)] for c in cases)
            for t in (140, 150, 160, 170)
        },
        visibility=means([c["visibility"] for c in cases]),
    )


def run(root, model, predictions, arms, keys=None):
    if model not in ("qwen", "ideogram"):
        raise ValueError("Unknown model")
    if (
        not arms
        or len(set(arms)) != len(arms)
        or any(
            not re.fullmatch(r"[A-Za-z0-9_-]+", a)
            or a in ("decoded_b", "raw_b", "aligned_a")
            for a in arms
        )
    ):
        raise ValueError("Expected distinct safe arm names excluding control names")
    rows = [
        r for r in json.loads((root / "rows.json").read_text()) if r["split"] == "test"
    ]
    by_key = {r["key"]: r for r in rows}
    if not rows or len(by_key) != len(rows):
        raise ValueError("Expected unique test keys")
    if keys is not None:
        if not keys or len(set(keys)) != len(keys) or not set(keys) <= by_key.keys():
            raise ValueError("Expected distinct known test keys")
        rows = [by_key[k] for k in keys]
    cases = {}
    for row in rows:
        key = row["key"]
        if row.get("rotation", 0) or not all(
            type(row[d]) is int and abs(row[d]) < 192 for d in ("dx", "dy")
        ):
            raise ValueError("Expected an integer translation on the test canvas")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Unsafe row key")
        folder = root / "png" / model
        source, source_alpha = read_rgba(folder / f"{key}_a.png")
        reference, ref_alpha = read_rgba(folder / f"{key}_b.png")
        raw, raw_alpha = read_rgba(root / "oracle" / f"{key}_b.png")
        obj = read_rgb(root / "masks" / f"{key}_b.png")
        marks = read_rgb(root / "masks" / f"{key}_marks.png")
        aligned = ndimage.shift(
            source, (row["dy"], row["dx"], 0), order=0, mode="nearest"
        )
        aligned_alpha = ndimage.shift(
            source_alpha, (row["dy"], row["dx"]), order=0, mode="nearest"
        )
        controls = {
            "decoded_b": (reference, ref_alpha),
            "raw_b": (raw, raw_alpha),
            "aligned_a": (aligned, aligned_alpha),
        }
        for arm in arms:
            controls[arm] = read_rgba(predictions / f"{key}_{arm}.png")
        cases[key] = {
            arm: integrity(source, reference, raw, image, obj, marks, row, alpha)
            for arm, (image, alpha) in controls.items()
        }
    pooled = {
        arm: summarize([case[arm] for case in cases.values()])
        for arm in ("decoded_b", "raw_b", "aligned_a", *arms)
    }
    return dict(
        model=model, keys=list(cases), arms=list(arms), pooled=pooled, cases=cases
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=("qwen", "ideogram"))
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--keys", nargs="+")
    args = parser.parse_args()
    result = run(args.root, args.model, args.predictions, args.arms, args.keys)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
