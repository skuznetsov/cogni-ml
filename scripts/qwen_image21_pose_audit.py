#!/usr/bin/env python3
"""Independent post-decode audit of rigid pose predictions on native 192px PNGs.

Usage: SCRIPT ROOT RAW NATIVE OUT.json --arms direct ...
ROOT holds rows.json, RAW holds oracle and masks, NATIVE holds decoded PNGs.
All metrics are computed after inference. RGB errors are in [0,1].
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from qwen_image21_phase_score import color_components, THRESHOLDS
    from qwen_image21_phase_detail_audit import LUMA, measure
    from qwen_image21_marked_score import centroid, expand, engraving_gain
except ModuleNotFoundError:
    from scripts.qwen_image21_phase_score import color_components, THRESHOLDS
    from scripts.qwen_image21_phase_detail_audit import LUMA, measure
    from scripts.qwen_image21_marked_score import centroid, expand, engraving_gain

SIDE = 192
COLORS = ("red", "green", "blue")
# The pose-pair generator uses a four-pixel period in object coordinates.
U = np.arange(-13, 13)
BASIS = np.stack(
    [np.ones_like(U), U, np.cos(np.pi * U / 2), np.sin(np.pi * U / 2)], axis=1
)
CARRIER = np.linalg.pinv(BASIS)[-2:]


def read(path):
    with Image.open(path) as image:
        a = np.asarray(image.convert("RGBA"), dtype=np.float64) / 255
    if a.shape != (SIDE, SIDE, 4):
        raise ValueError(f"Expected 192px PNG: {path}")
    return a[..., :3], a[..., 3]


def validate(row):
    if row.get("rotation") not in (0, 90) or row.get("split") != "test":
        raise ValueError("Expected test translation or clockwise rotation")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", row["key"]) or not re.fullmatch(
        r"[A-Za-z0-9_-]+", row["source"]
    ):
        raise ValueError("Unsafe key or source")
    for name in ("a", "b"):
        p = row[name]
        if any(type(p.get(k)) is not int for k in ("x", "y", "z")):
            raise ValueError("Invalid pose")
    if any(type(row.get(k)) is not int for k in ("dx", "dy")) or (
        row["dx"],
        row["dy"],
    ) != (row["b"]["x"] - row["a"]["x"], row["b"]["y"] - row["a"]["y"]):
        raise ValueError("Displacement does not match poses")
    coordinates(row)
    return row


def coordinates(row):
    """B pixel indices in the unrotated source-local frame [-35,35) x [-25,25)."""
    y, x = np.mgrid[-25:25, -35:35]
    b = row["b"]
    xx, yy = (
        (b["x"] - y - 1, b["y"] + x)
        if row["rotation"] == 90
        else (b["x"] + x, b["y"] + y)
    )
    if min(xx.min(), yy.min()) < 0 or max(xx.max(), yy.max()) >= SIDE:
        raise ValueError("Object aperture outside canvas")
    return yy, xx


def source_footprint(target_mask, row):
    """Inverse rigid map of the target silhouette onto the source canvas."""
    yy, xx = np.nonzero(target_mask)
    a, b = row["a"], row["b"]
    if row["rotation"] == 90:
        sx, sy = a["x"] + yy - b["y"], a["y"] - (xx - b["x"]) - 1
    else:
        sx, sy = a["x"] + xx - b["x"], a["y"] + yy - b["y"]
    ok = (sx >= 0) & (sx < SIDE) & (sy >= 0) & (sy < SIDE)
    result = np.zeros((SIDE, SIDE), bool)
    result[sy[ok], sx[ok]] = True
    return result


def carrier(crop):
    c, s = CARRIER @ (crop[12:38, 14:16].mean(axis=1) @ LUMA)
    return complex(c, -s)


def masked_mae(a, b, mask):
    return float(np.abs(a - b)[mask].mean()) if mask.any() else None


def opening(crop, truth, threshold):
    tile = crop[7:24, 50:67]
    gold = (tile[..., 1] * 255 > threshold) & (tile[..., 0] * 255 > 190)
    labels, _ = ndimage.label(~gold)
    label = labels[8, 8]
    component = labels == label if label else np.zeros_like(gold)
    border = (
        component[0].any()
        or component[-1].any()
        or component[:, 0].any()
        or component[:, -1].any()
    )
    bg = np.array([178, 122, 83]) / 255
    distance = float(np.max(np.abs(tile[8, 8] - bg)) * 255)
    area = int(component.sum())
    passed = bool(label and not border and 3 <= area <= 60 and distance <= 30)
    measured = component if passed else np.zeros_like(component)
    union = int((measured | truth).sum())
    return float((measured & truth).sum() / union) if union else None, passed


def hole_iou(crop, truth):
    """Measure the background-colored opening independently of the legacy gold gate."""
    tile = crop[7:24, 50:67]
    bg = np.array([178, 122, 83]) / 255
    labels, _ = ndimage.label(np.max(np.abs(tile - bg), axis=-1) <= 30 / 255)
    label = labels[8, 8]
    measured = labels == label if label else np.zeros_like(truth)
    return float((measured & truth).sum() / (measured | truth).sum())


def evaluate(source, raw, decoded, candidate, mask, marks, row, alpha=None):
    yy, xx = coordinates(row)
    r, d, c, m = (im[yy, xx] for im in (raw, decoded, candidate, mask))
    obj = m[..., 2] > 0.95
    geom = m[..., 2] > 0.5
    truth_hole = (ndimage.binary_fill_holes(geom) & ~geom)[7:24, 50:67]
    if not obj.any() or not truth_hole.any():
        raise ValueError("Missing object or geometric opening")
    mark_mask = marks.max(axis=-1) > 0.5
    if not mark_mask.any():
        raise ValueError("Missing marks")
    cr, cd, cc = map(carrier, (r, d, c))
    if abs(cr) < 1e-8:
        raise ValueError("Missing raw engraving carrier")
    stats = measure(cc, cr)
    target_region = mask[..., 2] > 0.01
    old_region = source_footprint(target_region, row)
    union = target_region | old_region
    background = ~expand(union, 8)
    halo = expand(union, 8) & ~union
    result = dict(
        object_mae_raw=masked_mae(candidate, raw, mask[..., 2] > 0.95),
        object_mae_native=masked_mae(candidate, decoded, mask[..., 2] > 0.95),
        marks_mae_raw=masked_mae(candidate, raw, mark_mask),
        marks_mae_native=masked_mae(candidate, decoded, mark_mask),
        engraving_mae_raw=float(np.abs(c[12:38, 14:16] - r[12:38, 14:16]).mean()),
        engraving_mae_native=float(np.abs(c[12:38, 14:16] - d[12:38, 14:16]).mean()),
        engraving_gain=float((cc * cr.conjugate()).real / abs(cr) ** 2),
        engraving_amplitude_ratio=stats["amplitude_ratio"],
        engraving_phase_rad=stats["phase_delta_rad"],
        engraving_complex_error=stats["complex_error_ratio"],
        carrier_real=float(cc.real),
        carrier_imag=float(cc.imag),
        background_mae=masked_mae(candidate, source, background),
        halo_mae=masked_mae(candidate, source, halo),
        opaque=bool(alpha is None or alpha.min() >= 240 / 255),
    )
    hits = extras = 0
    for i, name in enumerate(COLORS):
        target = marks[..., i] > 0.5
        center = centroid(target)
        if center is None:
            raise ValueError("Missing color mark")
        components = color_components(candidate, i)
        observed = (
            np.logical_or.reduce(components)
            if components
            else np.zeros(target.shape, bool)
        )
        points = [centroid(part) for part in components]
        point = (
            min(points, key=lambda p: np.linalg.norm(p - center)) if points else None
        )
        error = float(np.linalg.norm(point - center)) if point is not None else None
        matched = error is not None and error <= THRESHOLDS["mark_error_px"]
        hits += int(matched)
        extras += len(points) - int(matched)
        union_mark = observed | target
        result.update(
            {
                f"{name}_x": float(point[0]) if point is not None else None,
                f"{name}_y": float(point[1]) if point is not None else None,
                f"{name}_error_px": error,
                f"{name}_count": len(points),
                f"{name}_iou": float((observed & target).sum() / union_mark.sum()),
            }
        )
    result.update(mark_hits=hits, mark_extras=extras)
    for threshold in (140, 150, 160, 170):
        iou, passed = opening(c, truth_hole, threshold)
        result[f"hole_iou_{threshold}"] = iou
        result[f"opening_pass_{threshold}"] = passed
    result["hole_iou"] = hole_iou(c, truth_hole)
    # Historical thresholds use the native B RGB errors and raw signed stripe gain.
    detail = (
        hits == 3
        and extras == 0
        and all(result[f"{n}_iou"] >= THRESHOLDS["color_iou"] for n in COLORS)
        and all(
            result[k] <= THRESHOLDS["rgb_mae"]
            for k in ("object_mae_native", "marks_mae_native")
        )
    )
    # Previous gain uses centered columns, which is distinct from the quadrature gain.
    gain = engraving_gain(c, r, dict(x=35, y=25))
    engraving = (
        gain is not None
        and THRESHOLDS["engraving_gain_min"] <= gain <= THRESHOLDS["engraving_gain_max"]
        and result["engraving_mae_native"] <= THRESHOLDS["engraving_mae"]
    )
    result.update(
        legacy_gain=gain,
        detail_pass=bool(detail),
        engraving_pass=bool(engraving),
        joint_pass=bool(detail and engraving),
        combined=bool(
            detail and engraving and result["opaque"] and result["opening_pass_150"]
        ),
    )
    return result


def twin_responses(rows, cases, arms):
    """Compare same-pose counterfactuals using complex differences in the B frame."""
    by_identity = {}
    for row in rows:
        by_identity.setdefault(row["identity"], []).append(row)
    output, seen = {}, set()
    for row in rows:
        twin = row.get("twin_of")
        if twin is None:
            continue
        matches = [
            r
            for r in by_identity.get(twin, [])
            if r["b"] == row["b"] and r["rotation"] == row["rotation"]
        ]
        if len(matches) != 1:
            raise ValueError("Expected one same-pose counterfactual")
        other = matches[0]
        keys = tuple(sorted((row["key"], other["key"])))
        if keys in seen:
            continue
        seen.add(keys)
        first, second = (cases[k] for k in keys)

        def z(case):
            return complex(case["carrier_real"], case["carrier_imag"])

        raw_delta = z(first["raw_b"]) - z(second["raw_b"])
        native_delta = z(first["decoded_b"]) - z(second["decoded_b"])
        pair = {}
        for arm in arms:
            if arm not in first or arm not in second:
                continue
            delta = z(first[arm]) - z(second[arm])
            raw_metrics = measure(delta, raw_delta)
            native_metrics = measure(delta, native_delta)
            pair[arm] = dict(
                response_gain_raw=float(
                    (delta * raw_delta.conjugate()).real / abs(raw_delta) ** 2
                )
                if abs(raw_delta) >= 1e-8
                else None,
                response_gain_native=float(
                    (delta * native_delta.conjugate()).real / abs(native_delta) ** 2
                )
                if abs(native_delta) >= 1e-8
                else None,
                response_error_raw=raw_metrics["complex_error_ratio"],
                response_error_native=native_metrics["complex_error_ratio"],
                response_phase_raw=raw_metrics["phase_delta_rad"],
            )
        output["__".join(keys)] = pair
    return output


def run(root, raw_root, native, arms, diagonal_arms=()):
    all_arms = (*arms, *diagonal_arms)
    if (
        not arms
        or len(set(all_arms)) != len(all_arms)
        or any(
            not re.fullmatch(r"[A-Za-z0-9_-]+", arm)
            or arm in ("a", "b", "decoded_b", "raw_b")
            for arm in all_arms
        )
    ):
        raise ValueError("Expected distinct safe arm names")
    rows = [
        validate(r)
        for r in json.loads((root / "rows.json").read_text())
        if r["split"] == "test"
    ]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique test keys")
    cases = {}
    for row in rows:
        key = row["key"]
        source, _ = read(native / f"{row['source']}_a.png")
        raw, _ = read(raw_root / "oracle" / f"{key}_b.png")
        decoded, da = read(native / f"{key}_b.png")
        mask, _ = read(raw_root / "masks" / f"{key}_b.png")
        marks, _ = read(raw_root / "masks" / f"{key}_marks.png")
        images = {"raw_b": (raw, None), "decoded_b": (decoded, da)}
        active = (*arms, *diagonal_arms) if row["rotation"] == 0 else arms
        images.update({arm: read(native / f"{key}_{arm}.png") for arm in active})
        cases[key] = {
            arm: evaluate(source, raw, decoded, image, mask, marks, row, alpha)
            for arm, (image, alpha) in images.items()
        }
    names = ("raw_b", "decoded_b", *all_arms)
    return dict(cases=cases, twins=twin_responses(rows, cases, names), arms=list(names))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "raw", "native", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--diagonal-arms", nargs="+", default=())
    args = p.parse_args()
    args.output.write_text(
        json.dumps(
            run(args.root, args.raw, args.native, args.arms, args.diagonal_arms),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
