#!/usr/bin/env python3
"""Audit native PNG arms against raw targets without running a model.

Case region metrics contain pixel counts and mean RGB absolute error in byte
units. Empty regions have null error. Summaries average case errors equally,
excluding empty regions, and report their contributing case counts. The
fractional summary omits stride-aligned sweep moves. Controls are optional and
never enter sweep summaries. Vacated pixels belong to the translated old
silhouette and lie outside the destination silhouette.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

try:
    from qwen_image21_marked_score import LUMA, read_rgb
except ModuleNotFoundError:
    from scripts.qwen_image21_marked_score import LUMA, read_rgb

ARMS = ("student", "multi", "regional", "refined", "b", "gated")
SUPPORTED = (
    *ARMS,
    "raw",
    "continued",
    "spectral",
    "guided",
    "teacher",
    "extra",
    "static_luma",
    "static_rgb",
    "carry_luma",
    "carry_rgb",
    "deep_rgb",
    "fold_rgb",
    "fold_features",
    "ch12",
    "ch32",
    "ch64",
    "chfull",
    "feature8",
    "feature32",
    "rgb48",
    "hybrid40",
    "hybrid48",
)
STRIDES = {"qwen": 16, "ideogram": 8}
SWEEP = {f"p{i:02d}{axis}" for i in range(1, 16) for axis in ("x", "y")}
SQUARE = np.ones((5, 5), dtype=bool)


def engraving_amplitude(candidate, target, pose):
    """Post-hoc check for a displaced stripe, independent of the pass gates.

    Fit the known 1.65 rad/px carrier of qwen_image21_marked_scenes.cr,
    including an offset and linear drift. Searching nearby favors the candidate.
    """
    x, y = pose["x"] - 20, pose["y"]
    u = np.arange(-13, 13)
    basis = np.stack([np.ones_like(u), u, np.cos(1.65 * u), np.sin(1.65 * u)], axis=1)
    carrier = np.linalg.pinv(basis)[-2:]

    def amplitude(image, dx, dy):
        strip = image[y - 13 + dy : y + 13 + dy, x - 1 + dx : x + 1 + dx]
        if strip.shape != (26, 2, 3):
            raise ValueError("Invalid engraving neighborhood")
        return float(np.linalg.norm(carrier @ (strip.mean(axis=1) @ LUMA)))

    scale = amplitude(target, 0, 0)
    if scale < 1e-8:
        return None
    return dict(
        center=amplitude(candidate, 0, 0) / scale,
        nearby_max=max(
            amplitude(candidate, i, j) for i in range(-2, 3) for j in range(-2, 3)
        )
        / scale,
    )


def regions(mask, dx, dy):
    destination = mask[..., 2] > 0.01
    interior = ndimage.binary_erosion(destination, structure=SQUARE, border_value=0)
    expanded = ndimage.binary_dilation(destination, structure=SQUARE, border_value=0)
    old = ndimage.shift(mask[..., 2], (-dy, -dx), order=0, mode="constant") > 0.01
    return dict(
        interior=interior,
        contour=expanded & ~interior,
        background=~expanded,
        vacated=old & ~destination,
    )


def measure(candidate, target, masks):
    if (
        candidate.shape != target.shape
        or candidate.shape[:2] != masks["interior"].shape
    ):
        raise ValueError("Image and mask dimensions differ")
    error = np.abs(candidate.astype(np.float64) - target) * 255
    return {
        name: dict(
            pixels=int(mask.sum()),
            rgb_mae_bytes=float(error[mask].mean()) if mask.any() else None,
        )
        for name, mask in masks.items()
    }


def summarize(cases):
    if not cases:
        raise ValueError("Empty summary")
    return dict(
        n=len(cases),
        regions={
            name: dict(
                n=sum(c[name]["rgb_mae_bytes"] is not None for c in cases),
                rgb_mae_bytes=float(np.mean(values))
                if (
                    values := [
                        c[name]["rgb_mae_bytes"]
                        for c in cases
                        if c[name]["rgb_mae_bytes"] is not None
                    ]
                )
                else None,
            )
            for name in cases[0]
        },
    )


def run(root, codec, controls=False, methods=ARMS):
    if (
        not methods
        or len(set(methods)) != len(methods)
        or not set(methods) <= set(SUPPORTED)
    ):
        raise ValueError("Expected unique supported methods")
    rows = json.loads((root / "rows.json").read_text())
    rows = [r for r in rows if r["split"] == "test"]
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys) or not SWEEP.issubset(keys):
        raise ValueError("Expected unique test keys including all 30 sweep moves")
    cases = {}
    engraving = {}
    fractional = []
    for row in rows:
        key = row["key"]
        if key not in SWEEP and not controls:
            continue
        if not key.replace("_", "").isalnum():
            raise ValueError(f"Invalid key: {key}")
        dx, dy = row["dx"], row["dy"]
        if type(dx) is not int or type(dy) is not int:
            raise ValueError(f"Invalid displacement: {key}")
        if key in SWEEP:
            distance = int(key[1:3])
            expected = (distance, 0) if key[-1] == "x" else (0, distance)
            if (dx, dy) != expected:
                raise ValueError(f"Sweep displacement mismatch: {key}")
            if distance % STRIDES[codec]:
                fractional.append(key)
        target = read_rgb(root / "oracle" / f"{key}_b.png")
        masks = regions(read_rgb(root / "masks" / f"{key}_b.png"), dx, dy)
        cases[key] = {}
        if key in SWEEP:
            engraving[key] = {}
        for arm in methods:
            candidate = read_rgb(root / "png" / codec / f"{key}_{arm}.png")
            cases[key][arm] = measure(candidate, target, masks)
            if key in SWEEP:
                engraving[key][arm] = engraving_amplitude(candidate, target, row["b"])

    def aggregate(selected):
        return {arm: summarize([cases[k][arm] for k in selected]) for arm in methods}

    return dict(
        codec=codec,
        units="mean absolute RGB error in byte units",
        radius_px=2,
        engraving_amplitude=engraving,
        sweep=aggregate(sorted(SWEEP)),
        fractional=aggregate(fractional),
        controls=aggregate([k for k in cases if k not in SWEEP])
        if controls and any(k not in SWEEP for k in cases)
        else None,
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=STRIDES)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=SUPPORTED, default=ARMS)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.root, args.codec, args.controls, args.methods), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
