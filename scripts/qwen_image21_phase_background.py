#!/usr/bin/env python3
"""Score stationary background in phase scenes against the raw source and both round trips.

The full region excludes the target mask and its source-position translation. Near is
the eight-pixel collar outside their union. Far is its complement. The legacy
region reproduces phase_score's two-pixel expanded, shifted-mask exclusion.
Pixel statistics use byte RGB values. Local error is the maximum masked 5x5
mean RGB error over windows with at least nine eligible pixels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

try:
    from qwen_image21_marked_score import expand, read_rgb
except ModuleNotFoundError:
    from scripts.qwen_image21_marked_score import expand, read_rgb

TOLERANCE = 8
LARGE_ERROR = 32
COLLAR = 8


def as_bytes(image):
    return np.rint(image * 255).astype(np.int16)


def regions(target_mask, dx, dy):
    target = target_mask[..., 2] > 0.01
    shifted = (
        ndimage.shift(target_mask[..., 2], (-dy, -dx), order=0, mode="constant") > 0.01
    )
    union = target | shifted
    stationary = ~union
    near = expand(union, COLLAR) & stationary
    legacy = ~expand(union)
    return dict(stationary=stationary, near=near, far=stationary & ~near, legacy=legacy)


def measure(candidate, reference, mask):
    if not mask.any():
        return None
    error = np.abs(as_bytes(candidate) - as_bytes(reference))
    pixel_max = error.max(axis=2)[mask]
    pixel_mean = error.mean(axis=2) / 255
    kernel = np.ones((5, 5), dtype=float)
    count = ndimage.convolve(mask.astype(float), kernel, mode="constant")
    total = ndimage.convolve(pixel_mean * mask, kernel, mode="constant")
    valid = count >= 9
    return dict(
        pixels=int(mask.sum()),
        rgb_mae=float(pixel_mean[mask].mean()),
        exact_pct=float(100 * np.mean(pixel_max == 0)),
        within_tolerance_pct=float(100 * np.mean(pixel_max <= TOLERANCE)),
        large_error_pct=float(100 * np.mean(pixel_max > LARGE_ERROR)),
        max_channel_error_bytes=int(pixel_max.max()),
        worst_local_rgb_mae=float((total[valid] / count[valid]).max())
        if valid.any()
        else None,
    )


def summarize(cases):
    """Equal weight per scene. Retain worst observed localized errors."""
    result = {}
    for region in ("stationary", "near", "far", "legacy"):
        result[region] = {}
        for reference in ("source_raw", "source_roundtrip", "target_roundtrip"):
            values = [
                c[region][reference] for c in cases if c[region][reference] is not None
            ]
            if not values:
                result[region][reference] = None
                continue
            mean_keys = (
                "pixels",
                "rgb_mae",
                "exact_pct",
                "within_tolerance_pct",
                "large_error_pct",
            )
            maxima = ("max_channel_error_bytes", "worst_local_rgb_mae")
            result[region][reference] = dict(
                **{k: float(np.mean([v[k] for v in values])) for k in mean_keys},
                **{
                    k: max((v[k] for v in values if v[k] is not None), default=None)
                    for k in maxima
                },
            )
    return dict(n=len(cases), regions=result)


def run(root, codec, methods):
    methods = list(dict.fromkeys(["b", *methods]))
    rows = [
        r for r in json.loads((root / "rows.json").read_text()) if r["split"] == "test"
    ]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique test keys")
    cases = {}
    for row in rows:
        key = row["key"]
        png = root / "png" / codec
        source = read_rgb(root / "frames" / f"{key}_a.png")
        decoded = read_rgb(png / f"{key}_a.png")
        target = read_rgb(png / f"{key}_b.png")
        masks = regions(
            read_rgb(root / "masks" / f"{key}_b.png"),
            row["dx"],
            row["dy"],
        )
        cases[key] = {}
        for method in methods:
            suffix = "a" if method == "stale" else method
            candidate = (
                target if method == "b" else read_rgb(png / f"{key}_{suffix}.png")
            )
            cases[key][method] = {
                region: dict(
                    source_raw=measure(candidate, source, mask),
                    source_roundtrip=measure(candidate, decoded, mask),
                    target_roundtrip=measure(candidate, target, mask),
                )
                for region, mask in masks.items()
            }

    def aggregate(selected):
        return {m: summarize([cases[r["key"]][m] for r in selected]) for m in methods}

    motion = [r for r in rows if r["group"] in ("x", "y")]
    controls = [r for r in rows if r["group"] not in ("x", "y")]
    return dict(
        codec=codec,
        split="test",
        tolerance_bytes=TOLERANCE,
        large_error_bytes=LARGE_ERROR,
        collar_px=COLLAR,
        motion=aggregate(motion),
        controls=aggregate(controls),
        cases=cases,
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
