#!/usr/bin/env python3
"""Post-hoc single-pendant stripe audit of recorded native PNGs.

Usage: SCRIPT ROOT {qwen,ideogram} [--methods regional continued spectral guided refined teacher extra]
ROOT contains rows.json, oracle/{key}_b.png (raw), and
png/{codec}/{key}_{method}.png (native predictions). Native b is always
included as a codec ceiling. Run only after blind predictions are recorded.

JSON cases maps each test key to method measurements. raw is the raw reference.
Each measurement contains signed cosine and sine coefficients, amplitude,
amplitude_ratio, phase_delta_rad (candidate minus raw, wrapped to [-pi, pi]),
abs_phase_delta_rad, and complex_error_ratio (Euclidean quadrature error divided
by raw amplitude). Undefined ratios and phases are null. Phase is undefined
when candidate amplitude is below max(1e-8, 0.001 * raw amplitude). The complex
error remains defined for a missing candidate carrier. A raw carrier below
1e-8 makes all normalized metrics undefined. Per-channel and luminance
MAEs on the same strip use the native destination b as the RGB reference.

sweep and fractional map methods to equal-case means and per-field counts.
Signed phase is summarized by its circular mean. Fractional excludes moves
aligned to the codec stride. These descriptive metrics do not change gates.
"""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from qwen_image21_marked_score import LUMA, read_rgb
    from qwen_image21_phase_multi_audit import STRIDES, SWEEP
except ModuleNotFoundError:
    from scripts.qwen_image21_marked_score import LUMA, read_rgb
    from scripts.qwen_image21_phase_multi_audit import STRIDES, SWEEP

DEFAULT_METHODS = (
    "regional",
    "continued",
    "spectral",
    "guided",
    "refined",
    "teacher",
    "extra",
)
METHODS = (
    *DEFAULT_METHODS,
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
EPS = 1e-8
REL_PHASE_FLOOR = 0.001
U = np.arange(-13, 13)
BASIS = np.stack([np.ones_like(U), U, np.cos(1.65 * U), np.sin(1.65 * U)], axis=1)
CARRIER = np.linalg.pinv(BASIS)[-2:]


def stripe(image, pose):
    x, y = pose["x"] - 20, pose["y"]
    strip = image[y - 13 : y + 13, x - 1 : x + 1]
    if strip.shape != (26, 2, 3):
        raise ValueError("Invalid engraving neighborhood")
    return strip


def stripe_color(candidate, destination, pose):
    """Expose color errors that a luminance-only carrier cannot see."""
    delta = stripe(candidate, pose) - stripe(destination, pose)
    red, green, blue = np.abs(delta).mean(axis=(0, 1))
    return dict(
        red_mae=float(red),
        green_mae=float(green),
        blue_mae=float(blue),
        luma_mae=float(np.abs(delta @ LUMA).mean()),
    )


def quadrature(image, pose):
    """Fit cosine and sine jointly with an intercept and linear trend."""
    cosine, sine = CARRIER @ (stripe(image, pose).mean(axis=1) @ LUMA)
    # Re(z exp(i*w*u)) = cosine*cos(w*u) + sine*sin(w*u).
    return complex(cosine, -sine)


def measure(candidate, reference):
    """Compare complex carriers in a common signed coordinate frame."""
    scale, amplitude = abs(reference), abs(candidate)
    valid = scale >= EPS
    phase = (
        float(np.angle(candidate * reference.conjugate()))
        if valid and amplitude >= max(EPS, REL_PHASE_FLOOR * scale)
        else None
    )
    return dict(
        cosine=float(candidate.real),
        sine=float(-candidate.imag),
        amplitude=float(amplitude),
        amplitude_ratio=float(amplitude / scale) if valid else None,
        phase_delta_rad=phase,
        abs_phase_delta_rad=abs(phase) if phase is not None else None,
        complex_error_ratio=float(abs(candidate - reference) / scale)
        if valid
        else None,
    )


def summarize(items):
    if not items:
        raise ValueError("Empty summary")
    result = {"n": len(items)}
    for field in items[0]:
        values = [item[field] for item in items if item[field] is not None]
        if not values:
            mean = None
        elif field == "phase_delta_rad":
            resultant = np.mean(np.exp(1j * np.array(values)))
            mean = float(np.angle(resultant)) if abs(resultant) >= EPS else None
        else:
            mean = float(np.mean(values))
        result[field] = dict(n=len(values), mean=mean)
    return result


def run(root, codec, methods=None):
    if methods is None:
        methods = (
            DEFAULT_METHODS
            if codec == "qwen"
            else ("regional", "continued", "spectral", "refined")
        )
    methods = tuple(methods)
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(m not in METHODS for m in methods)
    ):
        raise ValueError("Expected unique supported methods")
    arms = ("raw", "b", *methods)
    rows = [
        r for r in json.loads((root / "rows.json").read_text()) if r["split"] == "test"
    ]
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys) or not SWEEP.issubset(keys):
        raise ValueError("Expected unique test keys including all 30 sweep moves")
    cases, fractional = {}, []
    for row in rows:
        key = row["key"]
        if key not in SWEEP:
            continue
        distance = int(key[1:3])
        expected = (distance, 0) if key[-1] == "x" else (0, distance)
        if (row["dx"], row["dy"]) != expected:
            raise ValueError(f"Sweep displacement mismatch: {key}")
        if distance % STRIDES[codec]:
            fractional.append(key)
        raw_image = read_rgb(root / "oracle" / f"{key}_b.png")
        raw = quadrature(raw_image, row["b"])
        target = read_rgb(root / "png" / codec / f"{key}_b.png")
        cases[key] = {}
        for method in arms:
            if method == "raw":
                image = raw_image
            elif method == "b":
                image = target
            else:
                image = read_rgb(root / "png" / codec / f"{key}_{method}.png")
            cases[key][method] = {
                **measure(quadrature(image, row["b"]), raw),
                **stripe_color(image, target, row["b"]),
            }

    def aggregate(selected):
        return {
            method: summarize([cases[k][method] for k in selected]) for method in arms
        }

    return dict(
        codec=codec,
        cases=cases,
        sweep=aggregate(sorted(cases)),
        fractional=aggregate(fractional),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=STRIDES)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.codec, args.methods), allow_nan=False))


if __name__ == "__main__":
    main()
