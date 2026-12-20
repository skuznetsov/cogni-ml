"""Offline, source-relative wrist angle proxy for 256px scene PNGs."""

import argparse
import json

import cv2
import numpy as np


def read_png(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (256, 256, 3):
        raise ValueError(f"Expected a readable 256px image: {path}")
    return image


def edges(image):
    gray = cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 1
    )
    return cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    )


def polar(edge, angles, radii, shift=(0, 0)):
    a = np.deg2rad(angles)[None, :]
    r = np.asarray(radii)[:, None]
    x = (120 + shift[0] + r * np.cos(a)).astype(np.float32)
    y = (124 + shift[1] + r * np.sin(a)).astype(np.float32)
    return cv2.remap(edge, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def correlation(a, b):
    a = a.astype(float) - np.mean(a)
    b = b.astype(float) - np.mean(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / denom) if denom > 1e-8 else 0.0


def fit_angle(reference, target, angles, radii, shift):
    base = polar(reference, angles, radii)
    offsets = np.arange(-40, 41, 2)
    scores = [
        correlation(base, polar(target, angles + offset, radii, shift))
        for offset in offsets
    ]
    best = int(np.argmax(scores))
    # A distant competing peak indicates ambiguity; this is not a statistical CI.
    rival = max(s for s, o in zip(scores, offsets) if abs(o - offsets[best]) >= 12)
    return dict(
        clockwise_deg=int(offsets[best]),
        correlation=float(scores[best]),
        peak_margin=float(scores[best] - rival),
    )


def estimate(source, target):
    if source.shape != (256, 256, 3) or target.shape != source.shape:
        raise ValueError("Expected two 256px BGR images")
    ref, dst = edges(source), edges(target)
    # Match a cuff patch within a bounded translation window.
    template = ref[78:130, 55:100]
    search = dst[66:142, 43:112]
    matches = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, quality, _, loc = cv2.minMaxLoc(matches)
    shift = (loc[0] - 12, loc[1] - 12)
    cuff = fit_angle(ref, dst, np.arange(140, 221, 3), np.arange(32, 69, 4), shift)
    hand = fit_angle(ref, dst, np.arange(-60, 31, 3), np.arange(58, 99, 4), shift)
    reasons = []
    if quality < 0.45 or max(abs(v) for v in shift) >= 12:
        reasons.append("weak or boundary cuff translation")
    for name, fit in (("cuff", cuff), ("hand", hand)):
        if (
            fit["correlation"] < 0.45
            or fit["peak_margin"] < 0.025
            or abs(fit["clockwise_deg"]) >= 40
        ):
            reasons.append(f"weak or ambiguous {name} angle")
    # Image y increases downward; positive reported angle means upward.
    relative = cuff["clockwise_deg"] - hand["clockwise_deg"]
    return dict(
        relative_up_deg=None if reasons else relative,
        candidate_up_deg=relative,
        cuff_translation_px=shift,
        translation_correlation=float(quality),
        cuff=cuff,
        hand=hand,
        rejection_reasons=reasons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    try:
        source = read_png(args.source)
        rows = [dict(image=p, **estimate(source, read_png(p))) for p in args.images]
    except ValueError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            dict(source=args.source, method="polar edge correlation proxy", rows=rows),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
