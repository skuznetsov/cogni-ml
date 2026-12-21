"""CPU audit of decoded HyNomas box poses. Emit per-case JSON to stdout.

Usage: python3 scripts/hy_box_pose_score.py RUN/drive/audit
The directory contains {scene}-{command_index}.png. Three scenes use layout
zero and the three joints. Twelve scenes use layout-major, joint-minor order.
Pin identities are inferred from visible evidence and can remain ambiguous.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from hy_box_panel import JOINTS, PINS, _pin
from hy_box_probe import MOVES
from hy_box_score import expected, measure
from hy_box_track import MIN_NCC, track


def ring_peaks(image):
    """Exploratory pin-shape diagnostic independent of mark tracking and dx.

    Score a light annulus flanked by a darker disk and rim. This can also
    find other rings and cannot prove identity or continuity to a joint.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.6)
    yy, xx = np.mgrid[158:194, 15:497].astype(np.float32)
    angles = np.arange(24) * (2 * np.pi / 24)
    samples = []
    for r in np.arange(2, 11, 0.5):
        samples.append(
            np.stack(
                [
                    cv2.remap(
                        gray,
                        xx + np.float32(r * np.cos(t)),
                        yy + np.float32(r * np.sin(t)),
                        cv2.INTER_LINEAR,
                    )
                    for t in angles
                ]
            )
        )
    scores = np.maximum.reduce(
        [
            np.minimum(samples[i] - samples[i - 4], samples[i] - samples[i + 4]).mean(
                axis=0
            )
            for i in range(4, 14)
        ]
    )
    peak = (cv2.dilate(scores, np.ones((21, 21), np.uint8)) == scores) & (scores >= 15)
    return sorted(
        [
            dict(x=int(x + 15), y=int(y + 158), contrast=round(float(scores[y, x]), 2))
            for y, x in zip(*np.where(peak))
        ],
        key=lambda p: -p["contrast"],
        reverse=True,
    )


def pin_candidates(image):
    """Find visible fasteners using a command-independent, masked pin template."""
    tile = np.full((33, 33, 3), 110, np.uint8)
    _pin(tile, 16, 16)
    tile = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    yy, xx = np.mgrid[-10:11, -10:11]
    mask = ((xx * xx + yy * yy) <= 81).astype(np.uint8) * 255
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Compare several blur levels because decoded pins may lose fine detail.
    band = gray[150:204]
    maps = []
    for sigma in (0, 1, 2, 3):
        blurred = cv2.GaussianBlur(tile, (0, 0), sigma) if sigma else tile
        template = blurred[6:27, 6:27]
        scores = cv2.matchTemplate(band, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        scores[~np.isfinite(scores)] = -1
        maps.append(scores)
    scores = np.max(maps, axis=0)
    peaks = (scores == cv2.dilate(scores, np.ones((13, 13), np.uint8))) & (
        scores >= 0.70
    )
    ys, xs = np.where(peaks)
    ranked = sorted(zip(ys, xs), key=lambda p: -float(scores[p]))
    found = []
    for y, x in ranked:
        cx, cy = int(x + 10), int(y + 160)
        if all((cx - p["x"]) ** 2 + (cy - p["y"]) ** 2 > 12**2 for p in found):
            found.append(dict(x=cx, y=cy, score=round(float(scores[y, x]), 4)))
    return found


def decoded_pin_matches(neutral, frame):
    """Match the observed A fastener, qualified by structure in the neutral.

    The generic fastener model can miss distorted decoded pins. Require a
    plausible generic match near the neutral site and local band-pass contrast
    before using the observed patch as a template. Search without a pose prior.
    """

    def bandpass(image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.GaussianBlur(gray, (0, 0), 0.8) - cv2.GaussianBlur(gray, (0, 0), 3)

    x, y = PINS[0]
    tile = np.full((33, 33, 3), 110, np.uint8)
    _pin(tile, 16, 16)
    tile = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    yy, xx = np.mgrid[-9:10, -9:10]
    mask = ((xx * xx + yy * yy) <= 64).astype(np.uint8) * 255
    gray = cv2.cvtColor(neutral, cv2.COLOR_RGB2GRAY)
    generic = 0.0
    for sigma in (0, 1, 2, 3):
        template = (cv2.GaussianBlur(tile, (0, 0), sigma) if sigma else tile)[
            7:26, 7:26
        ]
        local = cv2.matchTemplate(
            gray[y - 14 : y + 15, x - 14 : x + 15],
            template,
            cv2.TM_CCOEFF_NORMED,
            mask=mask,
        )
        finite = local[np.isfinite(local)]
        if finite.size:
            generic = max(generic, float(finite.max()))
    ref = bandpass(neutral)
    template = ref[y - 9 : y + 10, x - 9 : x + 10].copy()
    contrast = float(template[mask > 0].std())
    if generic < 0.50 or contrast < 10:
        return [], dict(qualified=False, generic=generic, contrast=contrast)
    dst = bandpass(frame)[150:204]
    scores = cv2.matchTemplate(dst, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    scores[~np.isfinite(scores)] = -1
    peaks = (scores == cv2.dilate(scores, np.ones((13, 13), np.uint8))) & (
        scores >= 0.88
    )
    ys, xs = np.where(peaks)
    matches = sorted(
        (
            dict(x=int(px + 9), y=int(py + 159), score=round(float(scores[py, px]), 4))
            for py, px in zip(ys, xs)
        ),
        key=lambda p: -p["score"],
    )
    return matches, dict(
        qualified=True, generic=round(generic, 4), contrast=round(contrast, 4)
    )


def rim_boxes(neutral, frame):
    """Estimate plate bounding boxes from neutral chroma, independently of prints."""

    def chroma(im):
        im = im.astype(float)
        return im - im.mean(axis=2, keepdims=True)

    ref = chroma(neutral)
    bg = np.median(ref[370:435, 80:430], axis=(0, 1))
    colors = [np.median(ref[192:210, x + 15 : x + 140], axis=(0, 1)) for x in (96, 256)]
    result = []
    for image in (neutral, frame):
        crop = chroma(image)[150:355]
        distances = [np.linalg.norm(crop - color, axis=2) for color in colors]
        bgdist = np.linalg.norm(crop - bg, axis=2)
        boxes = {}
        for k, name in enumerate(("a", "b")):
            separation = min(
                np.linalg.norm(colors[k] - bg),
                np.linalg.norm(colors[k] - colors[1 - k]),
            )
            if separation < 12:
                boxes[name] = None
                continue
            mask = (
                (distances[k] < max(8, separation * 0.45))
                & (distances[k] < distances[1 - k])
                & (distances[k] < bgdist)
            )
            mask = cv2.morphologyEx(
                mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
            )
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            if n <= 1:
                boxes[name] = None
                continue
            x, y, w, h, area = map(
                int, stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
            )
            boxes[name] = (
                [x, y + 150, w, h] if area >= 3500 and w >= 60 and h >= 80 else None
            )
        result.append(boxes)
    return result


def pin_audit(neutral, frame, paired):
    before = pin_candidates(neutral)
    after = pin_candidates(frame)

    def nearest(points, xy):
        options = [
            p for p in points if (p["x"] - xy[0]) ** 2 + (p["y"] - xy[1]) ** 2 <= 10**2
        ]
        return (
            min(options, key=lambda p: (p["x"] - xy[0]) ** 2 + (p["y"] - xy[1]) ** 2)
            if options
            else None
        )

    a0, b0 = PINS
    # A pose is supported by both independently tracked plate prints.
    tracks = paired["tracks"]
    valid = paired["stable"] and all(tracks[k][2] >= MIN_NCC for k in ("grip", "a"))
    coherent = (
        valid and np.linalg.norm(np.array(tracks["grip"][:2]) - tracks["a"][:2]) <= 8
    )
    axy = (
        np.array(a0, dtype=float)
        + np.mean([tracks[k][:2] for k in ("grip", "a")], axis=0)
        if coherent
        else None
    )
    decoded, qualification = decoded_pin_matches(neutral, frame)
    neutral_a = nearest(before, a0)
    if qualification["qualified"]:
        neutral_a = dict(x=a0[0], y=a0[1], score=1.0)
        old_a = nearest(decoded, a0)
        at_a = nearest(decoded, axy) if axy is not None else None
    else:
        old_a = nearest(after, a0)
        at_a = nearest(after, axy) if axy is not None else None
    old_b = nearest(after, b0)
    bxy = None
    if paired["coherent"]:
        bxy = np.array(b0, dtype=float) + np.mean(
            [tracks[k][:2] for k in ("b1", "b2")], axis=0
        )
    at_b = nearest(after, bxy) if bxy is not None else None
    # A pin at B's old site could simply be B's stationary pin. Even when B
    # moved, identical pins cannot establish identity at a crossing.
    collision = bool(axy is not None and np.linalg.norm(axy - b0) <= 18)
    shared = (
        at_a is not None
        and at_b is not None
        and (at_a["x"], at_a["y"]) == (at_b["x"], at_b["y"])
    )
    if neutral_a is None:
        state = "neutral_pin_unresolved"
    elif not coherent:
        state = "plate_untracked"
    elif collision or shared:
        state = "ambiguous_identity"
    elif at_a is None:
        state = "pin_missing_at_plate"
    elif np.linalg.norm(axy - a0) <= 8:
        state = "stationary"
    elif old_a is not None:
        state = "ambiguous_old_site"
    else:
        state = "visible_at_moved_plate"
    return dict(
        neutral_a=neutral_a,
        decoded_qualification=qualification,
        decoded_matches=decoded[:8],
        neutral_candidates=before[:8],
        candidates=after[:8],
        candidate_count=len(after),
        a_old_site=old_a,
        b_old_site=old_b,
        a_plate_site=at_a,
        b_plate_site=at_b,
        a_state=state,
        a_plate_xy=None if axy is None else axy.tolist(),
        b_plate_xy=None if bxy is None else bxy.tolist(),
    )


def score_case(neutral, frame, joint, dx):
    goal = expected(joint, dx)
    paired = measure(track(neutral, frame), dx, goal)
    old, new = rim_boxes(neutral, frame)
    rim = {}
    for k in ("a", "b"):
        a, b = old[k], new[k]
        rim[k] = (
            None
            if a is None or b is None
            else dict(
                dx=b[0] - a[0],
                top_change=b[1] - a[1],
                width_change=b[2] - a[2],
                height_change=b[3] - a[3],
            )
        )
    a_rim = rim["a"]
    pin = pin_audit(neutral, frame, paired)
    a_shape = bool(
        a_rim is not None
        and abs(a_rim["width_change"]) <= 8
        and abs(a_rim["height_change"]) <= 8
        and abs(a_rim["top_change"]) <= 8
        and abs(a_rim["dx"] - dx) <= max(8, abs(dx) / 4)
    )
    a_ok = paired["grip"] and paired["witness"] and a_shape
    camera = np.asarray(paired["tracks"]["camera"][:2])
    b_expected = bool(
        paired["coherent"]
        and all(
            abs(paired["tracks"][k][0] - camera[0] - goal) <= 8
            and abs(paired["tracks"][k][1] - camera[1]) <= 8
            for k in ("b1", "b2")
        )
    )
    b_state = (
        "untracked_or_overwritten"
        if not paired["coherent"]
        else "expected"
        if b_expected
        else "tracked"
    )
    return dict(
        joint=joint,
        command=dx,
        expected_b=goal,
        tracks=paired["tracks"],
        stable=paired["stable"],
        a_markers=[paired["grip"], paired["witness"]],
        rim=rim,
        a_shape=a_shape,
        pin=pin,
        ring_peaks=ring_peaks(frame),
        b_state=b_state,
        b_dx=paired["b_dx"],
        a_geometry_ok=bool(a_ok),
        b_expected=b_expected,
        passed=bool(
            a_ok
            and paired["passed"]
            and pin["a_state"] in ("stationary", "visible_at_moved_plate")
        ),
    )


def panel_size(folder):
    files = {path.name for path in folder.glob("*.png")}
    for size in (3, 12):
        if files == {f"{i}-{j}.png" for i in range(size) for j in range(len(MOVES))}:
            return size
    raise ValueError("Expected a complete 3- or 12-scene panel")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()

    def read(i, j):
        with Image.open(args.audit / f"{i}-{j}.png") as image:
            return np.asarray(image.convert("RGB"))

    count = panel_size(args.audit)
    results = []
    for i in range(count):
        joint = JOINTS[i % len(JOINTS)]
        neutral = read(i, 0)
        for j, dx in enumerate(MOVES):
            results.append(dict(scene=i, **score_case(neutral, read(i, j), joint, dx)))
    print(json.dumps(results, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
