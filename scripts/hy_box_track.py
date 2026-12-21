"""CPU normalized-correlation tracking for the HyNomas box panel.

Coordinates and returned displacements are in pixels. Marker displacements are
raw image displacements; subtract camera displacement for scene-relative motion.
Negative quality means the estimate is unusable or ambiguous.
"""

import cv2
import numpy as np

MARKERS = {"grip": (144, 272), "a": (208, 272), "b1": (304, 272), "b2": (368, 272)}
BACKGROUND = ((48, 48), (464, 48), (48, 464), (464, 464))
RADIUS = 92
HALF_PATCH = 20
MIN_NCC = 0.65
PEAK_MARGIN = 0.025


def _track_patch(reference, frame, center):
    x, y = center
    h = HALF_PATCH
    template = reference[y - h : y + h, x - h : x + h]
    if template.size == 0 or float(template.std()) < 3:
        return [0.0, 0.0, -1.0]
    left = max(0, x - h - RADIUS)
    top = max(0, y - h - RADIUS)
    right = min(frame.shape[1], x + h + RADIUS)
    bottom = min(frame.shape[0], y + h + RADIUS)
    scores = cv2.matchTemplate(
        frame[top:bottom, left:right], template, cv2.TM_CCOEFF_NORMED
    )
    _, peak, _, (px, py) = cv2.minMaxLoc(scores)
    # Compare against the best peak outside the immediate peak basin.
    other = scores.copy()
    other[max(0, py - 6) : py + 7, max(0, px - 6) : px + 7] = -1
    second = float(other.max())

    def offset(before, middle, after):
        curvature = before - 2 * middle + after
        if curvature >= -1e-7:
            return 0.0
        return float(np.clip(0.5 * (before - after) / curvature, -0.5, 0.5))

    sx = (
        offset(*map(float, scores[py, px - 1 : px + 2]))
        if 0 < px < scores.shape[1] - 1
        else 0.0
    )
    sy = (
        offset(*map(float, scores[py - 1 : py + 2, px]))
        if 0 < py < scores.shape[0] - 1
        else 0.0
    )
    dx = left + px + h - x + sx
    dy = top + py + h - y + sy
    quality = float(peak) if peak >= MIN_NCC and peak - second >= PEAK_MARGIN else -1.0
    return [float(dx), float(dy), quality]


def track(reference, frame):
    """Track panel markers and independent background drift in RGB uint8 images."""
    reference = np.asarray(reference)
    frame = np.asarray(frame)
    if reference.shape != (512, 512, 3) or frame.shape != reference.shape:
        raise ValueError("expected two 512x512 RGB images")
    if reference.dtype != np.uint8 or frame.dtype != np.uint8:
        raise ValueError("expected uint8 images")
    # RGB conversion makes the normalization independent of channel ordering.
    ref = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    dst = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    result = {name: _track_patch(ref, dst, center) for name, center in MARKERS.items()}
    background = np.asarray([_track_patch(ref, dst, center) for center in BACKGROUND])
    usable = background[background[:, 2] >= MIN_NCC]
    camera = [0.0, 0.0, -1.0]
    if len(usable) >= 2:
        median = np.median(usable[:, :2], axis=0)
        inliers = usable[np.linalg.norm(usable[:, :2] - median, axis=1) <= 2.0]
        if len(inliers) >= 2 and len(inliers) * 2 > len(usable):
            xy = np.median(inliers[:, :2], axis=0)
            camera = [float(xy[0]), float(xy[1]), float(np.median(inliers[:, 2]))]
    result["camera"] = camera
    return result


def track_edges(reference, frame):
    """Separate diagnostics for the two pins and the ends of the upper/lower edges."""
    ref = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    dst = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    points = {
        "left_pin": (224, 176),
        "right_pin": (288, 176),
        "left_top": (96, 176),
        "right_top": (416, 176),
        "left_bottom": (96, 335),
        "right_bottom": (416, 335),
    }
    return {k: _track_patch(ref, dst, p) for k, p in points.items()}


def painted_spans(neutral, image):
    """Longest intervals of plate color, independently of prints and mechanical fit.

    Fit the background and both chroma directions on the matched neutral.
    Report pixel edges, excluding the right endpoint. A translated paint
    region does not by itself establish motion of the rim or hardware.
    """

    def chroma(a):
        a = a.astype(float)
        return a - a.mean(axis=-1, keepdims=True)

    ref = chroma(neutral)
    bg = np.median(ref[370:435, 80:430], axis=(0, 1))
    scan = np.median(chroma(image)[192:320], axis=0) - bg
    spans = {}
    for name, x in [("left", 96), ("right", 256)]:
        v = np.median(ref[192:320, x + 10 : x + 150], axis=(0, 1)) - bg
        if v @ v < 100:
            spans[name] = None
            continue
        active = (scan @ v) > 0.5 * (v @ v)
        ends = np.diff(np.r_[0, active.astype(int), 0])
        runs = sorted(
            (
                (int(e - s), int(s), int(e))
                for s, e in zip(np.flatnonzero(ends == 1), np.flatnonzero(ends == -1))
            ),
            reverse=True,
        )
        spans[name] = list(runs[0][1:]) if runs and runs[0][0] >= 32 else None
    return spans
