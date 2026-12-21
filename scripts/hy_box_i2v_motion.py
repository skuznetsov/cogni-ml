"""Measure red-cube motion against a fixed photograph and its textured tabletop.

The tabletop homography maps reference pixels to each frame independently.
Corrected cube centers are projected onto the table plane and are proxies for
motion, since a cube center is above the plane. Failed registrations are omitted.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from hy_box_film_motion import components, observation


def cube(frame):
    _, found = components(frame)
    obj = observation(found["red"])
    if obj["x"] is None or obj["ambiguous"]:
        return None
    h, w = frame.shape[:2]
    if obj["area"] > 0.45 * w * h:
        return None
    if "left" not in obj or obj["left"] <= 1 or obj["right"] >= w - 1:
        return None
    return np.array([obj["x"], obj["y"]]), obj["area"], (obj["left"], obj["right"])


def feature_image(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 75, 40), (15, 255, 255))
    red |= cv2.inRange(hsv, (165, 75, 40), (179, 255, 255))
    return gray, cv2.bitwise_not(cv2.dilate(red, np.ones((19, 19), np.uint8)))


def project(matrix, point):
    p = matrix @ np.array([*point, 1.0])
    if abs(p[2]) < 1e-8:
        return None
    return p[:2] / p[2]


class TableRegistration:
    def __init__(self, reference, roi=(0, 0.45, 1, 0.55)):
        self.shape = reference.shape[:2]
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1.00001 or y + h > 1.00001:
            raise ValueError("Table ROI must lie inside the reference")
        gray, mask = feature_image(reference)
        height, width = self.shape
        roi_mask = np.zeros_like(mask)
        roi_mask[
            round(y * height) : round((y + h) * height),
            round(x * width) : round((x + w) * width),
        ] = 255
        self.sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.025)
        self.keys, self.desc = self.sift.detectAndCompute(gray, mask & roi_mask)
        if self.desc is None or len(self.keys) < 12:
            raise ValueError("Insufficient reference tabletop texture")
        self.src = np.float32([k.pt for k in self.keys])

    def register(self, frame):
        if frame.shape[:2] != self.shape:
            raise ValueError("Frame and reference dimensions must match")
        gray, mask = feature_image(frame)
        keys, desc = self.sift.detectAndCompute(gray, mask)
        info = dict(
            valid=False,
            matches=0,
            inliers=0,
            inlier_ratio=0.0,
            reprojection_px=None,
            reason="insufficient_features",
        )
        if desc is None or len(desc) < 2:
            return None, info
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(self.desc, desc, k=2)
        good = [
            a
            for pair in pairs
            if len(pair) == 2
            for a, b in [pair]
            if a.distance < 0.75 * b.distance
        ]
        # Each destination feature may support only one correspondence.
        unique = {}
        for m in sorted(good, key=lambda m: m.distance):
            unique.setdefault(m.trainIdx, m)
        good = list(unique.values())
        info.update(matches=len(good), reason="insufficient_matches")
        if len(good) < 12:
            return None, info
        src = np.float32([self.src[m.queryIdx] for m in good])
        dst = np.float32([keys[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        info["reason"] = "unstable_homography"
        if H is None or mask is None or not np.isfinite(H).all():
            return None, info
        keep = mask.ravel().astype(bool)
        n = int(keep.sum())
        info.update(inliers=n, inlier_ratio=round(n / len(good), 4))
        if n < 12 or n / len(good) < 0.45:
            return None, info
        height, width = self.shape
        spread = np.ptp(src[keep], axis=0)
        hull = cv2.contourArea(cv2.convexHull(src[keep]))
        if (
            spread[0] < 0.30 * width
            or spread[1] < 0.12 * height
            or hull < 0.025 * width * height
        ):
            info["reason"] = "concentrated_inliers"
            return None, info
        projected = cv2.perspectiveTransform(src[keep, None, :], H)[:, 0, :]
        error = float(np.median(np.linalg.norm(projected - dst[keep], axis=1)))
        info["reprojection_px"] = round(error, 3)
        center = np.array([width / 2, height / 2])
        p, px, py = (project(H, center + offset) for offset in ([0, 0], [1, 0], [0, 1]))
        if p is None or px is None or py is None:
            return None, info
        singular = np.linalg.svd(np.column_stack((px - p, py - p)), compute_uv=False)
        if (
            error > 2.5
            or singular.min() < 0.45
            or singular.max() > 2.2
            or np.linalg.det(np.column_stack((px - p, py - p))) <= 0
        ):
            return None, info
        try:
            np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None, info
        info.update(
            valid=True,
            reason=None,
            center_scale=round(float(np.sqrt(np.prod(singular))), 4),
        )
        return H, info


def backtrack(rows, direction):
    """Maximum travel against the command on consecutive eight-frame medians."""
    if direction not in ("left", "right") or len(rows) < 16 or len(rows) % 8:
        return None
    positions = []
    for i in range(0, len(rows), 8):
        centers = [row["table_center"] for row in rows[i : i + 8]]
        xs = [c[0] for c in centers if c is not None]
        if len(xs) < 5:
            return None
        positions.append(np.median(xs))
    signed = np.array(positions) * (1 if direction == "right" else -1)
    return float(np.max(np.maximum.accumulate(signed) - signed))


def measure(reference, frames, roi=(0, 0.45, 1, 0.55), direction=None):
    registration = TableRegistration(reference, roi)
    ref_cube = cube(reference)
    if ref_cube is None:
        raise ValueError("Reference must contain one unambiguous red cube")
    height, width = reference.shape[:2]
    rows = []
    for frame in frames:
        H, link = registration.register(frame)
        obj = cube(frame)
        row = dict(
            registration=link,
            center=None,
            area=None,
            table_center=None,
            table_edges=None,
            rejected_size=False,
        )
        if obj is not None:
            center, area, edges = obj
            if H is not None:
                # Large changes after camera scale correction may indicate
                # occlusion, a reflection, or a different red object.
                relative_area = area / (ref_cube[1] * link["center_scale"] ** 2)
                row["rejected_size"] = not 0.35 <= relative_area <= 2.8
                if row["rejected_size"]:
                    rows.append(row)
                    continue
                inverse = np.linalg.inv(H)
                mapped = project(inverse, center)
                if mapped is not None and np.isfinite(mapped).all():
                    row["table_center"] = mapped.tolist()
                    sides = [project(inverse, (x, center[1])) for x in edges]
                    if all(p is not None and np.isfinite(p).all() for p in sides):
                        row["table_edges"] = [float(p[0]) for p in sides]
            row.update(center=center.tolist(), area=int(area))
        rows.append(row)
    if not rows:
        raise ValueError("Empty video")
    # Require a majority of each endpoint window, with at least three samples.
    window = min(8, max(1, len(rows) // 3))
    minimum = max(min(3, window), window // 2 + 1)

    def endpoint(subset, field):
        valid = [r for r in subset if r[field] is not None]
        if len(valid) < minimum:
            return None
        return np.median([r[field] for r in valid], axis=0)

    def delta(field):
        a, b = endpoint(rows[:window], field), endpoint(rows[-window:], field)
        return None if a is None or b is None else (b - a).tolist()

    screen = delta("center")
    table = delta("table_center")

    def offset(subset, field):
        pos = endpoint(subset, field)
        return None if pos is None else (pos - ref_cube[0]).tolist()

    usable = sum(r["table_center"] is not None for r in rows)
    coverage = usable / len(rows)
    areas = [r["area"] for r in rows if r["area"] is not None]
    early_area = [r["area"] for r in rows[:window] if r["area"] is not None]
    late_area = [r["area"] for r in rows[-window:] if r["area"] is not None]
    size_ratio = (
        float(np.median(late_area) / np.median(early_area))
        if len(early_area) >= minimum and len(late_area) >= minimum
        else None
    )
    # A direction verdict requires adequate coverage and a meaningful displacement.
    label = "unavailable"
    if table is not None and coverage >= 0.65:
        label = (
            "right"
            if table[0] > 0.03 * width
            else "left"
            if table[0] < -0.03 * width
            else "stationary"
        )
    # Post-hoc falsifier for a second cube growing beside the first one.
    # Preserve the original center-only verdict for comparison.
    early = endpoint(rows[:window], "table_edges")
    late = endpoint(rows[-window:], "table_edges")
    edge_dx, width_ratio, consistent = None, None, None
    if early is not None and late is not None and early[1] > early[0]:
        edge_dx = (late - early).tolist()
        width_ratio = float((late[1] - late[0]) / (early[1] - early[0]))
        if label != "unavailable":
            sign = {"right": 1, "left": -1, "stationary": 0}[label]
            consistent = 0.8 <= width_ratio <= 1.25 and all(
                sign * dx > 0.03 * width for dx in edge_dx
            )
    # A correct endpoint can hide a long trip in the opposite direction.
    reverse_px = backtrack(rows, direction)
    direct = None
    if reverse_px is not None and consistent is not None:
        direct = label == direction and consistent and reverse_px <= 0.03 * width
    summary = dict(
        frames=len(rows),
        visible=sum(r["center"] is not None for r in rows),
        registered=sum(r["registration"]["valid"] for r in rows),
        usable=usable,
        coverage=coverage,
        rejected_size=sum(r["rejected_size"] for r in rows),
        screen_dx=None if screen is None else screen[0],
        screen_dy=None if screen is None else screen[1],
        table_dx=None if table is None else table[0],
        table_dy=None if table is None else table[1],
        table_edge_dx=edge_dx,
        width_end_over_start=width_ratio,
        translation_consistent=consistent,
        max_backtrack_px=reverse_px,
        direct_translation=direct,
        table_dx_fraction=None if table is None else table[0] / width,
        start_table_offset=offset(rows[:window], "table_center"),
        end_table_offset=offset(rows[-window:], "table_center"),
        start_screen_offset=offset(rows[:window], "center"),
        end_screen_offset=offset(rows[-window:], "center"),
        area_end_over_start=size_ratio,
        area_over_reference_median=None
        if not areas
        else float(np.median(areas) / ref_cube[1]),
        direction=label,
        expected_direction=direction,
        direction_match=None
        if direction is None or label == "unavailable"
        else label == direction,
    )
    return dict(summary=summary, frames=rows)


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--table-roi", nargs=4, type=float, default=(0, 0.45, 1, 0.55))
    parser.add_argument("--directions", nargs="+", choices=["left", "right"])
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    if args.directions and len(args.directions) != len(args.videos):
        parser.error("--directions must have one entry per video")
    reference = cv2.imread(str(args.reference))
    if reference is None:
        parser.error("Cannot read reference image")
    results = {}
    for i, path in enumerate(args.videos):
        direction = args.directions[i] if args.directions else None
        results[str(path)] = measure(
            reference, video_frames(path), args.table_roi, direction
        )
    with args.output.open("x") as out:
        json.dump(results, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
