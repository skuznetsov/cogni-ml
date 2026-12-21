"""Measure visible red/blue components against estimated background motion.

Color components are observations and can change identity. Background correction
uses robust image correspondences and is only available across valid links.
Co-motion alone does not establish attachment or physical movement.
"""

import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np


def components(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 55), (12, 255, 255))
    red |= cv2.inRange(hsv, (168, 90, 55), (179, 255, 255))
    blue = cv2.inRange(hsv, (95, 85, 50), (135, 255, 255))
    masks, found = {}, {}
    for name, mask in (("red", red), ("blue", blue)):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        masks[name] = mask
        n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if 25 <= area <= frame.shape[0] * frame.shape[1] * 0.60 and min(w, h) >= 4:
                candidates.append(
                    dict(
                        x=float(centers[i, 0]),
                        y=float(centers[i, 1]),
                        area=int(area),
                        label=i,
                    )
                )
        candidates.sort(key=lambda c: -c["area"])
        if candidates:
            # Median edges across central rows ignore small reflections on the rod.
            label = candidates[0]["label"]
            _, y, _, h, _ = stats[label]
            region = labels[y + h // 4 : y + 3 * h // 4] == label
            region = region[region.any(axis=1)]
            if len(region):
                candidates[0].update(
                    left=float(np.median(region.argmax(axis=1))),
                    right=float(
                        frame.shape[1] - np.median(region[:, ::-1].argmax(axis=1))
                    ),
                )
        found[name] = candidates
    return masks, found


def observation(candidates):
    if not candidates:
        return dict(x=None, y=None, area=0, candidates=0, ambiguous=False)
    first = candidates[0]
    return dict(
        **first,
        candidates=len(candidates),
        ambiguous=len(candidates) > 1 and candidates[1]["area"] >= 0.65 * first["area"],
    )


def background_link(prev, curr, prev_masks, curr_masks):
    """Estimate a prev-to-current similarity transform from non-color features."""
    a = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
    mask_a = cv2.bitwise_not(
        cv2.dilate(prev_masks["red"] | prev_masks["blue"], np.ones((11, 11), np.uint8))
    )
    mask_b = cv2.bitwise_not(
        cv2.dilate(curr_masks["red"] | curr_masks["blue"], np.ones((11, 11), np.uint8))
    )
    mae = float(np.abs(a.astype(np.float32) - b).mean())
    p = cv2.goodFeaturesToTrack(
        a, maxCorners=250, qualityLevel=0.015, minDistance=8, mask=mask_a
    )
    info = dict(
        valid=False,
        matches=0,
        inliers=0,
        gray_mae=round(mae, 2),
        aligned_gray_mae=None,
        possible_scene_change=False,
    )
    matrix = None
    if p is not None and len(p) >= 8:
        q, status, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None)
        if q is not None:
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None)
            if back is not None:
                xy = q[:, 0]
                h, w = b.shape
                inside = (
                    (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
                )
                ix = np.clip(xy[:, 0].astype(int), 0, w - 1)
                iy = np.clip(xy[:, 1].astype(int), 0, h - 1)
                good = (
                    status.ravel().astype(bool) & reverse.ravel().astype(bool) & inside
                )
                good &= (np.linalg.norm(back[:, 0] - p[:, 0], axis=1) < 1.5) & (
                    mask_b[iy, ix] != 0
                )
                src, dst = p[good, 0], q[good, 0]
                info["matches"] = len(src)
                if len(src) >= 8:
                    matrix, inliers = cv2.estimateAffinePartial2D(
                        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0
                    )
                    if matrix is not None and inliers is not None:
                        keep = inliers.ravel().astype(bool)
                        info["inliers"] = int(keep.sum())
                        spread = (
                            np.ptp(src[keep], axis=0) if keep.any() else np.zeros(2)
                        )
                        scale = float(np.linalg.norm(matrix[:, 0]))
                        info["valid"] = bool(
                            keep.sum() >= 8
                            and keep.mean() >= 0.55
                            and spread[0] >= w * 0.3
                            and spread[1] >= h * 0.3
                            and 0.85 <= scale <= 1.18
                        )
    if info["valid"]:
        h, w = b.shape
        aligned = cv2.warpAffine(a, matrix, (w, h))
        overlap = cv2.warpAffine(mask_a, matrix, (w, h), flags=cv2.INTER_NEAREST)
        overlap = (overlap != 0) & (mask_b != 0)
        if overlap.any():
            residual = float(np.abs(aligned.astype(np.float32) - b)[overlap].mean())
            info["aligned_gray_mae"] = round(residual, 2)
    info["possible_scene_change"] = bool(
        (not info["valid"] and mae > 30)
        or (info["aligned_gray_mae"] is not None and info["aligned_gray_mae"] > 25)
    )
    return (matrix if info["valid"] else None), info


def summarize(rows, name):
    usable = [
        (i, row[name])
        for i, row in enumerate(rows)
        if row[name]["x"] is not None and not row[name]["ambiguous"]
    ]
    result = dict(
        visible=sum(r[name]["x"] is not None for r in rows),
        usable=len(usable),
        frames=len(rows),
        jumps=sum(r[name]["jump"] for r in rows),
        ambiguous=sum(r[name]["ambiguous"] for r in rows),
        raw_dx=None,
        corrected_dx=None,
    )
    if not rows:
        return result
    n = min(8, max(1, len(rows) // 3))
    early = [v for i, v in usable if i < n]
    late = [v for i, v in usable if i >= len(rows) - n]
    minimum = min(3, n)
    if len(early) >= minimum and len(late) >= minimum:
        result["raw_dx"] = round(
            float(
                np.median([v["x"] for v in late]) - np.median([v["x"] for v in early])
            ),
            2,
        )
        if all(v["corrected_x"] is not None for v in early + late):
            result["corrected_dx"] = round(
                float(
                    np.median([v["corrected_x"] for v in late])
                    - np.median([v["corrected_x"] for v in early])
                ),
                2,
            )
    return result


def geometry(row):
    red, blue = row["red"], row["blue"]
    if any(obj["ambiguous"] or "left" not in obj for obj in (red, blue)):
        return None
    width = np.mean([obj["right"] - obj["left"] for obj in (red, blue)])
    gap = blue["left"] - red["right"]
    return dict(gap=gap, mean_width=float(width), gap_over_width=float(gap / width))


def summarize_geometry(rows):
    result = {}
    for key, window in (("start", rows[:8]), ("end", rows[-8:])):
        values = [r["geometry"] for r in window if r["geometry"] is not None]
        result[key] = (
            {k: float(np.median([r[k] for r in values])) for k in values[0]}
            if len(values) >= 3
            else None
        )
    return result


def measure(frames):
    rows = []
    prev = prev_masks = None
    transform = np.eye(3)
    for frame in frames:
        masks, found = components(frame)
        link = None
        if prev is not None:
            matrix, link = background_link(prev, frame, prev_masks, masks)
            if matrix is None or transform is None:
                transform = None
            else:
                transform = np.vstack((matrix, [0, 0, 1])) @ transform
        background_center = None
        if transform is not None:
            center = np.array([frame.shape[1] / 2, frame.shape[0] / 2, 1])
            displaced = transform @ center
            background_center = [round(float(x), 2) for x in displaced[:2] - center[:2]]
        row = dict(background=link, background_center_dxdy=background_center)
        for name in ("red", "blue"):
            item = observation(found[name])
            item["jump"] = False
            if rows and item["x"] is not None and rows[-1][name]["x"] is not None:
                old = rows[-1][name]
                item["jump"] = bool(
                    np.hypot(item["x"] - old["x"], item["y"] - old["y"]) > 50
                )
            item["corrected_x"] = None
            if item["x"] is not None and transform is not None:
                point = np.linalg.solve(transform, [item["x"], item["y"], 1])
                item["corrected_x"] = round(float(point[0]), 2)
            row[name] = item
        row["geometry"] = geometry(row)
        rows.append(row)
        prev, prev_masks = frame, masks
    if not rows:
        raise ValueError("Empty video")
    return dict(
        summary={name: summarize(rows, name) for name in ("red", "blue")},
        geometry=summarize_geometry(rows),
        background_end_dxdy=rows[-1]["background_center_dxdy"],
        invalid_background_links=sum(
            r["background"] is not None and not r["background"]["valid"] for r in rows
        ),
        possible_scene_changes=sum(
            r["background"] is not None and r["background"]["possible_scene_change"]
            for r in rows
        ),
        frames=rows,
    )


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    try:
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape != (288, 512, 3):
                raise ValueError(f"{path}: unexpected frame shape {frame.shape}")
            count += 1
            if count > 120:
                raise ValueError(f"{path}: more than 120 frames")
            yield frame
        if count != 120:
            raise ValueError(f"{path}: expected 120 frames, got {count}")
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--step", default="step4")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (
        not re.fullmatch(r"step[0-9]+", args.step)
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in args.keys)
        or len(set(args.keys)) != len(args.keys)
    ):
        p.error("Use unique simple keys and a step number")
    output = args.output or args.directory / "film" / f"motion.{args.step}.json"
    if output.exists():
        raise FileExistsError(output)
    results = {}
    for key in args.keys:
        path = args.directory / "film" / f"{key}.{args.step}" / "preview.mp4"
        results[key] = measure(video_frames(path))
    with output.open("x") as f:
        json.dump(results, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(output)


if __name__ == "__main__":
    main()
