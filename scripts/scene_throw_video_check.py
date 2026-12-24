"""Audit the two rendered clips. A colour component is not a projectile ID."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


def orange(frame):
    """Same eight-connected colour screen as the earlier orange-rock test."""
    b, g, r = frame.astype(np.int16).transpose(2, 0, 1)
    mask = (r >= 140) & (r - g >= 35) & (g >= 40) & (g - b > 18)
    _, _, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return [
        {"xywh": row[:4].tolist(), "area": int(row[4]), "center": xy.round(2).tolist()}
        for row, xy in zip(stats[1:], centers[1:], strict=True)
        if row[4] >= 6
    ]


def flight():
    gravity, vx, vy, height = 9.81, 6.0, 7.5, 1.5
    apex = vy / gravity
    impact = (vy + math.sqrt(vy**2 + 2 * gravity * height)) / gravity
    return {
        "origin": "release, not clip start",
        "apex_s": apex,
        "apex_height_m": height + vy**2 / (2 * gravity),
        "impact_s": impact,
        "range_m": vx * impact,
        "frame_offsets_at_24fps": [round(24 * t) for t in (apex, impact)],
    }


def audit(root, kind):
    photo = kind == "hy"
    folder = root / kind
    path = folder / "throw.mp4"
    receipt = folder / ("run.json" if photo else "throw-t2v/sample.json")
    run = json.loads(receipt.read_text())
    if run["seed"] != 9017 or len(run["steps"]) != (8 if photo else 4):
        raise ValueError("Unexpected sampling run")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        photo
        and digest != json.loads((folder / "decode.json").read_text())["video_sha256"]
    ):
        raise ValueError("Changed image-conditioned video")
    result = {"video_sha256": digest, "fps": 24, "frames": 0}
    if not photo:
        result["orange_candidates_by_frame"] = []
    reader = cv2.VideoCapture(str(path))
    try:
        if not reader.isOpened() or abs(reader.get(cv2.CAP_PROP_FPS) - 24) > 1e-5:
            raise ValueError("Expected a 24 fps video")
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if frame.shape != ((416, 416, 3) if photo else (288, 512, 3)):
                raise ValueError("Unexpected frame geometry")
            result["frames"] += 1
            if not photo:
                result["orange_candidates_by_frame"].append(orange(frame))
    finally:
        reader.release()
    if result["frames"] != 120:
        raise ValueError("Incomplete or extended clip")
    return result


def main(root):
    results = {kind: audit(root, kind) for kind in ("hy", "film")}
    results["ideal_flight"] = flight()
    counts = [len(x) for x in results["film"]["orange_candidates_by_frame"]]
    results["film"]["frames_with_orange"] = sum(n > 0 for n in counts)
    print(
        "Frames with orange components (not verified tracks):",
        sum(n > 0 for n in counts),
    )
    (root / "video-check.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    main(parser.parse_args().graph)
