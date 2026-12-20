"""Object coordinates and chronological examples from the two tabletop videos."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OBJECTS = ("ninja", "box")
CLIPS = (21, 22)


def name(row):
    return f"{row['obj']}{row['clip']}_{row['i']:03d}"


def annotations(obj):
    if obj not in OBJECTS:
        raise ValueError("Unknown object")
    p = Path(__file__).with_name(f"qwen_image21_video_{obj}.json")
    result = {}
    for row in json.loads(p.read_text()):
        row["obj"] = obj
        clip, i = row["clip"], row["i"]
        q = np.array(row["quad"], np.float32)
        if (
            clip not in CLIPS
            or not 0 <= i <= {21: 80, 22: 140}[clip]
            or (clip, i) in result
            or row["state"] not in ("clear", "partial", "hidden")
            or q.shape != (4, 2)
            or not np.isfinite(q).all()
            or not cv2.isContourConvex(q)
            or cv2.contourArea(q, oriented=True) <= 100
            or (obj == "ninja" and not -180 <= row["yaw"] <= 180)
        ):
            raise ValueError(f"Bad coordinates: {row}")
        result[clip, i] = row
    return result


def prepare(root, obj):
    out = root / "crops"
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    for (clip, i), row in annotations(obj).items():
        p = root / "raw" / str(clip) / f"{i:03d}.png"
        frame = cv2.imread(str(p))
        if frame is None or frame.shape != (3840, 2160, 3):
            raise ValueError(f"Missing or unexpected frame {p}")
        q = (np.array(row["quad"], np.float32) + 0.5) * 3 - 0.5
        target = np.array([[0, 0], [384, 0], [384, 384], [0, 384]], np.float32) - 0.5
        transform = cv2.getPerspectiveTransform(q, target)
        crop = cv2.warpPerspective(
            frame,
            transform,
            (384, 384),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        rgb = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        with (out / f"{name(row)}.png").open("xb") as f:
            Image.fromarray(rgb).convert("RGBA").save(f, format="PNG")


def sequence(rows):
    a, b, c = rows
    if (
        not a["i"] < b["i"] < c["i"]
        or a["state"] != "clear"
        or c["state"] != "clear"
        or len({(r["clip"], r["obj"]) for r in rows}) != 1
    ):
        raise ValueError("Expected an ordered sequence of the same object and clip")
    return rows


def training(clip):
    """Balance objects and occlusions. Never sample a target from the other movie."""
    if clip not in CLIPS:
        raise ValueError("Invalid clip")
    groups = {}
    for obj in OBJECTS:
        rows = [v for (k, _), v in sorted(annotations(obj).items()) if k == clip]
        for a, b, c in itertools.combinations(rows, 3):
            if a["state"] == "clear" and c["state"] == "clear":
                groups.setdefault((obj, b["state"] != "clear"), []).append(
                    sequence((a, b, c))
                )
    return groups


# Fixed chronological witnesses: earlier memory, intermediate view, withheld view.
# The second clip has no measured full occlusion of the printed panel.
CASES = {
    21: {
        "hand": ("ninja", 68, 72, 78),
        "front": ("ninja", 46, 50, 52),
        "left": ("ninja", 50, 52, 58),
        "blocked": ("box", 44, 53, 65),
        "palm": ("box", 68, 72, 78),
        "panel": ("box", 40, 42, 68),
    },
    22: {
        "carton": ("ninja", 22, 38, 42),
        "back": ("ninja", 60, 66, 72),
        "profile": ("ninja", 68, 74, 78),
        "return": ("ninja", 20, 74, 84),
        "roll": ("box", 27, 30, 38),
        "oblique": ("box", 37, 40, 96),
        "reentry": ("box", 38, 96, 117),
    },
}


def events(clip):
    lookup = {obj: annotations(obj) for obj in OBJECTS}
    return {
        case: sequence(tuple(lookup[obj][clip, i] for i in indices))
        for case, (obj, *indices) in CASES[clip].items()
    }


TURNS = ("front", "left", "back", "profile")


def hold_angle(rows):
    """A counterfactual for turns: keep the last yaw, preserving the skip route."""
    a, b, c = sequence(rows)
    if a["obj"] != "ninja" or b["state"] != "clear":
        raise ValueError("Need two clear ninja observations")
    return a, b, dict(c, yaw=b["yaw"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for obj in OBJECTS:
        prepare(args.root, obj)
