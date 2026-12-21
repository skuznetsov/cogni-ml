"""Controlled rotations of masked photographic crops around two fixed pins.

The masks describe visible silhouettes or the rectified carton panel. The
motion is synthetic and does not establish real physical support.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np

ANGLES = (0, 0, 0, 0, 7, 14, 7, 0)

# Coordinates are in the original 192-pixel photographic crops. The ninja
# polygons exclude the background and the adjacent carton.
POSES = (
    (
        "ninja",
        "graph-v9/source/ninja21_048.png",
        [
            (31, 91),
            (48, 75),
            (64, 64),
            (74, 46),
            (87, 37),
            (101, 39),
            (112, 52),
            (113, 66),
            (106, 77),
            (123, 89),
            (147, 99),
            (165, 99),
            (178, 93),
            (182, 100),
            (176, 109),
            (157, 117),
            (136, 118),
            (116, 109),
            (109, 119),
            (112, 135),
            (118, 149),
            (109, 166),
            (94, 175),
            (86, 190),
            (41, 191),
            (36, 172),
            (30, 149),
            (31, 127),
            (26, 112),
        ],
        ((55, 110), (145, 108)),
        (87, 58),
        1,
    ),
    (
        "ninja",
        "graph-v9/source/ninja22_058.png",
        [
            (28, 93),
            (42, 77),
            (57, 65),
            (68, 45),
            (82, 32),
            (96, 31),
            (108, 43),
            (112, 60),
            (105, 73),
            (119, 81),
            (140, 92),
            (158, 93),
            (174, 87),
            (176, 94),
            (167, 104),
            (150, 110),
            (128, 109),
            (111, 103),
            (108, 116),
            (126, 130),
            (141, 137),
            (140, 144),
            (128, 150),
            (112, 149),
            (96, 141),
            (104, 157),
            (108, 176),
            (99, 191),
            (30, 191),
            (23, 171),
            (23, 145),
            (25, 118),
        ],
        ((54, 108), (146, 101)),
        (86, 53),
        -1,
    ),
    (
        "carton",
        "phase-v20/crops/box21_040.png",
        None,
        ((45, 92), (140, 92)),
        (93, 52),
        1,
    ),
    (
        "carton",
        "phase-v20/crops/box22_038.png",
        None,
        ((45, 92), (140, 92)),
        (93, 52),
        -1,
    ),
)


def photo_cases(lab: Path, *, markers: bool = True) -> list[dict]:
    """Return balanced paired clips. Set markers=False for unmarked views."""
    cases = []
    for index, (group, filename, polygon, pins, grab, sign) in enumerate(POSES):
        path = lab / filename
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (192, 192, 3):
            raise ValueError(f"Missing or unexpected photo: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = np.full((192, 192), 255 if polygon is None else 0, np.uint8)
        if polygon is not None:
            cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 255)
        # One common transform applies to the source and all annotations.
        scale = 1.10
        offset = 127.5 - 95.5 * scale
        affine = np.array([[scale, 0, offset], [0, scale, offset]])
        rgb = cv2.warpAffine(image, affine, (256, 256), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpAffine(mask, affine, (256, 256), flags=cv2.INTER_LINEAR)
        alpha = alpha.astype(np.float32)[..., None] / 255
        background = np.full_like(rgb, 128)
        points = [
            [int(round(scale * x + offset)), int(round(scale * y + offset))]
            for x, y in pins
        ]
        gx, gy = grab
        grab_xy = [int(round(scale * gx + offset)), int(round(scale * gy + offset))]
        pair = f"photo-{index:02d}"
        for answer in (0, 1):
            frames = []
            for angle in ANGLES:
                if angle == 0:
                    moved, a = rgb, alpha
                else:
                    rotation = cv2.getRotationMatrix2D(
                        tuple(points[answer]), sign * angle, 1
                    )
                    moved = cv2.warpAffine(
                        rgb, rotation, (256, 256), flags=cv2.INTER_LINEAR
                    )
                    a = cv2.warpAffine(
                        alpha, rotation, (256, 256), flags=cv2.INTER_LINEAR
                    )
                    if a.ndim == 2:
                        a = a[..., None]
                frame = (
                    np.rint(moved * a + background * (1 - a))
                    .clip(0, 255)
                    .astype(np.uint8)
                )
                if markers:
                    for p in points:
                        cv2.circle(frame, tuple(p), 6, (45, 45, 45), -1, cv2.LINE_AA)
                        cv2.circle(frame, tuple(p), 4, (210, 210, 210), -1, cv2.LINE_AA)
                frames.append(frame)
            cases.append(
                dict(
                    id=hashlib.sha256(
                        f"photo-clip-{index}-{answer}".encode()
                    ).hexdigest()[:12],
                    group=group,
                    pair=pair,
                    frames=np.stack(frames),
                    points=points,
                    answer=answer,
                    grab=grab_xy,
                    caption=f"Masked photo crop {filename}",
                    angle_sign=sign,
                )
            )
    return cases


def mounted_cases(lab: Path) -> list[dict]:
    """Add a fixed synthetic rail and brackets to the unmarked photo clips.

    Each pair differs in which bracket has a gap. The continuous bracket
    identifies the rotation center. Brackets remain in front of the photo.
    """
    source = photo_cases(lab, markers=False)
    cases = []
    rail_y = 9
    for row in source:
        points = row["points"]
        answer = row["answer"]
        if min(y for _, y in points) - rail_y < 40:
            raise ValueError("Insufficient room for bracket gaps")
        # Keep the gap away from the rail and pin caps.
        gaps = [(x, (rail_y + y) // 2) for x, y in points]
        frames = []
        for original in row["frames"]:
            frame = original.copy()
            metal = (68, 75, 84)
            cap = (210, 210, 210)
            cv2.rectangle(
                frame,
                (min(p[0] for p in points) - 9, rail_y - 4),
                (max(p[0] for p in points) + 9, rail_y + 4),
                metal,
                -1,
            )
            for i, ((x, y), (_, mid)) in enumerate(zip(points, gaps)):
                if i == answer:
                    cv2.rectangle(frame, (x - 3, rail_y), (x + 3, y), metal, -1)
                else:
                    cv2.rectangle(frame, (x - 3, rail_y), (x + 3, mid - 13), metal, -1)
                    cv2.rectangle(frame, (x - 3, mid + 12), (x + 3, y), metal, -1)
                cv2.circle(frame, (x, y), 6, (45, 45, 45), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 4, cap, -1, cv2.LINE_AA)
            frames.append(frame)
        cases.append(
            dict(
                row,
                id=hashlib.sha256(f"mounted-{row['id']}".encode()).hexdigest()[:12],
                group=row["group"] + "_mount",
                pair=row["pair"] + "-mount",
                frames=np.stack(frames),
                gaps=[list(p) for p in gaps],
                caption=row["caption"] + " with synthetic rail and brackets",
            )
        )
    return cases
