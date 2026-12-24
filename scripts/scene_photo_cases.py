"""Registered photo crops and independent, manually read correspondences for drag tests."""

import hashlib
import json
from pathlib import Path
import io
import subprocess
from zipfile import ZipFile

import cv2

from scene_pivot_trace import digest, save

MIDDLE = "https://vision.middlebury.edu/flow/data/"
COMMONS = "https://commons.wikimedia.org/wiki/File:"
CC = "https://creativecommons.org/licenses/by-sa/4.0/"
# x, y, width. Within each sequence only the crop origin changes, following
# background features. Nothing here is registered to a moving landmark.
CROPS = {
    "throw1": ("stone1.png", 80, 150, 800),
    "throw2": ("stone2.png", 80, 158, 800),
    "throw3": ("stone3.png", 80, 156, 800),
    "lift1": ("stone-lift-01.jpg", 30, 92, 452),
    "lift2": ("stone-lift-02.jpg", 13, 99, 452),
    "lift3": ("stone-lift-03.jpg", 29, 99, 452),
    "lift4": ("stone-lift-04.jpg", 27, 103, 452),
    "car1": ("car1.png", 70, 0, 480),
    "car2": ("car2.png", 70, 0, 480),
    "dog1": ("dog1.png", 145, 0, 480),
    "dog2": ("dog2.png", 153, 0, 480),
}


def commons_files():
    for i in range(1, 4):
        yield f"stone{i}.png", f"Stone_throw_{i}_of_3.png", "RickyBennison"
    for i in range(1, 5):
        yield (
            f"stone-lift-{i:02}.jpg",
            f"Idoia_Etxeberria_Ikutza_-_herri_kirolak_-_{i:02}.jpg",
            "Jarek Tuszyński",
        )


def credits():
    items = [
        dict(
            name=name.replace("_", " ") + " (cropped, resized)",
            url=COMMONS + name,
            author=author,
            license="CC BY-SA 4.0",
            license_url=CC,
        )
        for _, name, author in commons_files()
    ]
    items.append(
        dict(
            name="MiniCooper and DogDance, frames 07 and 14 (cropped, resized)",
            url=MIDDLE,
            author="Middlebury Optical Flow Evaluation",
            license="Dataset page",
            license_url=MIDDLE,
        )
    )
    return items


def fetch(folder):
    """Optional download. Only copy the four specified archive members."""
    folder.mkdir(exist_ok=True, parents=True)

    def get(url):
        return subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "120",
                "-A",
                "SceneLabResearch/0.1 (local photo analysis)",
                url,
            ]
        )

    for local, name, _ in commons_files():
        p = folder / local
        if not p.exists():
            h = hashlib.md5(name.encode(), usedforsecurity=False).hexdigest()
            key = f"{h[0]}/{h[:2]}/{name}"
            if name.endswith(".jpg"):
                key = f"thumb/{key}/500px-{name}"
            p.write_bytes(get("https://upload.wikimedia.org/wikipedia/commons/" + key))
    missing = {
        folder / f"{key}{i}.png": f"other-data/{seq}/frame{frame}.png"
        for key, seq in [("car", "MiniCooper"), ("dog", "DogDance")]
        for i, frame in [(1, "07"), (2, "14")]
        if not (folder / f"{key}{i}.png").exists()
    }
    if missing:
        with ZipFile(io.BytesIO(get(MIDDLE + "comp/zip/other-color-allframes.zip"))) as archive:
            for out, name in missing.items():
                out.write_bytes(archive.read(name))


def prepare(root, sources):
    frames = root / "frames"
    frames.mkdir(parents=True)
    expected = json.loads(Path(__file__).with_name("scene_photo_sources.json").read_text())
    for name, (filename, x, y, side) in CROPS.items():
        p = root / "sources" / filename
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected[filename]:
            raise ValueError(f"Photo changed, recheck registration and labels: {filename}")
        frame = cv2.imread(str(p))
        square = frame[y : y + side, x : x + side] if frame is not None else None
        if square is None or square.shape != (side, side, 3):
            raise ValueError(filename)
        normalized = cv2.resize(
            square,
            (512, 512),
            interpolation=cv2.INTER_AREA if side > 512 else cv2.INTER_CUBIC,
        )
        if not cv2.imwrite(str(frames / (name + ".png")), normalized):
            raise OSError(name)
    images = {k: digest(frames / (k + ".png")) for k in sorted(sources)}
    save(root / "design.json", dict(images=images))
    save(
        root / "references.json",
        {k: digest(frames / (k + ".png")) for k in sorted(set(CROPS) - set(sources))},
    )
    save(
        root / "images.json",
        [dict(id=k, pose=str((frames / (k + ".png")).resolve())) for k in images],
    )


# Approximate tracks in registered 512 px photos, read before prediction.
# Rows are (x0,y0,x1,y1). Pins measure drift, never inputs to the readout.
THROW_PINS = [(44, 293), (317, 339), (401, 235), (338, 392)]
LIFT_PINS = [(68, 148), (357, 28), (74, 397), (410, 85)]
PAIRS = {
    "throw1": (
        "throw2",
        {
            "Free palm": (269, 259, 249, 338),
            "Free elbow": (216, 275, 237, 311),
            "Ear": (143, 274, 201, 250),
            "Shirt crest": (169, 308, 224, 296),
            "Stone": (117, 290, 183, 260),
            "Throwing wrist": (114, 305, 182, 278),
            "Throwing elbow": (99, 344, 158, 311),
            "Front knee": (210, 411, 251, 410),
        },
        THROW_PINS,
    ),
    "throw2": (
        "throw3",
        {
            "Throwing wrist": (182, 278, 346, 253),
            "Stone": (183, 260, 444, 156),
            "Throwing elbow": (158, 311, 306, 262),
            "Free palm": (249, 338, 156, 347),
            "Free elbow": (237, 311, 180, 308),
            "Front knee": (251, 410, 251, 392),
        },
        THROW_PINS,
    ),
    "lift1": (
        "lift2",
        {
            "Near palm": (327, 244, 389, 271),
            "Elbow": (226, 267, 290, 316),
            "Shoulder": (176, 199, 208, 271),
            "Ear": (190, 122, 214, 196),
            "Stone rim center": (404, 244, 359, 230),
            "Red mark": (231, 318, 225, 348),
            "Knee": (265, 449, 293, 464),
        },
        LIFT_PINS,
    ),
    "lift2": (
        "lift3",
        {
            "Near palm": (389, 271, 310, 111),
            "Elbow": (290, 316, 237, 206),
            "Shoulder": (208, 271, 151, 228),
            "Ear": (214, 196, 127, 166),
            "Stone rim center": (359, 230, 281, 104),
            "Red mark": (225, 348, 242, 287),
            "Knee": (293, 464, 308, 462),
        },
        LIFT_PINS,
    ),
    "lift3": (
        "lift4",
        {
            "Near palm": (310, 111, 329, 227),
            "Elbow": (237, 206, 243, 240),
            "Shoulder": (151, 228, 172, 205),
            "Ear": (127, 166, 131, 144),
            "Stone rim center": (281, 104, 201, 65),
            "Rim corner": (330, 104, 234, 38),
            "Knee": (308, 462, 285, 446),
        },
        LIFT_PINS,
    ),
    "car1": (
        "car2",
        {
            "Near palm": (188, 316, 242, 381),
            "Elbow": (100, 307, 170, 335),
            "Ear": (155, 166, 197, 198),
            "Hatch badge": (232, 308, 282, 372),
            "Hatch tip": (206, 369, 278, 434),
            "Glass corner": (311, 276, 342, 324),
            "Far hand": (168, 288, 234, 302),
        },
        [(340, 377), (308, 422), (390, 263), (400, 204), (28, 109)],
    ),
    "dog1": (
        "dog2",
        {
            "Hand at paw": (317, 216, 336, 232),
            "Dog crown": (268, 144, 274, 172),
            "Dog rump": (249, 401, 173, 410),
            "Rear paw": (233, 473, 156, 501),
            "Other rear paw": (302, 465, 261, 504),
            "Head": (339, 70, 366, 56),
        },
        [(160, 285), (120, 373), (348, 433), (96, 454)],
    ),
}

GESTURES = [
    ("arm", "Pull the outstretched hand down", "throw1", "Free palm"),
    ("hold", "Move the wrist while holding the stone", "throw1", "Throwing wrist"),
    ("release", "Extend the throwing arm and release", "throw2", "Throwing wrist"),
    ("squat", "Change grip and bend the knees", "lift1", "Near palm"),
    ("lift", "Lift the cylinder by its rim", "lift2", "Stone rim center"),
    ("roll", "Roll the cylinder toward the shoulder", "lift3", "Stone rim center"),
    ("hatch", "Push the hatch closed", "car1", "Near palm"),
    ("paw", "Guide the dog by the forepaw", "dog1", "Hand at paw"),
]


def case_rows():
    for key, title, source, handle in GESTURES:
        after, marks, fixed = PAIRS[source]
        x, y, u, v = marks[handle]
        points = [
            dict(name=k, xy=list(coords[:2]), end=list(coords[2:]), role="mobile")
            for k, coords in marks.items()
            if k != handle
        ]
        points.extend(
            dict(name=f"Anchor {i + 1}", xy=[a, b], end=[a, b], role="fixed")
            for i, (a, b) in enumerate(fixed)
        )
        yield dict(
            id=key,
            title=title,
            source=f"frames/{source}.png",
            after=f"frames/{after}.png",
            handle=handle,
            grip=[x, y],
            drag=[u - x, v - y],
            points=points,
        )
