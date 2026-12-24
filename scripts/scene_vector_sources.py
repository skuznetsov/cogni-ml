"""Rebuild registered evaluation crops from six pinned photographic sources."""

import hashlib
from pathlib import Path
import subprocess

import cv2
import numpy as np

from scene_pivot_trace import digest

MANIFEST = Path(__file__).with_name("scene_vector_photos.json")
SKIP = {0: (700, 294), 25: (687, 289), 41: (681, 286), 60: (678, 284), 78: (662, 282)}


def originals(root, data, fetch=False):
    folder = root / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    for name, item in data["originals"].items():
        dest = folder / name
        if fetch and not dest.exists():
            raw = subprocess.check_output(
                ["curl", "-fsSL", "--retry", "2", "--max-time", "120", item["url"]]
            )
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(f"Changed download {name}")
            dest.write_bytes(raw)
        if digest(dest) != item["sha256"]:
            raise ValueError(f"Changed raw file {name}")
    return folder


def frames(raw):
    # Vertical shift read on the mirror and wall sign, before cropping.
    for i, (t, y) in enumerate(((19, 0), (23, 8))):
        pixels = subprocess.check_output(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-ss",
                str(t),
                "-i",
                raw / "arm.mp4",
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ]
        )
        bgr = cv2.imdecode(np.frombuffer(pixels, np.uint8), cv2.IMREAD_COLOR)
        yield (
            f"arm{i}",
            cv2.resize(bgr[y : y + 220, 45:265], (512, 512), interpolation=cv2.INTER_LANCZOS4),
        )

    # Similarity transform from 336 static SIFT inliers. Pad missing field
    # of view with black. No scored point lies in those unobserved bands.
    match = np.array(
        [
            [0.971973819, -0.0128474526, -6.03411941],
            [0.0128474526, 0.971973819, 215.41531],
            [0, 0, 1.0],
        ]
    )
    origin = np.array([[1, 0, 117], [0, 1, -85], [0, 0, 1]])
    for i, m in enumerate((origin, match @ origin)):
        yield (
            f"atlas{i}",
            cv2.warpAffine(
                cv2.imread(str(raw / f"atlas{i}.jpg")),
                m[:2].astype(float),
                (512, 512),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            ),
        )

    # Registered Basque lifting photos.
    yield from lift(raw)

    # Zero-based decode order. Crop origins follow the distant treeline.
    capture = cv2.VideoCapture(str(raw / "skip.webm"))
    try:
        for i in range(max(SKIP) + 1):
            ok, bgr = capture.read()
            if not ok:
                raise ValueError("Missing throw frame")
            if i in SKIP:
                x, y = SKIP[i]
                yield (
                    f"skip{i}",
                    cv2.resize(
                        bgr[y : y + 300, x : x + 300], (512, 512), interpolation=cv2.INTER_CUBIC
                    ),
                )
    finally:
        capture.release()


def prepare(root, data):
    raw = originals(root, data)
    folder = root / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    written = set()
    for name, frame in frames(raw):
        ok, encoded = cv2.imencode(".png", frame)
        if not ok or hashlib.sha256(encoded).hexdigest() != data["frames"][name]:
            raise ValueError(f"Changed crop or media codec for {name}")
        (folder / f"{name}.png").write_bytes(encoded)
        written.add(name)
    if written != set(data["frames"]):
        raise ValueError("Incomplete frame set")


def lift(raw):
    # Similarity fit on static background features. After -> before, original scans.
    m = np.array(
        [[1.0090312851, -0.0979310749, 367.4970293], [0.0979310749, 1.0090312851, -330.2928457]]
    )
    for i, name in enumerate(("224.jpg", "223.jpg")):
        img = cv2.imread(str(raw / name))
        if i:
            img = cv2.warpAffine(img, m, (2897, 4221), borderValue=(255, 255, 255))
        yield (
            f"lift{i}",
            cv2.resize(img[664 : 664 + 2897, :2897], (512, 512), interpolation=cv2.INTER_AREA),
        )
