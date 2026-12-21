"""Observed motion controls for frozen-feature probes.

These are cross-object image-motion proxies. The footage does not establish
which object is a physical support. Coordinates refer to the first square crop.
Set HY_REAL_6321 and HY_REAL_6322 to the two original MOV paths, or place
IMG_6321.MOV and IMG_6322.MOV in lab/real-videos. No model outputs select cases.
"""

from pathlib import Path
import os
import subprocess

import numpy as np


# Time indices are on the 10 Hz sampling grid after the seek.
CASES = (
    dict(
        id="ninja_moves_6321",
        source="6321",
        start=24.0,
        indices=(0, 1, 2, 3, 14, 15, 16, 17),
        points=[[92, 100], [228, 110]],
        answer=0,
        caption="Carton label versus the ninja's outstretched hand. The carton "
        "stays near its initial image position as the ninja turns.",
    ),
    dict(
        id="carton_moves_6322",
        source="6322",
        start=64.5,
        indices=(0, 1, 2, 3, 17, 18, 19, 20),
        points=[[130, 140], [78, 73]],
        answer=1,
        caption="Carton print versus the ninja's outstretched hand. The carton "
        "moves right while the ninja remains approximately in place.",
    ),
)


def decode_frames(video: Path, start: float, indices: tuple[int, ...]) -> np.ndarray:
    """Read actual frames with FFmpeg autorotation and a fixed portrait crop."""
    if len(indices) != 8 or tuple(sorted(set(indices))) != indices or indices[0] < 0:
        raise ValueError("Expected eight increasing nonnegative sample indices")
    selection = "+".join(f"eq(n\\,{i})" for i in indices)
    filters = (
        f"fps=10,scale=360:640,crop=360:360:0:200,scale=256:256,select={selection}"
    )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(video),
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "8",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(command)
    expected = 8 * 256 * 256 * 3
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} decoded bytes, got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(8, 256, 256, 3).copy()


def real_cases(lab: Path) -> list[dict]:
    """Return two independently selected observed-motion proxy cases."""
    result = []
    for case in CASES:
        source = case["source"]
        default = lab / "real-videos" / f"IMG_{source}.MOV"
        video = Path(os.environ.get(f"HY_REAL_{source}", str(default))).expanduser()
        if not video.is_file():
            raise FileNotFoundError(f"Set HY_REAL_{source} to the original MOV path")
        result.append(
            {
                "id": case["id"],
                "pair": case["id"],
                "group": "real",
                "frames": decode_frames(video, case["start"], case["indices"]),
                "points": [p.copy() for p in case["points"]],
                "answer": case["answer"],
                "caption": case["caption"],
                "source": f"IMG_{source}.MOV",
                "nominal_seconds": [case["start"] + i / 10 for i in case["indices"]],
            }
        )
    return result
