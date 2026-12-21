"""Generate source-only joint probes for three procedural connection types."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from hy_pivot_inputs import query
from qwen4_drag_kin_scenes import make_training
from qwen4_drag_mechanisms import MECHANISMS, make_mechanism


def panel_row(kind, split, index, scene):
    joints = scene["joints"]
    center = joints[{"seesaw": 0, "slider": 2, "two_link_arm": 1}[kind]]
    # The two additional sites only enter the within-arm comparison.
    extra = joints[[0, 2]] if kind == "two_link_arm" else np.stack([center, center])
    return kind, split, index, scene["image"], center, extra


def joint_panel():
    for kind in MECHANISMS:
        for split, indices in (("reference", range(24)), ("repeat", range(1000, 1024))):
            for index in indices:
                scene = make_mechanism(kind, index)
                yield panel_row(kind, split, index, scene)
    for kind_index, kind in enumerate(MECHANISMS, start=1):
        for index in range(12):
            scene = make_training(kind_index, index, "val")
            yield panel_row(kind, "transfer", index, scene)


def generate(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    frames = root / "frames"
    frames.mkdir()
    queries, labels, sites = {}, [], {}
    for kind, split, index, image, joint, extra in joint_panel():
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError("Expected a 512x512 RGB source")
        small = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        grab = (np.asarray(joint, dtype=float) / 2).tolist()
        if np.shape(grab) != (2,) or not np.all(
            (np.asarray(grab) >= 0) & (np.asarray(grab) < 256)
        ):
            raise ValueError("Joint outside image")
        request = query(small, grab, frames)
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[
            :16
        ]
        if key in queries:
            raise ValueError("Duplicate query")
        queries[key] = request
        sites[key] = (extra.astype(float) / 2).tolist()
        labels.append(dict(key=key, kind=kind, split=split, index=index))
    for name, data in (
        ("queries", dict(sorted(queries.items()))),
        ("labels", labels),
        ("sites", sites),
    ):
        (root / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(f"{len(labels)} labeled joint probes; {len(queries)} unique requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    generate(parser.parse_args().root)
