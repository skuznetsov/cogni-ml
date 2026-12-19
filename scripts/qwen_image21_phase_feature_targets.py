"""Encode the same 48 calibration labels used by the RGB objective, offline only."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import mlx.core as mx
import numpy as np

from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_regional import calibration
from qwen_image21_phase_student import digest


def label_hash(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def records(bank):
    rows = json.loads((bank / "rows.json").read_text())
    if len(rows) != 48 or len({r["identity"] for r in rows}) != 48:
        raise ValueError("Expected 48 separate Teacher identities")
    for i, row in enumerate(rows):
        identity = row["identity"]
        if (
            not 0 <= identity < 80
            or (i < 40) != (identity < 72)
            or row["split"] != ("train" if i < 40 else "val")
            or row["key"] != f"c{identity:03d}_0"
        ):
            raise ValueError("Unexpected label ordering or identity split")
    return rows


def encode(cal, bank, root, codec, weights, worker):
    rows = records(bank)
    out = root / codec
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=False)
    _, labels, _ = calibration(cal, bank, codec)
    manifest = []
    inputs = []
    for row, rgb in zip(rows, np.asarray(labels), strict=True):
        path = frames / (row["key"] + ".png")
        bgr = np.rint(rgb[..., ::-1] * 255).astype(np.uint8)
        if not cv2.imwrite(str(path), bgr) or not np.array_equal(
            cv2.imread(str(path)), bgr
        ):
            raise ValueError("Failed to serialize training label")
        inputs.append(path)
        manifest.append(dict(key=row["key"], rgb=label_hash(rgb)))
    subprocess.run([worker, "encode", codec, weights, "192", out, *inputs], check=True)
    for item in manifest:
        path = out / (item["key"] + ".f32")
        read_z(path, CHANNELS[codec])
        item["latent"] = digest(path)
    (out / "targets.json").write_text(json.dumps(manifest, indent=2) + "\n")


def targets(root, codec, bank, labels):
    out = root / codec
    index = out / "targets.json"
    manifest = json.loads(index.read_text())
    values = []
    for row, item, rgb in zip(records(bank), manifest, np.asarray(labels), strict=True):
        path = out / (row["key"] + ".f32")
        if item != dict(key=row["key"], rgb=label_hash(rgb), latent=digest(path)):
            raise ValueError("Mismatched feature target")
        values.append(read_z(path, CHANNELS[codec]))
    return mx.array(np.stack(values)), digest(index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cal", "bank", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("worker", type=Path)
    encode(**vars(p.parse_args()))
