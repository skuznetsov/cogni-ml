"""Extract the new typed training set and check all previous mechanism witnesses."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from qwen4_drag_kin_scenes import crowded, make_training
from qwen4_drag_kin_solver import solve
from qwen4_drag_mechanisms import MECHANISMS, make_mechanism
from qwen4_drag_train import compact, load_tap, relative, representation

KINDS = ("free", "hinge", "rail", "arm")


def masses(ids):
    return np.stack((ids == 1, ids == 2), axis=-3).astype(np.float32)


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def verify_previous(old):
    rows = json.loads((old / "images.json").read_text())
    fingerprints = set()
    with np.load(old / "mechanisms.npz") as z:
        data = dict(z)
    joints = []
    worst = 0.0
    for i, row in enumerate(rows):
        name = row["category"]
        kind = MECHANISMS.index(name) + 1
        case = make_mechanism(name, int(row["id"].rsplit("-", 1)[-1]))
        if row["id"] != data["ids"][i] or not np.array_equal(
            case["image"], cv2.imread(row["pose"])[:, :, ::-1]
        ):
            raise ValueError("held-out image mismatch")
        for key in ("point", "drag", "part_ids", "flow", "anchor_mask", "object_mask"):
            np.testing.assert_array_equal(data[key][i], case[key])
        w = masses(case["part_ids"])
        for p, v, y in zip(case["point"], case["drag"], case["flow"]):
            worst = max(
                worst, float(np.abs(solve(kind, case["joints"], w, p, v) - y).max())
            )
        joints.append(case["joints"])
        fingerprints.add(digest(case["image"]))
    if len(fingerprints) != 72 or worst > 0.002:
        raise ValueError(f"unexpected held-out set or solver error {worst}")
    print(
        f"Verified 72 prior sources and 288 gestures. Max solver oracle difference {worst:.7g} px.",
        flush=True,
    )
    return np.stack(joints), fingerprints


def prepare(base, old, out, vision, model, augment=False):
    _, seen = verify_previous(old)
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels = {key: [] for key in ("kind", "point", "part_ids", "joints")}
    rows = []

    def inputs():
        for split, count in (("train", 192), ("val", 24)):
            for index in range(count):
                for kind, category in enumerate(KINDS):
                    yield (
                        split,
                        kind,
                        f"{split}-{category}-{index:03}",
                        make_training(kind, index, split),
                    )
        if augment:
            for split, count in (("train", 96), ("val", 12)):
                for kind, factor in enumerate((4, 1, 1, 2)):
                    for index in range(count * factor):
                        yield (
                            split,
                            kind,
                            f"{split}-extra-{KINDS[kind]}-{index:03}",
                            crowded(kind, index, split),
                        )

    for split, kind, key, case in inputs():
        fingerprint = digest(case["image"])
        if fingerprint in seen:
            raise ValueError("duplicate train, validation or test raster")
        seen.add(fingerprint)
        path = out / "images" / (key + ".png")
        if not cv2.imwrite(str(path), case["image"][:, :, ::-1]):
            raise OSError(path)
        rows.append(dict(id=key, category=KINDS[kind], pose=str(path), split=split))
        for label in labels:
            labels[label].append(kind if label == "kind" else case[label])
    np.savez(out / "labels.npz", **labels)
    extract(base, out, vision, model, rows)


def extract(base, out, vision, model, rows):
    path = out / "images.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"Prepared {len(rows)} distinct inputs", flush=True)
    with (out / "vision.jsonl").open("w") as fp:
        subprocess.run(
            [vision, model, path, out / "taps", "--stop-at", "5"], stdout=fp, check=True
        )
    timings = [json.loads(s) for s in (out / "vision.jsonl").read_text().splitlines()][
        1:
    ]
    if [r["id"] for r in timings] != [r["id"] for r in rows] or any(
        r["grid"] != [32, 32] for r in timings
    ):
        raise ValueError("incomplete block 5 extraction")
    basis = np.load(base / "basis.npy")
    features = np.lib.format.open_memmap(
        out / "features.npy", mode="w+", dtype=np.float32, shape=(len(rows), 56, 32, 32)
    )
    for i, row in enumerate(rows):
        raw = load_tap(out / "taps" / (row["id"] + ".layer5.f32"))
        features[i] = np.concatenate((compact(raw, basis), relative(raw)))
    features.flush()
    (out / "representation.txt").write_text(representation(base) + "+relative-28")
    print("Block-5 features ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "previous", "output", "vision", "model"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    prepare(
        args.base,
        args.previous,
        args.output.resolve(),
        args.vision,
        args.model,
        args.augment,
    )
