"""Evaluate layer readouts against decoded, tabletop-relative trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hy_box_motion_readout import decoded_x

TASKS = ("heading", "velocity", "hold", "path")
SEEDS = (9017, 35161, 52489)


def image_contrast(root, seed, block, hashes):
    def load(arm):
        path = root / f"seed{seed}" / arm / f"s1-b{block:02d}.npy"
        words = np.load(path, allow_pickle=False)
        if (
            words.shape != (1, 4320, 2048)
            or words.dtype != np.int16
            or hashlib.sha256(words.tobytes()).hexdigest()
            != hashes[seed, arm][str(block)]
        ):
            raise ValueError(f"Invalid post-FFN image state: {path}")
        # The high 16 bits of each FP32 word are the original BF16 bits.
        return (
            (words.view(np.uint16).astype(np.uint32) << 16)
            .view(np.float32)
            .reshape(30, -1)
        )

    return load("right") - load("left")


def contrast_alignment(a, b):
    def cosine(u, v):
        scale = np.linalg.norm(u) * np.linalg.norm(v)
        if not np.isfinite(scale) or not scale:
            return None
        return float(np.vdot(u, v) / scale)

    u, v = a - a.mean(0), b - b.mean(0)
    return dict(
        raw=cosine(a, b), dynamic=cosine(u, v), reversed_time=cosine(u, v[::-1])
    )


def path_features(x):
    """30 four-frame medians at 24 fps. A hold is local to the last second."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (30,) or not np.isfinite(x).all():
        raise ValueError("Expected all 30 tracked time bins")
    x = x - x[0]
    speed = (x[3:] - x[:-3]) * 2
    mid = float(np.median(x[10:13]))
    tail = float(np.ptp(x[-6:]))
    return dict(
        at_2s=mid,
        heading=int(np.sign(mid)) if abs(mid) >= 16 else 0,
        tail_range=tail,
        hold=tail <= 16,
        peak_speed=float(np.max(abs(speed))),
        first_2s_speed=float(np.mean(abs(speed[:10]))),
        min_dx=float(x.min()),
        max_dx=float(x.max()),
        last_bin=float(x[-1]),
    )


def assess(x, truth, similarity):
    x, truth = (np.asarray(t, dtype=np.float64) for t in (x, truth))
    pred, actual = path_features(x), path_features(truth)
    err = x - x[0] - (truth - truth[0])
    v = float(np.sqrt(np.mean((2 * (err[3:] - err[:-3])) ** 2)))
    r = float(np.sqrt(np.mean(err**2)))
    valid = bool(np.median(similarity) >= 0.3 and np.ptp(x) >= 32)
    return dict(
        heading=valid and pred["heading"] == actual["heading"] != 0,
        velocity=valid and v <= 24,
        hold=valid
        and pred["hold"] == actual["hold"]
        and abs(pred["tail_range"] - actual["tail_range"]) <= 16,
        path=valid and r <= 16,
        velocity_rmse=v,
        path_rmse=r,
        tail_range=pred["tail_range"],
    )


def paired_projection(left, right):
    """First-step right-minus-left alignment after removing the temporal mean."""
    delta = right - left
    delta -= delta.mean(axis=2, keepdims=True)
    values = delta.reshape(-1, np.prod(delta.shape[2:]))
    target = values[-1]
    norm = np.linalg.norm(target)
    if not norm or not np.isfinite(values).all():
        raise ValueError("Invalid terminal contrast")
    p = values @ target / norm**2
    cosine = p * norm / np.maximum(np.linalg.norm(values, axis=1), 1e-12)
    return dict(
        projection=p.reshape(-1, 2).tolist(), cosine=cosine.reshape(-1, 2).tolist()
    )


def suffix_start(passes):
    """First block of an unbroken passing suffix, or None if the last fails."""
    failed = np.flatnonzero(~np.asarray(passes, dtype=bool))
    start = int(failed[-1] + 1) if len(failed) else 0
    return start if start < len(passes) else None


def score(root, readouts):
    curves, labels, measured = {}, {}, {}
    with readouts.open() as file:
        for line in file:
            row = json.loads(line)
            if row["kind"] not in ("final_grid_control", "layer"):
                continue
            key = row["seed"] + "/" + row["arm"]
            if row["kind"] == "final_grid_control":
                labels[key] = row["decoded_x_px"]
                measured[key] = assess(row["x_px"], labels[key], row["similarity"])
                continue
            k = (key, row["step"], row["phase"], row["layer"])
            if k in curves:
                raise ValueError("Duplicate layer")
            curves[k] = assess(row["x_px"], labels[key], row["similarity"])
    if not all(m[t] for m in measured.values() for t in TASKS):
        raise ValueError("Final grid calibration failed")
    contrast, hashes = {}, {}
    for seed in SEEDS:
        folder = root / f"seed{seed}"
        run = json.loads((folder / "run.json").read_text())
        pair = []
        for arm in ("left", "right"):
            for step, receipt in enumerate(run["arms"][arm]["steps"], 1):
                with np.load(folder / arm / f"step{step}.npz") as f:
                    if str(f["sha256"]) != receipt["sha256"]:
                        raise ValueError("Trace digest mismatch")
                    if step == 1:
                        pair.append(f["clean"])
                        hashes[seed, arm] = json.loads(str(f["states"]))
        contrast[seed] = paired_projection(*pair)
    if len(labels) != 6 or len(curves) != 6 * 8 * 2 * 54:
        raise ValueError("Expected six complete traces")
    alignments = {s: [] for s in SEEDS[1:]}
    for block in range(54):
        donor = image_contrast(root, SEEDS[0], block, hashes)
        for seed, rows in alignments.items():
            rows.append(
                contrast_alignment(donor, image_contrast(root, seed, block, hashes))
            )
    thresholds, counts = {}, {}
    for phase in ("post_attention", "post_ffn"):
        thresholds[phase], counts[phase] = {}, {}
        for task in TASKS:
            ok = np.array(
                [
                    [
                        [curves[key, step, phase, i][task] for i in range(54)]
                        for step in range(1, 9)
                    ]
                    for key in labels
                ]
            )
            counts[phase][task] = ok.sum(0).tolist()
            thresholds[phase][task] = {
                key: [suffix_start(row) for row in grid]
                for key, grid in zip([*labels, "all"], [*ok, ok.all(0)], strict=True)
            }
    return dict(
        controls=measured,
        truth={key: path_features(x) for key, x in labels.items()},
        first_step=contrast,
        post_ffn_alignment=alignments,
        passing_counts=counts,
        suffix_start=thresholds,
    )


def transfers(root):
    results = {}
    for path in sorted(root.glob("seed*/*/decoded/motion.json")):
        info = json.loads(path.read_text())
        case = info["case"]
        x = decoded_x(path)
        results[case["operation"]] = dict(
            seed=case["seed"],
            arm=case["arm"],
            summary=info["summary"],
            measured=path_features(x),
            x_px=(x - x[0]).tolist(),
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("readouts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--transfers", type=Path)
    p.add_argument("--confirmation", type=Path)
    args = p.parse_args()
    data = score(args.root, args.readouts)
    if args.transfers:
        data["transfers"] = transfers(args.transfers)
        if set(data["transfers"]) != {"flip", "half_time", "contrast", "late_contrast"}:
            raise ValueError("Expected all four decoded transfers")
    if args.confirmation:
        extra = transfers(args.confirmation)
        if len(extra) != 1 or not next(iter(extra)).startswith("flip_b"):
            raise ValueError("Expected one separate block confirmation")
        data.setdefault("transfers", {}).update(extra)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
