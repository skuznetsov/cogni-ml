"""Generate source-only Qwen pose teachers on the training identities."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_feature_teacher import field_loss
from qwen_image21_phase_fit import read_z
from qwen_image21_phase_lbfgs import minimize as minimize_active
from qwen_image21_phase_student import digest
from qwen_image21_phase_refine import contrast
from qwen_image21_phase_rotation import rotate_canvas
from qwen_image21_pose_student import checked_rows, crop, load, predict


def schedule(root, count, offset=0):
    if (
        type(count) is not int
        or type(offset) is not int
        or count < 1
        or offset < 0
        or offset + count > 64
    ):
        raise ValueError("Expected a nonempty slice of the 64 training identities")
    rows = checked_rows(root, False)
    train = {r["key"]: r for r in rows if r["split"] == "train"}
    return [train[f"p{i:03}_d{i % 4}"] for i in range(offset, offset + count)]


def alignment(row):
    a, b = row["a"], row["b"]
    if row["rotation"] == 90:
        # The image-boundary rotation maps the pivot to (192 - ay, ax).
        return b["x"] - (192 - a["y"]), b["y"] - a["x"]
    if row["rotation"] == 0:
        return b["x"] - a["x"], b["y"] - a["y"]
    raise ValueError("Unsupported rotation")


def window(row):
    y, x = crop(row["b"])
    active = np.zeros((12, 12), dtype=bool)
    active[y : y + 8, x : x + 8] = True
    return active


def minimize(objective, start, active, budget):
    """Use the phase solver with no auxiliary inequality constraints."""
    result, report = minimize_active(
        lambda z: (objective(z), mx.zeros((1,))), start, active, budget, 1.0
    )
    return result, dict(
        calls=report["calls"],
        updates=report["updates"],
        initial_loss=report["initial_loss"],
        final_loss=report["loss"],
    )


def solve(decode, src, row, net, stats, budget):
    active = window(row)
    seed = predict(src, row, net, stats)
    if seed[~active].tobytes() != src[~active].tobytes():
        raise ValueError("Student changed inactive tokens")
    source = mx.stop_gradient(mx.clip(decode(mx.array(src[None]))[..., :3], 0, 1))
    weight = 0.1 + mx.minimum(contrast(source) * 4, 1)
    if row["rotation"] == 90:
        source, weight = rotate_canvas(source), rotate_canvas(weight)
    dx, dy = alignment(row)
    mx.eval(source, weight)

    def objective(z):
        return field_loss(source, decode(z[None])[..., :3], weight, dx, dy)

    result, info = minimize(objective, seed, active, budget)
    if result[~active].tobytes() != src[~active].tobytes():
        raise ValueError("Optimization changed inactive tokens")
    return result, dict(tokens=int(active.sum()), **info)


def run(root, model, weights, out, budget=32, count=32, offset=0):
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive evaluation budget")
    rows = schedule(root, count, offset)
    net, stats = load(model, "qwen")
    decode = decoder_for("qwen", weights)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "teacher.jsonl").open("x") as manifest:
        for row in rows:
            start = time.perf_counter()
            path = root / "z" / "qwen" / (row["source"] + "_a.f32")
            src = read_z(path, 64)
            result, info = solve(decode, src, row, net, stats, budget)
            dest = out / (row["key"] + ".f32")
            result.astype("<f4", copy=False).tofile(dest)
            record = dict(
                key=row["key"],
                source_sha256=digest(path),
                sha256=digest(dest),
                seconds=time.perf_counter() - start,
                **info,
            )
            manifest.write(json.dumps(record, allow_nan=False) + "\n")
            manifest.flush()
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "model", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--budget", type=int, default=32)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.model, a.weights, a.out, a.budget, a.count, a.offset)
