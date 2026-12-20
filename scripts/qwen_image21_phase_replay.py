"""Replay absolute latent poses from one source, with an optional chained control.

This process never opens target images or target latents. Decode and score
outputs separately. Timings include the fixed parent and the update but
exclude preparation, serialization and output decoding.
"""

import argparse
import json
from pathlib import Path
import re
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_canonical import (
    VARIANTS,
    Source,
    active,
    load_student,
    move,
    movement_scope,
    prepare,
)
from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_refine import refine
from qwen_image21_phase_student import digest


def poses(root, keys=None):
    rows = [
        r for r in json.loads((root / "rows.json").read_text()) if r["split"] == "test"
    ]
    lookup = {row["key"]: row for row in rows}
    if keys is None:
        keys = list(lookup)
    if (
        len(rows) != len(lookup)
        or len(set(keys)) != len(keys)
        or not keys
        or any(k not in lookup or not re.fullmatch(r"[A-Za-z0-9_]+", k) for k in keys)
    ):
        raise ValueError("Expected unique known test keys")
    for k in keys:
        row = lookup[k]
        if row.get("rotation", 0) or not all(
            type(row[d]) is int and abs(row[d]) < 192 for d in ("dx", "dy")
        ):
            raise ValueError("Only integral translations are supported")
    return [(k, lookup[k]["dx"], lookup[k]["dy"]) for k in keys]


def chained(source, dx, dy, predict):
    """Deliberately reuse the predicted z after each one-pixel step, moving the anchor analytically."""
    if dx and dy:
        raise ValueError("Chained control requires a single axis")
    x, y = int(np.sign(dx)), int(np.sign(dy))
    current = source
    for _ in range(abs(dx or dy)):
        current = Source(predict(current, x, y), current.y + y, current.x + x)
    return current.z


def adam_control(state, seed, decode, dx, dy):
    """Run the original RGB Teacher from the same masked start, including diagonals."""
    if not (dx or dy) or max(abs(dx), abs(dy)) > 190:
        raise ValueError("Teacher requires a move with at least two pixels of overlap")
    mask = active(state, dx, dy)
    if seed[~mask].tobytes() != state.z[~mask].tobytes():
        raise ValueError("Unmasked Teacher input")
    initial, result, log = refine(
        decode, mx.array(state.z[None]), mx.array(seed[None]), dx, dy, 32, 0.12
    )
    z = np.asarray(result)[0]
    if (
        np.asarray(initial).tobytes() != seed.tobytes()
        or not np.isfinite(z).all()
        or z[~mask].tobytes() != state.z[~mask].tobytes()
    ):
        raise ValueError("Teacher changed its seed or inactive tokens")
    return z, log


def replay(a):
    if a.repeat < 1:
        raise ValueError("Expected a positive repeat count")
    rows = poses(a.root, a.keys)
    if a.chain and any((x and y) for _, x, y in rows):
        raise ValueError("Chaining is an axis-only diagnostic")
    parent = load_predictor(a.parent, a.codec)
    weights = {v: load_student(a.parent, a.models, a.codec, v) for v in VARIANTS}
    decode = decoder_for(a.codec, a.weights)
    a.dest.mkdir(parents=True, exist_ok=False)
    cache = {}
    for key, dx, dy in rows:
        path = a.root / "z" / a.codec / f"{key}_a.f32"
        fingerprint = digest(path)
        if fingerprint not in cache:
            source = read_z(path, CHANNELS[a.codec])
            cache[fingerprint] = prepare(source, decode)
        state = cache[fingerprint]
        mask = active(state, dx, dy)
        rec = dict(
            key=key,
            sha256=fingerprint,
            dx=dx,
            dy=dy,
            scope=movement_scope(dx, dy),
            tokens=int(mask.sum()),
            ms={},
        )
        for arm in ("gated", *VARIANTS):
            variant = "phase" if arm == "gated" else arm
            net, stats = weights[variant]
            if arm == "gated":
                net = None

            def predict(source, x, y):
                return move(source, x, y, parent, net, stats, variant)

            result = predict(state, dx, dy)
            if (
                not np.isfinite(result).all()
                or result[~mask].tobytes() != state.z[~mask].tobytes()
                or predict(state, 0, 0).tobytes() != state.z.tobytes()
            ):
                raise ValueError("Absolute pose changed protected data")
            samples = []
            for _ in range(a.repeat):
                start = time.perf_counter_ns()
                replayed = predict(state, dx, dy)
                samples.append((time.perf_counter_ns() - start) * 1e-6)
                if replayed.tobytes() != result.tobytes():
                    raise ValueError("Pose replay changed bytes")
            rec["ms"][arm] = float(np.median(samples))
            result.astype("<f4", copy=False).tofile(a.dest / f"{key}_{arm}.f32")
            if a.adam and arm == "gated":
                start = time.perf_counter_ns()
                teacher, rec["adam"] = adam_control(state, result, decode, dx, dy)
                rec["ms"]["adam"] = (time.perf_counter_ns() - start) * 1e-6
                teacher.astype("<f4", copy=False).tofile(a.dest / f"{key}_adam.f32")
            if a.chain and arm == "phase":
                accumulated = chained(state, dx, dy, predict)
                if not np.isfinite(accumulated).all():
                    raise ValueError("Nonfinite chained result")
                accumulated.astype("<f4", copy=False).tofile(
                    a.dest / f"{key}_chain.f32"
                )
                rec["chain_changed_inactive"] = int(
                    np.any(accumulated[~mask] != state.z[~mask], -1).sum()
                )
                if predict(state, dx, dy).tobytes() != result.tobytes():
                    raise ValueError("Chained experiment contaminated the original")
        print(json.dumps(rec, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "models", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--chain", action="store_true")
    p.add_argument(
        "--adam", action="store_true", help="Run a 32-step RGB Teacher control"
    )
    replay(p.parse_args())
