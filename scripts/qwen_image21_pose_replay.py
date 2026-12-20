"""Freeze held-out direct poses before reading any target frames or masks."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_canonical import load_student, move, prepare
from qwen_image21_phase_student import digest
from qwen_image21_pose_student import checked_rows, crop, load, predict


def benchmark(fn, repeat):
    if repeat < 1:
        raise ValueError("A positive repeat count is required")
    ref = fn()
    if not np.isfinite(ref).all():
        raise ValueError("Nonfinite latent")
    raw = ref.tobytes()
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = fn()
        # Each method returns a fully materialized CPU numpy array.
        elapsed = time.perf_counter_ns() - start
        if result.tobytes() != raw:
            raise ValueError("Nondeterministic pose prediction")
        times.append(elapsed / 1e6)
    return ref, times


def protected(source, result, pose):
    mask = np.ones((12, 12), bool)
    y, x = crop(pose)
    mask[y : y + 8, x : x + 8] = False
    if result[mask].tobytes() != source[mask].tobytes():
        raise ValueError("Protected tokens changed")


def replay(root, dest, codec, model, base, prior, repeat):
    rows = checked_rows(root, True)
    direct = load(model, codec)
    initial = load(base, codec)
    if json.loads((model / "fit.json").read_text())["base"] != digest(
        base / "student.safetensors"
    ):
        raise ValueError("Wrong base for tuned model")
    if prior:
        from qwen_image21_finetune_yale import decoder_for

        parent, student, weights = prior
        decode = decoder_for(codec, weights)
        previous = load_predictor(parent, codec)
        residual, stats = load_student(parent, student, codec, "phase")
    dest.mkdir(parents=True, exist_ok=False)
    cache = {}
    with (dest / "timing.jsonl").open("x") as log:
        for row in rows:
            source = row["source"]
            path = root / "z" / codec / (source + "_a.f32")
            if source not in cache:
                z = read_z(path, CHANNELS[codec])
                z.flags.writeable = False
                cache[source] = (z, prepare(z, decode) if prior else None)
            z, old = cache[source]
            rec = dict(
                key=row["key"],
                source_sha256=digest(path),
                rotation=row["rotation"],
                ms={},
                sha256={},
            )
            for arm, params in (("direct", direct), ("base", initial)):
                result, times = benchmark(lambda: predict(z, row, *params), repeat)
                protected(z, result, row["b"])
                zero = dict(row, dx=0, dy=0, rotation=0, b=row["a"])
                if predict(z, zero, *params).tobytes() != z.tobytes():
                    raise ValueError("Zero motion changed source")
                out = dest / (row["key"] + "_" + arm + ".f32")
                result.astype("<f4", copy=False).tofile(out)
                rec["ms"][arm] = times
                rec["sha256"][arm] = digest(out)
            if prior and not row["rotation"]:
                result, times = benchmark(
                    lambda: move(
                        old, row["dx"], row["dy"], previous, residual, stats, "phase"
                    ),
                    repeat,
                )
                out = dest / (row["key"] + "_prior.f32")
                result.astype("<f4", copy=False).tofile(out)
                rec["ms"]["prior"] = times
                rec["sha256"]["prior"] = digest(out)
            if z.tobytes() != path.read_bytes():
                raise ValueError("Source changed during replay")
            print(json.dumps(rec, allow_nan=False), file=log, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dest", "model", "base"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument(
        "--prior", nargs=3, metavar=("PARENT", "STUDENT", "WEIGHTS"), type=Path
    )
    p.add_argument("--repeat", type=int, default=21)
    a = p.parse_args()
    replay(a.root, a.dest, a.codec, a.model, a.base, a.prior, a.repeat)
