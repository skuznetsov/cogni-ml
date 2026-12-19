"""Synchronized offline subtoken prediction and native PNG delivery on the same moves."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_refine import refine
from qwen_image21_phase_student import load_student, move, prepare


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def render(worker, name, result):
    worker.stdin.write(
        name.encode("ascii") + b"\n" + result.astype("<f4", copy=False).tobytes()
    )
    worker.stdin.flush()
    reply = json.loads(worker.stdout.readline())
    if reply["key"] != name or not np.isfinite(reply["ms"]):
        raise ValueError("Mismatched decode response")
    return reply["ms"]


def bench(root, parent, model, codec, weights, exe, repeat, visual=None):
    start = time.perf_counter()
    predict = load_predictor(parent, codec)
    net, stats = load_student(parent, model, codec)
    auxiliary = load_student(parent, visual, codec) if visual else None
    decode = decoder_for(codec, weights)
    png = root / "png" / codec
    out = root / "out" / codec
    out.mkdir(parents=True, exist_ok=False)
    png.mkdir(parents=True, exist_ok=False)
    rows = json.loads((root / "rows.json").read_text())
    if len(set(r["key"] for r in rows)) != len(rows) or not rows or repeat < 1:
        raise ValueError("Expected unique moves and a positive repeat count")
    cases = []
    sources = {}
    for row in rows:
        key = row["key"]
        if not re.fullmatch(r"[a-zA-Z0-9_]+", key):
            raise ValueError("Invalid case key")
        src = read_z(root / "z" / codec / (key + "_a.f32"), CHANNELS[codec])
        digest = hashlib.sha256(src.tobytes()).digest()
        if digest not in sources:
            t = time.perf_counter()
            sources[digest] = (prepare(src, decode), elapsed(t))
        cases.append((key, sources[digest][0], row["dx"], row["dy"]))
    setup = elapsed(start)
    results = {}
    measures = []
    with subprocess.Popen(
        [exe, codec, weights, png], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        try:
            t = time.perf_counter()
            if worker.stdout.readline() != b"READY\n":
                raise RuntimeError("Native VAE failed to initialize")
            init = elapsed(t)
            t = time.perf_counter()
            for i in range(2):
                for dx, dy in [(3, 0), (0, 3)]:
                    _, z = move(cases[0][1], dx, dy, predict, net, stats)
                    render(worker, "warmup", z)
            warmup = elapsed(t)
            for key, state, dx, dy in cases:
                start = time.perf_counter()
                base, z = move(state, dx, dy, predict, net, stats)
                prediction = elapsed(start)
                native = render(worker, key + "_student", z)
                wall = elapsed(start)
                # Both arrays have been evaluated and the PNG is closed.
                base.astype("<f4", copy=False).tofile(out / (key + "_gated.f32"))
                z.astype("<f4", copy=False).tofile(out / (key + "_student.f32"))
                measures.append(
                    dict(key=key, move_ms=prediction, native_ms=native, png_ms=wall)
                )
                results[key] = z
            # Paired replays use the original solver, including its own source decode.
            for key, state, dx, dy in cases:
                if key not in ("p02x", "p07y", "p14x"):
                    continue
                start = time.perf_counter()
                pred = predict(state.z, dx, dy)[1]
                _, teacher, _ = refine(
                    decode,
                    mx.array(state.z[None]),
                    mx.array(pred[None]),
                    dx,
                    dy,
                    32,
                    0.12,
                )
                teacher = np.asarray(teacher, dtype="<f4")
                prediction = elapsed(start)
                native = render(worker, key + "_replay", teacher)
                wall = elapsed(start)
                teacher.tofile(out / (key + "_replay.f32"))
                measures.append(
                    dict(
                        key=key,
                        teacher=True,
                        move_ms=prediction,
                        native_ms=native,
                        png_ms=wall,
                    )
                )
            if auxiliary:
                for key, state, dx, dy in cases:
                    start = time.perf_counter()
                    base, z = move(state, dx, dy, predict, *auxiliary)
                    prediction = elapsed(start)
                    native = render(worker, key + "_visual", z)
                    wall = elapsed(start)
                    if base.tobytes() != (out / (key + "_gated.f32")).read_bytes():
                        raise ValueError("Secondary arm received a different parent")
                    z.astype("<f4", copy=False).tofile(out / (key + "_visual.f32"))
                    measures.append(
                        dict(
                            key=key,
                            visual=True,
                            move_ms=prediction,
                            native_ms=native,
                            png_ms=wall,
                        )
                    )
        finally:
            worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Native decoder exited with an error")
    timings = []
    for i in range(repeat):
        for key, state, dx, dy in cases if i % 2 == 0 else reversed(cases):
            start = time.perf_counter()
            _, z = move(state, dx, dy, predict, net, stats)
            dt = elapsed(start)
            if results[key].tobytes() != z.tobytes():
                raise ValueError("Nonrepeatable latent prediction")
            timings.append(dict(key=key, repeat=i, move_ms=dt))
    return dict(
        codec=codec,
        setup_ms=setup,
        prepare_ms=[v[1] for v in sources.values()],
        native_init_ms=init,
        warmup_ms=warmup,
        delivered=measures,
        synchronized=timings,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "model"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("worker", type=Path)
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--visual", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            bench(
                a.root,
                a.parent,
                a.model,
                a.codec,
                a.weights,
                a.worker,
                a.repeat,
                a.visual,
            ),
            allow_nan=False,
        )
    )
