"""Compare three resident students on identical moves and native PNG delivery."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_bench import elapsed, render
from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_multi import load_multi
from qwen_image21_phase_student import load_student, move, prepare


METHODS = ("student", "multi", "regional")


def order(case_index, repeat=0):
    """Rotate the first arm across cases and repetitions."""
    return rotate(METHODS, case_index, repeat)


def rotate(methods, case_index, repeat=0):
    offset = (case_index + repeat) % len(methods)
    return methods[offset:] + methods[:offset]


def bench(root, parent, previous, multiscale, regional, codec, weights, exe, repeat):
    start = time.perf_counter()
    metadata = [
        json.loads((d / codec / "fit.json").read_text()) for d in (multiscale, regional)
    ]
    if (
        [r["method"] for r in metadata] != ["multi", "regional"]
        or any(
            metadata[0][k] != metadata[1][k]
            for k in ("initial", "seed", "epochs", "before")
        )
        or metadata[0]["sha256"] == metadata[1]["sha256"]
    ):
        raise ValueError("Expected matched global and regional checkpoints")

    predict = load_predictor(parent, codec)
    arms = {
        "student": load_student(parent, previous, codec),
        "multi": load_multi(parent, multiscale, codec),
        "regional": load_multi(parent, regional, codec),
    }
    return run_arms(
        root, codec, weights, exe, repeat, METHODS, arms, predict, metadata, start
    )


def run_arms(
    root,
    codec,
    weights,
    exe,
    repeat,
    methods,
    arms,
    predict,
    metadata,
    start,
    *,
    prepare_fn=None,
    move_fn=None,
):
    """Deliver and repeat predictions with the same inputs and rotated arm order."""
    prepare_fn = prepare if prepare_fn is None else prepare_fn
    move_fn = move if move_fn is None else move_fn
    if repeat < 1:
        raise ValueError("Expected a positive repeat count")
    rows = json.loads((root / "rows.json").read_text())
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique moves")
    if any(not re.fullmatch(r"[a-zA-Z0-9_]+", r["key"]) for r in rows):
        raise ValueError("Invalid case key")
    decode = decoder_for(codec, weights)
    png = root / "png" / codec
    out = root / "out" / codec
    out.mkdir(parents=True, exist_ok=False)
    png.mkdir(parents=True, exist_ok=False)
    sources = {}
    cases = []
    for row in rows:
        key = row["key"]
        src = read_z(root / "z" / codec / (key + "_a.f32"), CHANNELS[codec])
        digest = hashlib.sha256(src.tobytes()).digest()
        if digest not in sources:
            t = time.perf_counter()
            sources[digest] = (prepare_fn(src, decode), elapsed(t))
        cases.append((key, sources[digest][0], row["dx"], row["dy"]))
    setup = elapsed(start)
    delivered = []
    synchronized = []
    results = {}
    bases = {}
    with subprocess.Popen(
        [exe, codec, weights, png], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        try:
            t = time.perf_counter()
            if worker.stdout.readline() != b"READY\n":
                raise RuntimeError("Native VAE failed to initialize")
            init = elapsed(t)
            t = time.perf_counter()
            for _ in range(2):
                for dx, dy in ((3, 0), (0, 3)):
                    for method in methods:
                        _, z = move_fn(cases[0][1], dx, dy, predict, *arms[method])
                        render(worker, "warmup", z)
            warmup = elapsed(t)
            for i, (key, state, dx, dy) in enumerate(cases):
                for method in rotate(methods, i):
                    start = time.perf_counter()
                    base, z = move_fn(state, dx, dy, predict, *arms[method])
                    prediction = elapsed(start)
                    native = render(worker, key + "_" + method, z)
                    wall = elapsed(start)
                    base_bytes = base.astype("<f4", copy=False).tobytes()
                    if key not in bases:
                        bases[key] = base_bytes
                        (out / (key + "_gated.f32")).write_bytes(base_bytes)
                    elif bases[key] != base_bytes:
                        raise ValueError("Arms received different gated parents")
                    data = z.astype("<f4", copy=False).tobytes()
                    results[key, method] = data
                    (out / (key + "_" + method + ".f32")).write_bytes(data)
                    delivered.append(
                        dict(
                            key=key,
                            method=method,
                            move_ms=prediction,
                            native_ms=native,
                            png_ms=wall,
                        )
                    )
        finally:
            worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Native decoder exited with an error")

    for r in range(repeat):
        indices = range(len(cases)) if r % 2 == 0 else reversed(range(len(cases)))
        for i in indices:
            key, state, dx, dy = cases[i]
            for method in rotate(methods, i, r + 1):
                start = time.perf_counter()
                base, z = move_fn(state, dx, dy, predict, *arms[method])
                dt = elapsed(start)
                if (
                    base.astype("<f4", copy=False).tobytes() != bases[key]
                    or z.astype("<f4", copy=False).tobytes() != results[key, method]
                ):
                    raise ValueError("Nonrepeatable latent prediction")
                synchronized.append(dict(key=key, method=method, repeat=r, move_ms=dt))
    return dict(
        codec=codec,
        checkpoints={r["method"]: r["sha256"] for r in metadata},
        setup_ms=setup,
        prepare_ms=[v[1] for v in sources.values()],
        native_init_ms=init,
        warmup_ms=warmup,
        delivered=delivered,
        synchronized=synchronized,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "previous", "multiscale", "regional"):
        parser.add_argument(name, type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("weights", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    print(
        json.dumps(
            bench(
                args.root,
                args.parent,
                args.previous,
                args.multiscale,
                args.regional,
                args.codec,
                args.weights,
                args.worker,
                args.repeat,
            ),
            allow_nan=False,
        )
    )
