"""Continue a frozen Qwen source-alignment Teacher with or without band losses."""

import argparse
import json
from pathlib import Path
import re
import time

import mlx.core as mx
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_fit import read_z
from qwen_image21_phase_refine import refine


def continued(decode, src, base, previous, dx, dy, detail):
    if (dx and dy) or not all(type(d) is int for d in (dx, dy)):
        raise ValueError("Expected integer axial displacement")
    if (dx or dy) % 16 == 0:
        if previous.tobytes() != base.tobytes():
            raise ValueError("Changed bypass")
        return previous, dict(bypass=True)
    if abs(dx or dy) > 15:
        raise ValueError("Unsupported subtoken move")
    active = (base != src).any(axis=-1)
    if not active.any() or src[~active].tobytes() != previous[~active].tobytes():
        raise ValueError("Invalid parent support")
    a, b, info = refine(
        decode,
        mx.array(src[None]),
        mx.array(previous[None]),
        dx,
        dy,
        16,
        0.06,
        detail=detail,
    )
    result = np.asarray(b[0])
    if (
        np.asarray(a[0]).tobytes() != previous.tobytes()
        or info["tokens"] != active.sum()
        or result[~active].tobytes() != src[~active].tobytes()
        or not np.isfinite(result).all()
    ):
        raise ValueError("Refinement violated the active token boundary")
    return result, info


def run(root, archive, dest, weights, detail):
    rows = json.loads((root / "rows.json").read_text())
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct cases")
    if any(not re.fullmatch("[a-zA-Z0-9_]+", r["key"]) for r in rows):
        raise ValueError("Unsafe case key")
    decode = decoder_for("qwen", weights)
    out = dest / "out" / "qwen"
    out.mkdir(parents=True, exist_ok=False)
    for r in rows:
        key, dx, dy = r["key"], r["dx"], r["dy"]
        src = read_z(root / "z" / "qwen" / (key + "_a.f32"), 64)
        if (archive / "z" / "qwen" / (key + "_a.f32")).read_bytes() != src.tobytes():
            raise ValueError("Source does not match archived Teacher")
        old = json.loads((archive / "rows.json").read_text())
        if [(s["dx"], s["dy"]) for s in old if s["key"] == key] != [(dx, dy)]:
            raise ValueError("Displacement does not match archived Teacher")
        base, previous = [
            read_z(archive / "out" / "qwen" / (key + "_" + suffix + ".f32"), 64)
            for suffix in ("gated", "refined")
        ]
        t = time.monotonic()
        next_z, stats = continued(decode, src, base, previous, dx, dy, detail)
        seconds = time.monotonic() - t
        for label, z in (("gated", base), ("refined", next_z)):
            z.astype("<f4", copy=False).tofile(out / f"{key}_{label}.f32")
        print(
            json.dumps(
                dict(key=key, seconds=seconds, detail=detail, **stats), allow_nan=False
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "dest", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    run(args.root, args.archive, args.dest, args.weights, args.detail)
