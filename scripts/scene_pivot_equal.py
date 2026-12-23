"""Clamp complete center tokens before the grip and noise, then replay frozen sites."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from scene_pivot_layers import measure, project
from scene_pivot_trace import (
    ARMS,
    PAIRS,
    SEED,
    SHAPES,
    SIGMA,
    SIGNS,
    SUPPORTS,
    activations,
    center_rows,
    digest,
    fields,
    forward,
    job,
    key_for,
    load_field,
    name,
    pack,
    read,
    save,
)

SITES = {"qwen": {"attn": 21, "ffn": 17}, "ideo": {"attn": 7, "ffn": 26}}


def require_identical(values):
    """Include signed zero in the byte comparison."""
    head, *tail = values
    expected = head.tobytes()
    if not tail or any(v.tobytes() != expected for v in tail):
        raise ValueError("Different center bytes")
    return hashlib.sha256(expected).hexdigest()


def check_outside(before, after, rows):
    keep = np.ones(1024, dtype=bool)
    keep[rows] = False
    if before[keep].tobytes() != after[keep].tobytes():
        raise ValueError("Noncentral tokens changed")


def equalize(sources, rows):
    """Use one symmetric midpoint across both views of both arms, per scene."""
    if (
        sources.shape not in ((4, 1024, 64), (4, 1024, 128))
        or sources.dtype != np.dtype("<f4")
        or not np.isfinite(sources).all()
        or not rows
        or sorted(set(rows)) != rows
        or rows[0] < 0
        or rows[-1] >= 1024
    ):
        raise ValueError("Invalid four-view center intervention")
    result = sources.copy()
    result[:, rows] = sources[:, rows].mean(axis=0, dtype=np.float64)
    require_identical(result[:, rows])
    for original, clamped in zip(sources, result):
        check_outside(original, clamped, rows)
    return result


def prepare(base, previous, archive, root, kind):
    old = archive / kind
    prev = previous / kind
    work = root / kind / "trace"
    verified = read(old / "patch/verified.json")
    if (
        verified["sites"] != SITES[kind]
        or verified["profiles"] != digest(old / "profiles.json")
        or read(old / "profiles.json")["sites"] != SITES[kind]
    ):
        raise ValueError("Unexpected baseline sites")
    work.mkdir(parents=True)
    (work.parent / "encode").symlink_to((old / "encode").resolve(strict=True))
    hashes = read(prev / "fields.json")
    controls = read(old / "encode/fields.json")
    samples = read(old / "trace/hashes.json")
    noise = np.random.default_rng(SEED).standard_normal(SHAPES[kind], dtype=np.float32)

    def packed(x):
        return (pack(x) if kind == "ideo" else x).reshape(1024, -1)

    jobs, audit = {}, []
    for i in PAIRS:
        real, _, _, _, delta, mask, _ = fields(base, prev, kind, i, hashes)
        rows = center_rows(mask)
        if np.any(packed(delta)[rows]):
            raise ValueError("Gesture overlaps a measured row")
        sources = list(real)
        for view in SUPPORTS:
            key = key_for(i, view)
            path = old / "encode" / (key + ".f32")
            if controls[key] != [
                digest(archive / "decoy" / (key + ".png")),
                digest(path),
            ]:
                raise ValueError("Changed detached control")
            sources.append(load_field(path, kind))
        original = np.stack([packed(z) for z in sources])
        clamped = equalize(original, rows)
        norms = [
            float(
                np.linalg.norm(original[j, rows].astype(float) - original[j + 1, rows])
            )
            for j in (0, 2)
        ]
        if min(norms) <= 0:
            raise ValueError("Already identical baseline")
        centers = []
        for idx, (arm, view) in enumerate((a, v) for a in ARMS for v in SUPPORTS):
            for sign, amount in zip(SIGNS, (delta, -delta)):
                stem = name(arm, i, view, sign)
                baseline = packed((1 - SIGMA) * (sources[idx] + amount) + SIGMA * noise)
                if (
                    hashlib.sha256(baseline.tobytes()).hexdigest()
                    != samples[stem]["input"]
                ):
                    raise ValueError(f"Could not restore original input {stem}")
                signed = (1 - SIGMA) * (clamped[idx] + packed(amount)) + SIGMA * packed(
                    noise
                )
                check_outside(baseline, signed, rows)
                centers.append(signed[rows])
                jobs[stem] = job(
                    work, stem, signed, rows=rows, trace=str(work / (stem + ".trace"))
                )
        audit.append(
            dict(
                pair=i,
                rows=rows,
                cells=int(mask.sum()),
                original_l2=norms,
                resting_sha256=require_identical(clamped[:, rows]),
                sample_sha256=require_identical(centers),
            )
        )
    ordered = [
        jobs[name(a, i, v, s)]
        for a in ARMS
        for i in PAIRS
        for v in SUPPORTS
        for s in SIGNS
    ]
    first = Path(ordered[0]["input"])
    if kind == "qwen":
        ordered.insert(0, job(work, "warmup", first))
    ordered.append(job(work, "replay", first))
    ordered.append(job(work, "restore", old / "trace" / first.name))
    save(work.parent / "centers.json", dict(sites=SITES[kind], pairs=audit))
    return ordered


def verify(root, archive, kind):
    work = root / kind / "trace"
    first = name("real", PAIRS[0], "near", "plus")
    if digest(work / "replay.clean") != digest(work / (first + ".clean")):
        raise ValueError("Uninstrumented replay differs")
    stamps = read(archive / kind / "trace/hashes.json")
    if digest(work / "restore.clean") != stamps[first]["output"]:
        raise ValueError("Original center restoration failed")
    report = read(work.parent / "centers.json")
    for case in report["pairs"]:
        rows, i = case["rows"], case["pair"]
        inputs, projected = [], []
        for arm in ARMS:
            for view in SUPPORTS:
                for sign in SIGNS:
                    stem = name(arm, i, view, sign)
                    path = work / (stem + ".sample")
                    old = archive / kind / "trace" / path.name
                    if digest(old) != stamps[stem]["input"]:
                        raise ValueError("Archived sample changed")
                    x = np.fromfile(path, "<f4").reshape(1024, -1)
                    check_outside(np.fromfile(old, "<f4").reshape(1024, -1), x, rows)
                    inputs.append(x[rows])
                    a = activations(work / (stem + ".trace"), kind, rows)
                    if not np.isfinite(a).all():
                        raise ValueError("Nonfinite trace")
                    projected.append(a[0].copy())
        if require_identical(inputs) != case["sample_sha256"]:
            raise ValueError("Native input differs from prepared center")
        case["projected_sha256"] = require_identical(projected)
    report.update(replay=True, restored=True, samples=64)
    save(work.parent / "centers.json", report)
    print(
        kind,
        "64 equalized inputs, all exterior bytes and all initial states verified",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=SITES)
    for arg in ("base", "previous", "archive", "root", "runner", "lens"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    base, previous, archive, root = (
        p.resolve() for p in (a.base, a.previous, a.archive, a.root)
    )
    work = root / a.kind / "trace"
    jobs = prepare(base, previous, archive, root, a.kind)
    forward(base, work, a.kind, a.runner.resolve(), jobs)
    verify(root, archive, a.kind)
    project(work, a.kind, a.lens.resolve())
    measure(base, previous, root, a.kind, fixed_sites=SITES[a.kind])


if __name__ == "__main__":
    main()
