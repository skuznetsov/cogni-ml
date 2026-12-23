"""Isolate paired support changes in complementary sets of packed VAE rows."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from scene_pivot_decoy import decoy_pair
from scene_pivot_equal import SITES, equalize, require_identical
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
    patch,
    signed_step,
    read,
    save,
)
from scene_response_pivot import pair

MODES = ("support", "context")


def footprint(images, center):
    changed = (images[0] != images[1]).reshape(32, 16, 32, 16, 3).any((1, 3, 4)).ravel()
    if not changed.any() or changed[center].any():
        raise ValueError("Empty support or overlap with center")
    return changed


def verify_partition(original, parts, support):
    """Kept rows are original. The two views agree everywhere else."""
    for mode, active in zip(MODES, (support, ~support)):
        x = parts[mode]
        require_identical([x[:, active], original[:, active]])
        require_identical(x[:, ~active])
        if not np.any(x[0] != x[1]):
            raise ValueError("Empty view difference")


def separate(z, support):
    if (
        z.shape not in ((2, 1024, 64), (2, 1024, 128))
        or z.dtype != np.dtype("<f4")
        or not np.isfinite(z).all()
        or support.shape != (1024,)
        or support.dtype != np.bool_
    ):
        raise ValueError("Expected two packed views and a support mask")
    shared = z.mean(axis=0, dtype=np.float64).astype("<f4")
    parts = {
        mode: np.where(active[None, :, None], z, shared)
        for mode, active in zip(MODES, (support, ~support))
    }
    verify_partition(z, parts, support)
    return parts


def prepare(base, previous, archive, root, kind):
    old, prev = archive / kind, previous / kind
    reference = read(old / "centers.json")
    stamps = read(old / "trace/hashes.json")
    if (
        reference["sites"] != SITES[kind]
        or not reference["replay"]
        or not reference["restored"]
    ):
        raise ValueError("Missing matched-center reference")
    folders = {m: root / m / kind / "trace" for m in MODES}
    enc = (old / "encode").resolve(strict=True)
    for folder in folders.values():
        folder.mkdir(parents=True)
        (folder.parent / "encode").symlink_to(enc)
    controls = read(enc / "fields.json")
    hashes = read(prev / "fields.json")
    jobs = {mode: {} for mode in MODES}

    def packed(x):
        return (pack(x) if kind == "ideo" else x).reshape(1024, -1)

    noise = packed(
        np.random.default_rng(SEED).standard_normal(SHAPES[kind], dtype=np.float32)
    )
    cases = []
    for i, ref in zip(PAIRS, reference["pairs"], strict=True):
        real, _, _, _, delta, mask, _ = fields(base, prev, kind, i, hashes)
        rows = center_rows(mask)
        if ref["pair"] != i or rows != ref["rows"] or np.any(packed(delta)[rows]):
            raise ValueError("Changed fixture or grip")
        original = list(real)
        images = {"real": [x["image"] for x in pair(i)[0]], "decoy": decoy_pair(i)}
        for j, view in enumerate(SUPPORTS):
            key = key_for(i, view)
            path = enc / (key + ".f32")
            png = enc.parent.parent / "decoy" / (key + ".png")
            if controls[key] != [digest(png), digest(path)]:
                raise ValueError("Changed decoy")
            original.append(load_field(path, kind))
            for arm, image in (("real", base / (key + ".png")), ("decoy", png)):
                if not np.array_equal(
                    cv2.imread(str(image))[:, :, ::-1], images[arm][j]
                ):
                    raise ValueError("Mismatched support raster")
        z = equalize(np.stack([packed(x) for x in original]), rows)
        if require_identical(z[:, rows]) != ref["resting_sha256"]:
            raise ValueError("Resting center mismatch")
        case = dict(
            pair=i,
            rows=rows,
            masks={},
            sample_sha256=ref["sample_sha256"],
            resting_sha256=ref["resting_sha256"],
        )
        for j, arm in enumerate(ARMS):
            support = footprint(images[arm], rows)
            src = z[2 * j : 2 * j + 2]
            parts = separate(src, support)
            case["masks"][arm] = np.flatnonzero(support).tolist()
            for sign, grip in zip(SIGNS, (packed(delta), -packed(delta))):

                def noisy(t):
                    return (1 - SIGMA) * (t + grip) + SIGMA * noise

                baseline = noisy(src)
                split = {m: noisy(parts[m]) for m in MODES}
                verify_partition(baseline, split, support)
                for side, view in enumerate(SUPPORTS):
                    stem = name(arm, i, view, sign)
                    if (
                        hashlib.sha256(baseline[side].tobytes()).hexdigest()
                        != stamps[stem]["input"]
                    ):
                        raise ValueError("Changed reference sample")
                    for m, folder in folders.items():
                        sample = split[m][side]
                        if (
                            require_identical([sample[rows], baseline[side, rows]])
                            != ref["sample_sha256"]
                        ):
                            raise ValueError("Changed input center")
                        jobs[m][stem] = job(
                            folder,
                            stem,
                            sample,
                            rows=rows,
                            trace=str(folder / (stem + ".trace")),
                        )
        cases.append(case)
    for mode, folder in folders.items():
        ordered = [
            jobs[mode][name(a, i, v, s)]
            for a in ARMS
            for i in PAIRS
            for v in SUPPORTS
            for s in SIGNS
        ]
        first = Path(ordered[0]["input"])
        if kind == "qwen":
            ordered.insert(0, job(folder, "warmup", first))
        ordered.append(job(folder, "replay", first))
        ordered.append(job(folder, "restore", old / "trace" / first.name))
        save(folder / "prepared.json", ordered)
        save(
            folder.parent / "centers.json",
            dict(mode=mode, sites=SITES[kind], pairs=cases),
        )
    print(kind, "prepared two complementary partitions", flush=True)


def trace(base, previous, archive, root, kind, mode):
    folder = root / mode / kind / "trace"
    old = archive / kind
    report = read(folder.parent / "centers.json")
    jobs = read(folder / "prepared.json")
    forward(base, folder, kind, root / (kind + "-probe"), jobs)
    first = name("real", 16, "near", "plus")
    stamp = read(old / "trace/hashes.json")[first]
    if (
        digest(folder / "replay.clean") != digest(folder / (first + ".clean"))
        or digest(folder / "restore.clean") != stamp["output"]
    ):
        raise ValueError("Native replay or reference changed")
    reference = read(old / "centers.json")
    for case, ref in zip(report["pairs"], reference["pairs"], strict=True):
        rows = case["rows"]
        vectors = []
        for a in ARMS:
            for v in SUPPORTS:
                for sign in SIGNS:
                    stem = name(a, case["pair"], v, sign)
                    x = activations(folder / (stem + ".trace"), kind, rows)
                    if not np.isfinite(x).all():
                        raise ValueError("Nonfinite trace")
                    vectors.append(x[0].copy())
        case["projected_sha256"] = require_identical(vectors)
        if case["projected_sha256"] != ref["projected_sha256"]:
            raise ValueError("Initial projected center changed")
    report.update(samples=64, replay=True, restored=True)
    save(folder.parent / "centers.json", report)
    project(folder, kind, root / (kind + "-lens"))
    measure(base, previous, root / mode, kind, fixed_sites=SITES[kind])


def calibrate(root, kind):
    """Match all four conditions within a model, pair and site before scoring."""
    sites = SITES[kind]
    norms = {b: {str(i): {} for i in PAIRS} for b in sites}
    for mode in MODES:
        work = root / mode / kind
        centers = read(work / "centers.json")
        if (
            centers["sites"] != sites
            or centers["mode"] != mode
            or read(work / "profiles.json")["sites"] != sites
            or not centers["replay"]
            or not centers["restored"]
        ):
            raise ValueError("Missing verified controls or different sites")
        stamps = read(work / "trace/hashes.json")
        for i, case in zip(PAIRS, centers["pairs"], strict=True):
            if case["pair"] != i:
                raise ValueError("Different pair order")
            for arm in ARMS:
                views = []
                for v in SUPPORTS:
                    traces = []
                    for sign in SIGNS:
                        stem = name(arm, i, v, sign)
                        path = work / "trace" / (stem + ".trace")
                        if digest(path) != stamps[stem]["trace"]:
                            raise ValueError("Changed calibration trace")
                        traces.append(activations(path, kind, case["rows"]))
                    views.append(traces)
                for branch, layer in sites.items():
                    slot = 4 * layer + (1 if branch == "attn" else 3)
                    move = signed_step(*[[x[slot] for x in traces] for traces in views])
                    norm = float(np.linalg.norm(move))
                    if not np.isfinite(norm) or norm <= 0:
                        raise ValueError("Empty signed intervention")
                    norms[branch][str(i)][mode + "-" + arm] = norm
    targets = {
        b: {i: min(raw.values()) for i, raw in rows.items()}
        for b, rows in norms.items()
    }
    record = dict(sites=sites, targets=targets, raw=norms)
    path = root / (kind + "-targets.json")
    if path.exists() and read(path) != record:
        raise ValueError("Changed calibration")
    save(path, record)
    return targets


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "trace", "patch"))
    cli.add_argument("kind", choices=SITES)
    for k in ("base", "previous", "archive", "root"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--mode", choices=MODES)
    a = cli.parse_args()
    args = [p.resolve() for p in (a.base, a.previous, a.archive, a.root)] + [a.kind]
    if a.action == "prepare":
        prepare(*args)
    elif not a.mode:
        cli.error("trace and patch require --mode")
    elif a.action == "trace":
        trace(*args, a.mode)
    else:
        base, previous, _, root, kind = args
        patch(
            base,
            previous,
            root / a.mode,
            kind,
            root / (kind + "-probe"),
            targets=calibrate(root, kind),
        )


if __name__ == "__main__":
    main()
