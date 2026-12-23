"""Trace and transplant gesture-dependent lever features in frozen image DiTs."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scene_pivot_decoy import decoy_pair
from scene_pivot_intervention import (
    PAIRS,
    SUPPORTS,
    SIGMA,
    SHAPES,
    SEED,
    fields,
    key_for,
    load_field,
    digest,
    pack,
    read_text,
)

ARMS = ("real", "decoy")
SIGNS = ("plus", "minus")
WIDTH = {"qwen": 4096, "ideo": 4608}
LAYERS = {"qwen": 32, "ideo": 34}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def encode(base, previous, root, kind, runner):
    work = root / kind / "encode"
    work.mkdir(parents=True)
    jobs = []
    for i in PAIRS:
        for view, rgb in zip(SUPPORTS, decoy_pair(i)):
            key = key_for(i, view)
            image = root / "decoy" / (key + ".png")
            if not np.array_equal(cv2.imread(str(image))[:, :, ::-1], rgb):
                raise ValueError("Changed decoy image")
            jobs.append(
                dict(id=key, image=str(image), output=str(work / (key + ".f32")))
            )
    key = key_for(PAIRS[0], "far")
    jobs.append(
        dict(
            id="control",
            image=str(base / (key + ".png")),
            output=str(work / "control.f32"),
        )
    )
    manifest = work / "jobs.json"
    save(manifest, jobs)
    command = (
        [runner, "encode", manifest, work]
        if kind == "qwen"
        else [runner, "encode-batch", os.environ["IDEO"], manifest]
    )
    subprocess.run(command, check=True)
    stamps = {}
    for job in jobs:
        field = Path(job["output"])
        load_field(field, kind)
        stamps[job["id"]] = [digest(Path(job["image"])), digest(field)]
    if stamps["control"][1] != digest(previous / kind / (key + "-still-0.f32")):
        raise ValueError("Different native encoding")
    save(work / "fields.json", stamps)
    print(kind, "16 decoys, original still matches byte for byte", flush=True)


def center_rows(mask):
    if mask.shape not in ((32, 32), (64, 64)) or mask.dtype != np.bool_:
        raise ValueError("Expected a 32x32 or 64x64 boolean mask")
    factor = len(mask) // 32
    y, x = np.nonzero(mask)
    rows = np.unique((y // factor) * 32 + x // factor)
    if not len(rows):
        raise ValueError("Expected a nonempty center mask")
    return rows.tolist()


def name(arm, i, view, sign):
    return f"{arm}-{i:03d}-{view}-{sign}"


def activations(path, kind, rows):
    shape = (1 + 4 * LAYERS[kind], len(rows), WIDTH[kind])
    if path.stat().st_size != 4 * np.prod(shape):
        raise ValueError(f"Incorrect tap dimensions for {path}")
    return np.memmap(path, mode="r", dtype="<f4", shape=shape)


def forward(base, work, kind, runner, jobs, *, ideogram_noise_fraction=False):
    manifest = work / "jobs.json"
    save(manifest, jobs)
    if kind == "qwen":
        (work / "cond").symlink_to((base / kind / "cond").resolve(strict=True))
        command = [runner, "run", manifest, work]
    else:
        text, tokens = read_text(base / kind / "work/neutral/input.safetensors")
        (work / "text.f32").write_bytes(text)
        command = [
            runner,
            "forward-noise-fraction" if ideogram_noise_fraction else "forward",
            os.environ["NF4"],
            work / "text.f32",
            str(tokens),
            str(float(SIGMA)),
            manifest,
        ]
    subprocess.run(command, check=True)
    stamps = {}
    for item in jobs:
        path = Path(item["output"])
        load_field(path, kind)
        stamps[item["id"]] = {
            field: digest(Path(item[field]))
            for field in ("input", "output", "trace", "patch")
            if field in item
        }
    save(work / "hashes.json", stamps)


def job(work, stem, sample, **kwargs):
    path = work / (stem + ".sample")
    if isinstance(sample, Path):
        path.symlink_to(sample.resolve(strict=True))
    else:
        sample.astype("<f4").tofile(path)
    return dict(
        id=stem,
        sigma=float(SIGMA),
        input=str(path),
        output=str(work / (stem + ".clean")),
        **kwargs,
    )


def trace(base, previous, root, kind, runner):
    work = root / kind / "trace"
    work.mkdir(parents=True)
    enc = work.parent / "encode"
    stamps = read(enc / "fields.json")
    prev = previous / kind
    hashes = read(prev / "fields.json")
    noise = np.random.default_rng(SEED).standard_normal(SHAPES[kind], dtype=np.float32)
    jobs = []
    for arm in ARMS:
        for i in PAIRS:
            sources, _, _, _, delta, mask, _ = fields(base, prev, kind, i, hashes)
            rows = center_rows(mask)
            for view, z in zip(SUPPORTS, sources):
                if arm == "decoy":
                    key = key_for(i, view)
                    path = enc / (key + ".f32")
                    if stamps[key] != [
                        digest(root / "decoy" / (key + ".png")),
                        digest(path),
                    ]:
                        raise ValueError("Unverified decoy")
                    z = load_field(path, kind)
                for sign, amount in zip(SIGNS, (delta, -delta)):
                    sample = (1 - SIGMA) * (z + amount) + SIGMA * noise
                    packed = pack(sample) if kind == "ideo" else sample
                    if sign == "plus":
                        saved = packed.reshape(1024, -1)[rows]
                    elif not np.array_equal(saved, packed.reshape(1024, -1)[rows]):
                        raise ValueError("Direct intervention on a measured token")
                    stem = name(arm, i, view, sign)
                    if not jobs and kind == "qwen":
                        jobs.append(job(work, "warmup", packed))
                    jobs.append(
                        job(
                            work,
                            stem,
                            packed,
                            trace=str(work / (stem + ".trace")),
                            rows=rows,
                        )
                    )
    first = name("real", PAIRS[0], "near", "plus")
    jobs.append(job(work, "replay", work / (first + ".sample")))
    forward(base, work, kind, runner, jobs)
    archived = read(prev / "outputs.json")
    for item in jobs:
        if "trace" not in item:
            continue
        stem = item["id"]
        a = activations(Path(item["trace"]), kind, item["rows"])
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite trace")
        if stem.startswith("real-"):
            key = stem.replace("real-", "pivot-")
            if digest(Path(item["output"])) != archived[key]:
                raise ValueError(f"Archive mismatch: {stem}")
    if digest(work / "replay.clean") != digest(work / (first + ".clean")):
        raise ValueError("Untraced replay differs")
    print(kind, "32/32 archived predictions and replay byte-identical", flush=True)


def transplant(recipient, donor):
    """Swap only the signed gesture response. Keep the recipient midpoint to FP32."""
    r = np.asarray(recipient, dtype=float)
    d = np.asarray(donor, dtype=float)
    if r.shape != d.shape or len(r) != 2 or not np.isfinite([r, d]).all():
        raise ValueError("Expected a matched, finite +/- pair")
    mid = (r[0] + r[1]) * 0.5
    half = (d[0] - d[1]) * 0.5
    return np.stack([mid + half, mid - half]).astype("<f4")


def signed_step(recipient, donor):
    r, d = (np.asarray(x, dtype=np.float64) for x in (recipient, donor))
    if r.shape != d.shape or len(r) != 2 or not np.isfinite([r, d]).all():
        raise ValueError("Expected two matched finite sign pairs")
    return 0.5 * ((d[0] - d[1]) - (r[0] - r[1]))


def balanced_transplant(recipient, donor, target):
    """Match the L2 displacement of each sign while keeping the local midpoint."""
    r = np.asarray(recipient, dtype=np.float64)
    diff = signed_step(r, donor)
    norm = float(np.linalg.norm(diff))
    if not np.isfinite(target) or not 0 < target <= norm:
        raise ValueError("Degenerate or amplified intervention")
    step = (target / norm) * diff
    out = np.stack([r[0] + step, r[1] - step]).astype("<f4")
    if any(abs(np.linalg.norm(x) / target - 1) > 1e-5 for x in out - r):
        raise ValueError("Intervention lost precision in FP32")
    return out


def patch(base, previous, root, kind, runner, *, targets=None):
    work = root / kind / "patch"
    work.mkdir()
    ref = work.parent / "trace"
    profiles = read(work.parent / "profiles.json")
    sites = profiles["sites"]
    jobs = []
    cache = read(ref / "hashes.json")
    src = {j["id"]: j for j in read(ref / "jobs.json") if "trace" in j}
    if set(sites) != {"attn", "ffn"}:
        raise ValueError("Missing patch site")
    for stem, j in src.items():
        if any(digest(Path(j[k])) != v for k, v in cache[stem].items()):
            raise ValueError("Changed source before transplant")
    if kind == "qwen":
        jobs.append(
            job(work, "warmup", ref / (name("real", 16, "near", "plus") + ".sample"))
        )
    checks = []
    for arm in ARMS:
        for i in PAIRS:
            rows = src[name(arm, i, "near", "plus")]["rows"]
            inputs = {}
            for v in SUPPORTS:
                pair = []
                for s in SIGNS:
                    item = src[name(arm, i, v, s)]
                    if rows != item["rows"]:
                        raise ValueError("Unmatched source tokens")
                    pair.append(activations(Path(item["trace"]), kind, rows))
                inputs[v] = pair
            for branch, layer in sites.items():
                slot = 4 * layer + (1 if branch == "attn" else 3)
                for view, other in zip(SUPPORTS, reversed(SUPPORTS)):
                    local = np.stack([x[slot] for x in inputs[view]])
                    donor = np.stack([x[slot] for x in inputs[other]])
                    swapped = (
                        transplant(local, donor)
                        if targets is None
                        else balanced_transplant(local, donor, targets[branch][str(i)])
                    )
                    if np.array_equal(swapped, local):
                        raise ValueError(f"Empty intervention for {arm} {i} {branch}")
                    for k, sign in enumerate(SIGNS):
                        original = name(arm, i, view, sign)
                        sample = ref / (original + ".sample")
                        stem = branch + "-" + original
                        path = work / (stem + ".patch")
                        swapped[k].tofile(path)
                        knobs = dict(branch=branch, layer=layer, rows=rows)
                        if (
                            i == PAIRS[0]
                            and view == "near"
                            and sign == "plus"
                            and arm == "real"
                        ):
                            sham = "self-" + branch
                            own = work / (sham + ".patch")
                            transplant(local, local)[k].tofile(own)
                            jobs.append(
                                job(work, sham, sample, patch=str(own), **knobs)
                            )
                        checks.append((stem, slot, original, rows))
                        jobs.append(
                            job(
                                work,
                                stem,
                                sample,
                                patch=str(path),
                                trace=str(work / (stem + ".trace")),
                                **knobs,
                            )
                        )
    forward(base, work, kind, runner, jobs)
    control = name("real", PAIRS[0], "near", "plus")
    for branch in sites:
        if digest(work / ("self-" + branch + ".clean")) != cache[control]["output"]:
            raise ValueError("Self transplant changed native output")
    for stem, slot, original, rows in checks:
        a = activations(ref / (original + ".trace"), kind, rows)
        b = activations(work / (stem + ".trace"), kind, rows)
        if (
            not np.array_equal(a[:slot], b[:slot])
            or b[slot].tobytes() != (work / (stem + ".patch")).read_bytes()
            or np.array_equal(a[slot + 1], b[slot + 1])
        ):
            raise ValueError(f"Failed local intervention check at {stem}")
    save(
        work / "verified.json",
        dict(
            sites=sites,
            checks=[s for s, *_ in checks],
            self_swaps=len(sites),
            profiles=digest(work.parent / "profiles.json"),
            **({"targets": targets} if targets is not None else {}),
        ),
    )
    print(
        kind,
        "128 cross-swaps, two exact self-swaps and 128 traced swap checks",
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("encode", "trace", "patch"))
    cli.add_argument("kind", choices=WIDTH)
    cli.add_argument("base", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("runner", type=Path)
    a = cli.parse_args()
    action = {"encode": encode, "trace": trace, "patch": patch}[a.action]
    action(
        a.base.resolve(),
        a.previous.resolve(),
        a.root.resolve(),
        a.kind,
        a.runner.resolve(),
    )


if __name__ == "__main__":
    main()
