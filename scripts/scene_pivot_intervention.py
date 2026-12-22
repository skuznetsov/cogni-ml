"""Local finite VAE translation versus a grid tangent on a frozen lever probe."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np

from scene_rank_images import (
    SEED,
    SHAPES,
    SIGMA,
    digest,
    pack,
    read_field,
    read_text,
    unpack,
)
from scene_rank_inputs import SUPPORTS, render, surface
from scene_response_inputs import gesture_window, injection
from scene_response_pivot import center_mask, center_score, pair

PAIRS = range(16, 24)
MOTIONS = ("translate", *SUPPORTS)


def load_field(path, kind):
    x = read_field(path, SHAPES[kind])
    return unpack(x) if kind == "ideo" else x


def key_for(index, view):
    return f"pivot-{index:03d}-{view}"


def encode(base, work, kind, runner):
    """Re-encode both views of each still and every signed displacement."""
    work.mkdir(parents=True, exist_ok=False)
    jobs = []
    for i in PAIRS:
        data = surface(i)
        for motion, distance in [("still", 0)] + [
            (m, d) for m in MOTIONS for d in (4, -4)
        ]:
            views = render(data, "translate" if not distance else motion, distance)
            for view, rgb in zip(SUPPORTS, views):
                key = key_for(i, view)
                stem = f"{key}-{motion}-{distance}"
                image = work / (stem + ".png")
                if not cv2.imwrite(str(image), rgb[:, :, ::-1]):
                    raise OSError(image)
                if not distance and digest(image) != digest(base / (key + ".png")):
                    raise ValueError(f"Different source for {key}")
                jobs.append(
                    dict(id=stem, image=str(image), output=str(work / (stem + ".f32")))
                )
    manifest = work / "encode.json"
    manifest.write_text(json.dumps(jobs))
    if kind == "qwen":
        subprocess.run([runner, "encode", manifest, work], check=True)
    else:
        subprocess.run(
            [runner, "encode-batch", os.environ["IDEO"], manifest], check=True
        )
    hashes = {}
    for job in jobs:
        path = Path(job["output"])
        field = load_field(path, kind)
        if job["id"].endswith("-still-0"):
            key = job["id"].removesuffix("-still-0")
            with np.load(base / kind / (key + ".npz")) as prev:
                if field.tobytes() != prev["source"].tobytes():
                    raise ValueError(f"Native encoding changed for {key}")
        hashes[job["id"]] = digest(path)
    (work / "fields.json").write_text(json.dumps(hashes, indent=2))
    print(kind, len(hashes), "encodings, all 16 stills byte-identical", flush=True)


def unit(x):
    x = np.asarray(x, dtype=float)
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Undefined direction")
    return x / norm


def shared_delta(translation, original, point, mask):
    """Match the pair's mean L2 norm. Neither support gets a distinct hint."""
    direction = translation * gesture_window(translation.shape, point)[..., None]
    magnitude = np.mean([np.linalg.norm(d.astype(float)) for d in original])
    delta = (unit(direction) * magnitude).astype("<f4")
    if np.any(delta[mask]) or not magnitude or not np.isfinite(delta).all():
        raise ValueError("Invalid or nonlocal grip perturbation")
    return delta


def fields(base, work, kind, i, hashes):
    _, point, drag, center = pair(i)
    scale = np.linalg.norm(point - center) / 138
    mask = center_mask(SHAPES[kind], center, drag, scale)
    sources, responses, old = [], [], []
    bank = {m: [] for m in MOTIONS}
    for view in SUPPORTS:
        key = key_for(i, view)

        def read(suffix):
            name = f"{key}-{suffix}"
            path = work / (name + ".f32")
            if digest(path) != hashes[name]:
                raise ValueError(f"Changed VAE input field {name}")
            return load_field(path, kind)

        z = read("still-0")
        d = injection(z, point, drag)
        with np.load(base / kind / (key + ".npz")) as a:
            if (
                a["seed"] != SEED
                or np.float32(a["sigma"]) != SIGMA
                or z.tobytes() != a["source"].tobytes()
                or not np.array_equal(a["delta"], d)
                or np.any(d[mask])
            ):
                raise ValueError(f"Different archived intervention for {key}")
            responses.append(a["minus"].astype(float) - a["plus"])
        sources.append(z)
        old.append(d)
        # The separator precedes a signed distance, so --4 denotes negative four.
        for motion in MOTIONS:
            bank[motion].append(
                read(f"{motion}-4").astype(float) - read(f"{motion}--4")
            )
    templates = {m: np.mean(values, axis=0) for m, values in bank.items()}
    delta = shared_delta(templates.pop("translate"), old, point, mask)
    rotations = [bank[m][j] for j, m in enumerate(SUPPORTS)]
    return sources, old, responses, templates, delta, mask, rotations


def forward(base, work, kind, runner):
    hashes = json.loads((work / "fields.json").read_text())
    scratch = work / "forward"
    scratch.mkdir()
    noise = np.random.default_rng(SEED).standard_normal(SHAPES[kind], dtype=np.float32)
    jobs = []

    def add(name, x):
        path = scratch / (name + ".sample")
        (pack(x) if kind == "ideo" else x).astype("<f4").tofile(path)
        jobs.append(
            dict(
                id=name,
                sigma=float(SIGMA),
                input=str(path),
                output=str(scratch / (name + ".clean")),
            )
        )

    for i in PAIRS:
        sources, old, _, _, delta, mask, _ = fields(base, work, kind, i, hashes)
        for view, z, original in zip(SUPPORTS, sources, old):
            key = key_for(i, view)
            control = (1 - SIGMA) * (z + original) + SIGMA * noise
            if not jobs:
                if kind == "qwen":
                    add("warmup", control)
                add("control", control)
            for sign, amount in (("plus", delta), ("minus", -delta)):
                sample = (1 - SIGMA) * (z + amount) + SIGMA * noise
                if not np.array_equal(sample[mask], control[mask]):
                    raise ValueError("Direct input at the center changed")
                add(f"{key}-{sign}", sample)
    first = key_for(PAIRS[0], "near") + "-plus"
    add("replay", load_field(scratch / (first + ".sample"), kind))
    manifest = scratch / "jobs.json"
    manifest.write_text(json.dumps(jobs))
    if kind == "qwen":
        (scratch / "cond").symlink_to((base / kind / "cond").resolve(strict=True))
        subprocess.run([runner, "run", manifest, scratch], check=True)
    else:
        text, tokens = read_text(base / kind / "work/neutral/input.safetensors")
        (scratch / "text.f32").write_bytes(text)
        subprocess.run(
            [
                runner,
                "forward",
                os.environ["NF4"],
                scratch / "text.f32",
                str(tokens),
                str(float(SIGMA)),
                manifest,
            ],
            check=True,
        )
    if digest(scratch / "replay.clean") != digest(scratch / (first + ".clean")):
        raise ValueError("First and replay outputs differ")
    with np.load(base / kind / (key_for(PAIRS[0], "near") + ".npz")) as original:
        if (
            load_field(scratch / "control.clean", kind).tobytes()
            != original["plus"].tobytes()
        ):
            raise ValueError("Archived forward control changed")
    print(kind, "archived control and new replay byte-identical", flush=True)
    (work / "outputs.json").write_text(
        json.dumps({j["id"]: digest(Path(j["output"])) for j in jobs}, indent=2)
    )


def contrast(responses, templates, mask):
    """Both members are tested against exactly the same two unit vectors."""
    a, b = (unit(templates[m][mask]) for m in SUPPORTS)
    direction = a - b
    if np.linalg.norm(direction) < 1e-10:
        raise ValueError("Rotation hypotheses are indistinguishable")
    return [float(np.sum(unit(r[mask]) * direction)) for r in responses]


def counts(rows):
    gaps = np.asarray(rows, dtype=float)
    if (
        gaps.ndim != 2
        or gaps.shape[1] != 2
        or not len(gaps)
        or not np.isfinite(gaps).all()
    ):
        raise ValueError("Expected finite near/far pairs")
    near, far = gaps.T
    return dict(
        paired=int(np.sum((near > 0) & (far < 0))),
        reverse=int(np.sum((near < 0) & (far > 0))),
        hits=int(np.sum(near > 0) + np.sum(far < 0)),
        prefer_near=int(np.sum(gaps > 0)),
        ties=int(np.sum(gaps == 0)),
        ordered=int(np.sum(near > far)),
    )


def endpoints(base, rank, kind):
    """Read clean candidate encodings, never endpoint denoiser predictions."""
    from scene_rank_inputs import prepare

    rows = json.loads((rank / "cases.json").read_text())
    if rows != prepare(rank, verify=True):
        raise ValueError("Changed candidate design")
    cache = rank / kind / "work"
    stamp = json.loads((cache / "encodings.json").read_text())
    images = dict(stamp["cases"])
    result = {}
    for row in rows:
        if row["motion"] not in SUPPORTS:
            continue
        i, view, key = row["pair"], row["support"], row["id"]
        path = cache / (key + ".f32")
        if (
            digest(base / (key_for(i, view) + ".png")) != digest(Path(row["source"]))
            or images[key][-1] != [row["frames"][-1], digest(Path(row["frames"][-1]))]
            or stamp["fields"][key] != digest(path)
        ):
            raise ValueError(f"Stale endpoint {key}")
        result[i, view, row["motion"]] = load_field(path, kind)
    return result


def score(base, rank, work, kind):
    targets = endpoints(base, rank, kind)
    hashes = json.loads((work / "fields.json").read_text())
    outputs = json.loads((work / "outputs.json").read_text())
    previous = json.loads((base / kind / "pivot.json").read_text())["pairs"]

    def clean(stem):
        path = work / "forward" / (stem + ".clean")
        if digest(path) != outputs[stem]:
            raise ValueError(f"Changed forward output {stem}")
        return load_field(path, kind)

    first = key_for(PAIRS[0], "near")
    if clean("replay").tobytes() != clean(first + "-plus").tobytes():
        raise ValueError("Replay check failed")
    with np.load(base / kind / (first + ".npz")) as control:
        if clean("control").tobytes() != control["plus"].tobytes():
            raise ValueError("Different native control")
    pairs = []
    for i in PAIRS:
        _, point, drag, center = pair(i)
        scale = np.linalg.norm(point - center) / 138
        zs, old, archived, symmetric, delta, mask, rotations = fields(
            base, work, kind, i, hashes
        )
        empirical = []
        one_sided = {m: [] for m in SUPPORTS}
        for view, z in zip(SUPPORTS, zs):
            key = key_for(i, view)
            empirical.append(clean(key + "-minus").astype(float) - clean(key + "-plus"))
            for m in SUPPORTS:
                one_sided[m].append(targets[i, view, m].astype(float) - z)
        endpoint = {m: np.mean(v, axis=0) for m, v in one_sided.items()}
        # Each control uses the correct motion from its own view, not the average.
        oracle = [one_sided[m][j] for j, m in enumerate(SUPPORTS)]
        margins = {
            "actual_rotation_16": contrast(oracle, endpoint, mask),
            "actual_rotation_4": contrast(rotations, symmetric, mask),
        }
        for name, responses in (("grid", archived), ("vae", empirical)):
            margins[name + "_16"] = contrast(responses, endpoint, mask)
            margins[name + "_4"] = contrast(responses, symmetric, mask)
            # Along drag is the far hypothesis, hence the minus sign here.
            margins[name + "_gradient"] = [
                -center_score(z, r, center, drag, scale)["parallel"]
                for z, r in zip(zs, responses)
            ]
        prev = previous[i - PAIRS.start]
        if prev["index"] != i or not np.allclose(
            margins["grid_gradient"],
            [-prev[v]["parallel"] for v in SUPPORTS],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("Original center readout not reproduced")
        pairs.append(
            dict(
                index=i,
                cells=int(mask.sum()),
                margins=margins,
                grip_cosine=[float(np.sum(unit(delta) * unit(d))) for d in old],
                response_cosine=[
                    float(np.sum(unit(a[mask]) * unit(b[mask])))
                    for a, b in zip(archived, empirical)
                ],
            )
        )
    totals = {k: counts([p["margins"][k] for p in pairs]) for k in pairs[0]["margins"]}
    return dict(model=kind, seed=SEED, sigma=float(SIGMA), totals=totals, pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path, help="Paired pivot archive")
    p.add_argument("rank", type=Path, help="Endpoint ranking archive")
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=SHAPES)
    p.add_argument(
        "--runner", type=Path, help="Run fresh VAE and DiT instead of rescoring"
    )
    args = p.parse_args()
    base, rank, out = (v.resolve() for v in (args.base, args.rank, args.out))
    work = out / args.kind
    if args.runner:
        runner = args.runner.resolve(strict=True)
        encode(base, work, args.kind, runner)
        forward(base, work, args.kind, runner)
    report = score(base, rank, work, args.kind)
    (out / f"{args.kind}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
