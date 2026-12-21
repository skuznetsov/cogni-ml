"""Paired finite differences with the frozen native Qwen Image 2.1 transformer."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from scene_response_inputs import injection, requests


def read(path):
    z = np.fromfile(path, dtype="<f4").reshape(32, 32, 64)
    if not np.isfinite(z).all():
        raise ValueError(f"Non-finite array in {path}")
    return z


def fingerprints(rows, out):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return dict(
        vae=str(Path(os.environ["QWEN_IMAGE21_MODEL_DIR"]).resolve(strict=True)),
        frames={
            r["id"]: [digest(Path(r["image"])), digest(out / (r["id"] + ".f32"))]
            for r in rows
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Use already encoded sources from this same run",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "qwen"
    binary = out / "probe"
    manifest = root / "cases.json"
    rows = requests(manifest)
    if not 0 < args.sigma < 1:
        raise ValueError("Invalid sigma")
    stamp = out / "encodings.json"
    if args.reuse:
        if json.loads(stamp.read_text()) != fingerprints(rows, out):
            raise ValueError("Cached sources or VAE directory changed")
    else:
        subprocess.run([binary, "encode", manifest, out], check=True)
        stamp.write_text(json.dumps(fingerprints(rows, out), indent=2))
    t = np.float32(args.sigma)
    noise = np.random.default_rng(args.seed).standard_normal(
        (32, 32, 64), dtype=np.float32
    )
    jobs = []
    for row in rows:
        key = row["id"]
        source = read(out / (key + ".f32"))
        delta = injection(source, row["point"], row["drag"])
        for sign, d in (("plus", delta), ("minus", -delta)):
            name = key + "-" + sign
            sample = (1 - t) * (source + d) + t * noise
            sample.astype("<f4").tofile(out / (name + ".sample"))
            jobs.append(dict(id=name, sigma=args.sigma))
    # Challenge stale cache reuse and numerical drift after visiting other scenes.
    first = jobs[0]["id"]
    check = first + "-replay"
    (out / (check + ".sample")).write_bytes((out / (first + ".sample")).read_bytes())
    jobs.append(dict(id=check, sigma=args.sigma))
    # The initial prefix build uses a different projection shape. Keep every
    # measured branch, including the first plus, on the cached suffix path.
    warmup = first + "-warmup"
    (out / (warmup + ".sample")).write_bytes((out / (first + ".sample")).read_bytes())
    jobs.insert(0, dict(id=warmup, sigma=args.sigma))
    job = out / "jobs.json"
    job.write_text(json.dumps(jobs))
    subprocess.run([binary, "run", job, out], check=True)
    a, b = (read(out / (k + ".clean")) for k in (first, check))
    print("Replay maximum absolute difference", np.max(abs(a - b)))
    if a.tobytes() != b.tobytes():
        raise ValueError("Replay changed after intervening requests")
    for row in rows:
        key = row["id"]
        source = read(out / (key + ".f32"))
        np.savez(
            out / (key + ".npz"),
            source=source,
            delta=injection(source, row["point"], row["drag"]),
            plus=read(out / (key + "-plus.clean")),
            minus=read(out / (key + "-minus.clean")),
            sigma=args.sigma,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
