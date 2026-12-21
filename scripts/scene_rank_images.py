"""Rank candidate endpoints with one frozen, text-conditioned denoiser call each."""

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

SIGMA = np.float32(0.35)
SEED = 31415
REPLICATION_SEED = 271828
SHAPES = {"qwen": (32, 32, 64), "ideo": (64, 64, 32)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(root, replication=False):
    rows = json.loads((root / "cases.json").read_text())
    count, first = (32, 40) if replication else (64, 16)
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"Expected {count} cases")
    seen = set()
    for row in rows:
        key = row["id"]
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", key)
            or key in seen
        ):
            raise ValueError("Invalid or duplicate case id")
        seen.add(key)
        if type(row.get("pair")) is not int or not first <= row["pair"] < first + 8:
            raise ValueError("Pair index outside requested split")
        if not isinstance(row["frames"], list) or len(row["frames"]) != 4:
            raise ValueError("Expected four frames")
        for name in [row["source"], *row["frames"]]:
            path = Path(name)
            if not path.is_absolute():
                raise ValueError("Expected absolute image paths")
            with Image.open(path) as image:
                if image.format != "PNG" or image.size != (512, 512):
                    raise ValueError(f"Expected a 512x512 PNG: {path}")
                image.verify()
    return rows


def fingerprint(rows, runner, model, kind):
    return {
        "kind": kind,
        "runner_sha256": digest(runner),
        "model": str(model.resolve()) if model else None,
        "qwen_model": os.environ.get("QWEN_IMAGE21_MODEL_DIR")
        if kind == "qwen"
        else None,
        "cases": [
            [r["id"], [[p, digest(Path(p))] for p in [r["source"], *r["frames"]]]]
            for r in rows
        ],
    }


def read_field(path, shape):
    x = np.fromfile(path, dtype="<f4")
    if x.size != np.prod(shape) or not np.isfinite(x).all():
        raise ValueError(f"Invalid field: {path}")
    return x.reshape(shape)


def unpack(x):
    return x.reshape(32, 32, 2, 2, 32).transpose(0, 2, 1, 3, 4).reshape(64, 64, 32)


def pack(x):
    return x.reshape(32, 2, 32, 2, 32).transpose(0, 2, 1, 3, 4).reshape(-1)


def read_text(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 16 * 1024 * 1024:
            raise ValueError("Invalid safetensors header")
        entry = json.loads(f.read(size))["text"]
        if entry["dtype"] != "F32" or len(entry["shape"]) != 2:
            raise ValueError("Expected a two-dimensional F32 text tensor")
        start, end = entry["data_offsets"]
        f.seek(8 + size + start)
        data = f.read(end - start)
    if (
        len(data) != int(np.prod(entry["shape"])) * 4
        or not np.isfinite(np.frombuffer(data, "<f4")).all()
    ):
        raise ValueError("Invalid text tensor")
    return data, entry["shape"][0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("kind", choices=SHAPES)
    p.add_argument("--runner", type=Path, required=True)
    p.add_argument("--conditioning", type=Path)
    p.add_argument("--model", type=Path, help="Ideogram VAE model directory")
    p.add_argument(
        "--packed-model", type=Path, help="Ideogram packed transformer directory"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--encode-only", action="store_true")
    mode.add_argument("--forward-only", action="store_true")
    p.add_argument(
        "--replication",
        action="store_true",
        help="Rotation-only split and new common noise",
    )
    args = p.parse_args()
    seed = REPLICATION_SEED if args.replication else SEED
    root = args.root.resolve()
    runner = args.runner.resolve(strict=True)
    rows = load_cases(root, args.replication)
    kind = args.kind
    if kind == "ideo" and not args.forward_only and not args.model:
        p.error("Ideogram encoding requires --model")
    if kind == "ideo" and not args.encode_only and not args.packed_model:
        p.error("Ideogram forward requires --packed-model")
    if not args.encode_only and not args.conditioning:
        p.error("Forward requires --conditioning")
    # Forward-only may omit the VAE path because its identity is recorded at encoding.
    out = root / kind
    work = out / "work"
    stamp = work / "encodings.json"
    if not args.forward_only:
        out.mkdir(exist_ok=False)
        work.mkdir()
        expected = fingerprint(rows, runner, args.model, kind)
        jobs = [{"id": r["id"], "image": r["frames"][-1]} for r in rows]
        if kind == "qwen":
            manifest = work / "encode.json"
            manifest.write_text(json.dumps(jobs))
            subprocess.run([runner, "encode", manifest, work], check=True)
        else:
            for job in jobs:
                job["output"] = str(work / (job["id"] + ".f32"))
            manifest = work / "encode.json"
            manifest.write_text(json.dumps(jobs))
            subprocess.run(
                [runner, "encode-batch", args.model.resolve(), manifest], check=True
            )
        expected["fields"] = {r["id"]: digest(work / (r["id"] + ".f32")) for r in rows}
        for r in rows:
            read_field(work / (r["id"] + ".f32"), SHAPES[kind])
        stamp.write_text(json.dumps(expected, indent=2))
    if args.encode_only:
        return
    saved = json.loads(stamp.read_text())
    model = args.model
    if kind == "ideo" and model is None:
        model = Path(saved["model"])
    expected = fingerprint(rows, runner, model, kind)
    expected["fields"] = {r["id"]: digest(work / (r["id"] + ".f32")) for r in rows}
    if saved != expected:
        raise ValueError("Encoding inputs or runner changed")
    if (work / "forward.json").exists() or any(out.glob("*.npz")):
        raise ValueError("Forward output already exists; use a fresh directory")
    if kind == "qwen":
        (work / "cond").symlink_to(
            args.conditioning.resolve(strict=True), target_is_directory=True
        )
    else:
        text, tokens = read_text(args.conditioning.resolve(strict=True))
        (work / "text.f32").write_bytes(text)
    shape = SHAPES[kind]
    noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
    targets = {}
    jobs = []
    # Internal numeric names cannot collide with user-supplied case IDs.
    for i, r in enumerate(rows):
        z = read_field(work / (r["id"] + ".f32"), shape)
        if kind == "ideo":
            z = unpack(z)
        targets[r["id"]] = z
        x = (np.float32(1) - SIGMA) * z + SIGMA * noise
        raw = pack(x) if kind == "ideo" else x.reshape(-1)
        inp = work / f"sample-{i}.input"
        raw.astype("<f4").tofile(inp)
        jobs.append(
            {
                "id": f"sample-{i}",
                "sigma": float(SIGMA),
                "input": str(inp),
                "output": str(work / f"sample-{i}.clean"),
            }
        )
    replay = dict(jobs[0], id="replay", output=str(work / "replay.clean"))
    if kind == "qwen":
        # Build the prefix before measuring any sample.
        warm = dict(jobs[0], id="warmup")
        for job in [warm, replay]:
            (work / (job["id"] + ".sample")).write_bytes(
                Path(job["input"]).read_bytes()
            )
        for job in jobs:
            Path(job["input"]).rename(work / (job["id"] + ".sample"))
        order = [warm, *jobs, replay]
    else:
        order = [*jobs, replay]
    manifest = work / "forward.json"
    manifest.write_text(json.dumps(order))
    if kind == "qwen":
        subprocess.run([runner, "run", manifest, work], check=True)
    else:
        subprocess.run(
            [
                runner,
                "forward",
                args.packed_model.resolve(),
                work / "text.f32",
                str(tokens),
                str(float(SIGMA)),
                manifest,
            ],
            check=True,
        )
    first = Path(jobs[0]["output"]) if kind == "ideo" else work / "sample-0.clean"
    last = Path(replay["output"]) if kind == "ideo" else work / "replay.clean"
    if first.read_bytes() != last.read_bytes():
        raise RuntimeError("Native replay differs from first measured output")
    predictions = []
    for i in range(len(rows)):
        pred = read_field(work / f"sample-{i}.clean", shape)
        predictions.append(unpack(pred) if kind == "ideo" else pred)
    for r, pred in zip(rows, predictions):
        np.savez(
            out / (r["id"] + ".npz"),
            target=targets[r["id"]],
            prediction=pred,
            sigma=SIGMA,
            seed=np.int64(seed),
        )


if __name__ == "__main__":
    main()
