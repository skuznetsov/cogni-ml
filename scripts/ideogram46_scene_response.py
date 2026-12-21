"""Prepare and score inputs for the frozen native Ideogram response runner."""

import argparse
import json
import hashlib
import struct
import subprocess
from pathlib import Path

import numpy as np


def unpack(x):
    return x.reshape(32, 32, 2, 2, 32).transpose(0, 2, 1, 3, 4).reshape(64, 64, 32)


def pack(x):
    return x.reshape(32, 2, 32, 2, 32).transpose(0, 2, 1, 3, 4).reshape(-1)


def manifest(rows, model):
    return {
        "model": str(model.resolve()),
        "geometry": [512, 512],
        "prompt": "A photograph of objects on a surface.",
        "images": {
            r["id"]: hashlib.sha256(Path(r["image"]).read_bytes()).hexdigest()
            for r in rows
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--packed-model", type=Path, required=True)
    p.add_argument("--runner", required=True)
    p.add_argument("--prepare", default="build/ideogram46-prepare-native-input")
    p.add_argument("--seed", type=int, default=1729, help="shared noise seed")
    p.add_argument(
        "--reuse",
        action="store_true",
        help="reuse validated native VAE and text encodings",
    )
    p.add_argument(
        "--replay",
        action="store_true",
        help="repeat the first plus input after all forwards",
    )
    args = p.parse_args()
    root = args.root.resolve()
    from scene_response_inputs import injection, requests

    rows = requests(root / "cases.json")

    work = root / "ideo" / "work"
    work.mkdir(parents=True, exist_ok=True)
    out = work.parent
    neutral = work / "neutral"
    manifest_path = work / "encodings.json"
    expected = manifest(rows, args.model)
    if args.reuse:
        if (
            not manifest_path.exists()
            or json.loads(manifest_path.read_text()) != expected
        ):
            raise ValueError("Encoding manifest does not match the current inputs")
        if not (neutral / "input.safetensors").exists() or any(
            not (work / (r["id"] + ".f32")).exists() for r in rows
        ):
            raise ValueError("Cached encoding missing")
    if not args.reuse:
        if neutral.exists():
            raise ValueError(
                "Neutral encoding already exists; use --reuse or a fresh root"
            )

        subprocess.run(
            [
                args.prepare,
                str(args.model),
                str(neutral),
                "512",
                "512",
                "1729",
                "A photograph of objects on a surface.",
            ],
            check=True,
        )
    with (neutral / "input.safetensors").open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        entry = header["text"]
        start, end = entry["data_offsets"]
        f.seek(8 + n + start)
        text = f.read(end - start)
    text_path = work / "text.f32"
    text_path.write_bytes(text)
    enc_jobs = [
        {"image": r["image"], "output": str(work / (r["id"] + ".f32"))}
        for r in rows
        if not args.reuse
    ]
    enc_file = work / "encode.json"
    enc_file.write_text(json.dumps(enc_jobs))
    if enc_jobs:
        subprocess.run(
            [args.runner, "encode-batch", str(args.model), str(enc_file)], check=True
        )
    if not args.reuse:
        manifest_path.write_text(json.dumps(expected, indent=2))
    jobs = []
    arrays = {}
    t = np.float32(0.35)
    noise = np.random.default_rng(args.seed).standard_normal(
        (64, 64, 32), dtype=np.float32
    )
    for row in rows:
        ident = row["id"]
        source = unpack(np.fromfile(work / (ident + ".f32"), dtype="<f4"))
        delta = np.asarray(
            injection(source, row["point"], row["drag"]), dtype=np.float32
        )
        assert delta.shape == source.shape and np.isfinite(delta).all()
        arrays[ident] = (source, delta)
        for sign in ("plus", "minus"):
            sample = (1 - t) * (
                source + (delta if sign == "plus" else -delta)
            ) + t * noise
            inp = work / (ident + "-" + sign + "-input.f32")
            result = work / (ident + "-" + sign + "-clean.f32")
            pack(sample).astype("<f4").tofile(inp)
            jobs.append({"input": str(inp), "output": str(result)})
    if args.replay:
        jobs.append(
            {"input": jobs[0]["input"], "output": str(work / "replay-plus-clean.f32")}
        )
    jobs_file = work / "forward.json"
    jobs_file.write_text(json.dumps(jobs))
    subprocess.run(
        [
            args.runner,
            "forward",
            str(args.packed_model),
            str(text_path),
            str(entry["shape"][0]),
            str(float(t)),
            str(jobs_file),
        ],
        check=True,
    )
    if args.replay:
        original = np.fromfile(jobs[0]["output"], dtype="<f4")
        replay = np.fromfile(work / "replay-plus-clean.f32", dtype="<f4")
        report = {
            "identical": bool(original.tobytes() == replay.tobytes()),
            "max_abs": float(np.max(np.abs(original - replay))),
        }
        (out / "replay.json").write_text(json.dumps(report, indent=2))
        if not report["identical"]:
            raise RuntimeError("Native replay differs from the first plus output")
    for ident, (source, delta) in arrays.items():
        plus = unpack(np.fromfile(work / (ident + "-plus-clean.f32"), dtype="<f4"))
        minus = unpack(np.fromfile(work / (ident + "-minus-clean.f32"), dtype="<f4"))
        temporary = out / (ident + ".tmp")
        with temporary.open("wb") as f:
            np.savez(
                f,
                source=source,
                delta=delta,
                plus=plus,
                minus=minus,
                sigma=t,
                seed=np.int64(args.seed),
            )
        temporary.replace(out / (ident + ".npz"))


if __name__ == "__main__":
    main()
