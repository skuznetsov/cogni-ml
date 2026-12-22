"""Decode marked continuation cases with the pinned native PixelUMM decoder."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

import hy_box_i2v_decode as decoder


def publish(stage, target):
    """Atomically move the directory without replacing an existing target."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        result = libc.renamex_np(os.fsencode(stage), os.fsencode(target), 4)
    elif sys.platform.startswith("linux"):
        result = libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(target), 1)
    else:
        raise RuntimeError("Exclusive directory rename is unavailable")
    if result:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(target))


def raw_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def read_reference(folder):
    source = json.loads((folder / "reference.json").read_text())
    decoder.check_hash(folder / "cube.png", source["image_sha256"])
    with Image.open(folder / "cube.png") as image:
        image.verify()
    reference = decoder.read_latents(folder / "reference.npy")
    if raw_hash(reference) != source["reference_sha256"]:
        raise ValueError(f"Wrong reference latents: {folder}")
    return source, reference


def read_case(folder, references):
    case = json.loads((folder / "case.json").read_text())
    seed = case["seed"]
    if type(seed) is not int or seed < 0 or folder.parent.name != f"seed{seed}":
        raise ValueError(f"Invalid seed: {folder}")
    if case["op"] != folder.name or case["reference"] not in references:
        raise ValueError(f"Invalid operation or reference: {folder}")
    source, reference = references[case["reference"]]
    if case["source"] != source["reference_sha256"]:
        raise ValueError(f"Wrong source: {folder}")
    for key in ("history", "noise", "sha256"):
        if not isinstance(case[key], str) or not re.fullmatch(
            r"[0-9a-f]{64}", case[key]
        ):
            raise ValueError(f"Invalid {key}: {folder}")
    sample = decoder.read_latents(folder / "sample.npy")
    if raw_hash(sample) != case["sha256"]:
        raise ValueError(f"Wrong sample: {folder}")
    return case, sample, reference


def check_pairs(jobs):
    noise = {}
    history = {}
    for case, _, _ in jobs:
        seed = case["seed"]
        key = (seed, case["reference"])
        if noise.setdefault(seed, case["noise"]) != case["noise"]:
            raise ValueError("Cases do not share seed noise")
        if history.setdefault(key, case["history"]) != case["history"]:
            raise ValueError("Cases do not share reference history")


def write_video(frames, stage):
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "512x288",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(stage / "preview.mp4"),
    ]
    rgb = np.lib.format.open_memmap(
        stage / "rgb.npy", mode="w+", dtype=np.uint8, shape=(120, 288, 512, 3)
    )
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for i, frame in enumerate(frames):
            rgb[i] = np.rint(frame * 255).astype(np.uint8)
            proc.stdin.write(rgb[i].tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
        rgb.flush()
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    return decoder.sha256(stage / "rgb.npy"), raw_hash(rgb)


def decode_case(folder, job, shared, executable):
    case, sample, reference = job
    target = folder / "decoded"
    if os.path.lexists(target):
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(prefix=".marked-", dir=folder) as tmp:
        work = Path(tmp)
        stage = work / "decoded"
        stage.mkdir()
        latent = decoder.write_f32(
            work, "latent", decoder.join(reference, sample).transpose(3, 0, 1, 2)[None]
        )
        output = work / "display.rgb"
        common = [v for key, path in shared.items() for v in ("--" + key, str(path))]
        subprocess.run(
            [
                str(executable),
                *common,
                "--latent",
                str(latent),
                "--output",
                str(output),
            ],
            check=True,
        )
        frames = decoder.display(output)
        file_hash, rgb_hash = write_video(frames, stage)
        hashes = {
            key: decoder.sha256(path)
            for key, path in dict(shared, latent=latent, display=output).items()
        }
        hashes.update(
            rgb_npy=file_hash,
            rgb_raw=rgb_hash,
            preview=decoder.sha256(stage / "preview.mp4"),
        )
        (stage / "hashes.json").write_text(
            json.dumps(dict(case=case, hashes=hashes), indent=2, allow_nan=False) + "\n"
        )
        if os.path.lexists(target):
            raise FileExistsError(target)
        publish(stage, target)
    print(target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--decoder", type=Path, required=True)
    args = parser.parse_args()
    executable = args.decoder.resolve()
    if (
        not executable.is_file()
        or not os.access(executable, os.X_OK)
        or not shutil.which("ffmpeg")
    ):
        parser.error("Executable native decoder and ffmpeg are required")
    root = args.root.resolve()
    folders = [p.resolve() for p in args.cases]
    if len(set(folders)) != len(folders):
        parser.error("Duplicate case directory")
    for folder in folders:
        if folder.parent.parent != root:
            raise ValueError(f"Case outside root: {folder}")
        if os.path.lexists(folder / "decoded"):
            raise FileExistsError(folder / "decoded")
    references = {name: read_reference(root / name) for name in ("red", "blue")}
    jobs = [read_case(folder, references) for folder in folders]
    check_pairs(jobs)
    with tempfile.TemporaryDirectory(prefix=".marked-inputs-") as tmp:
        shared = decoder.shared_inputs(Path(tmp))
        for folder, job in zip(folders, jobs):
            decode_case(folder, job, shared, executable)


if __name__ == "__main__":
    main()
