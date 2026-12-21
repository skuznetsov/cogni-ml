"""Decode paired Hy-Nomas segments with the native PixelUMM Metal driver.

The last five reference latents precede each 30-latent sample. The first
20 reconstructed frames are discarded after overlap blending. All arms share
the same explicit noise. Run with Torch 2.6 MPS.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path("/opt/mldata_ssd/models/hy-nomas")
UPSTREAM = ROOT / "upstream-911cea6458a8"
SHAPE = (30, 9, 16, 32)
STARTS = tuple(range(0, 26, 5))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spec/support"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def read_latents(path):
    z = np.load(path, allow_pickle=False)
    if z.shape != SHAPE or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError(f"{path}: expected finite float32 {SHAPE}")
    return z


def join(reference, sample):
    if reference.shape != SHAPE or sample.shape != SHAPE:
        raise ValueError("Unexpected segment shape")
    return np.concatenate((reference[-5:], sample), axis=0)


def write_f32(folder, name, x):
    path = folder / (name + ".f32")
    array = np.ascontiguousarray(x, dtype="<f4")
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite native input")
    with path.open("xb") as f:
        array.tofile(f)
    return path


def shared_inputs(folder):
    """Use the pinned source's noise indices and spatial tile permutation."""
    import torch
    import hy_nomas_pixelumm_reference as oracle
    import hy_nomas_pixelumm_real_input as real

    source, digest = oracle.load_upstream(UPSTREAM, verify_revision=False)
    if digest != real.UPSTREAM_MODEL_SHA256:
        raise ValueError("Unexpected PixelUMM source")
    _, _, autoencoder = real._load_modules(UPSTREAM)
    check_hash(Path(autoencoder.__file__), real.PIXELUMM_NOISE_SHA256)
    device = torch.device("mps")
    grid = (10, 18, 32)
    plan, _, _ = oracle.make_attention_plan(source, grid, tile=8)
    perm = torch.tensor(plan.permutation, dtype=torch.long, device=device)
    cos, sin = source.mrope_tables(source.QWEN3_8B_GEN, grid, device)
    # The five-frame T0 overlap starts at absolute latent 25.
    noise = autoencoder.PixelUMMDCAELatentDecoder._make_noise(
        SimpleNamespace(seed=42), torch.empty((1, 32, 60, 9, 16), device=device), 25, 60
    )
    inputs = dict(
        cos=cos.index_select(1, perm), sin=sin.index_select(1, perm), noise=noise
    )
    return {
        key: write_f32(folder, key, value.float().cpu().numpy())
        for key, value in inputs.items()
    }


def display(path):
    expected = (1, 3, 140, 288, 512)
    if path.stat().st_size != 4 * np.prod(expected):
        raise ValueError("Unexpected PixelUMM film size")
    data = np.memmap(path, dtype="<f4", shape=expected, mode="r")
    if not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
        raise ValueError("Bad display range")
    return data[0, :, 20:].transpose(1, 2, 3, 0)


def render(frames, folder, fps):
    from PIL import Image
    from hy_box_film_decode import SHEET_FRAMES, sheet

    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise FileExistsError(folder)
    if frames.shape != (120, 288, 512, 3) or not np.isfinite(frames).all():
        raise ValueError("Unexpected decoded frames")
    with tempfile.TemporaryDirectory(prefix=".i2v-", dir=folder.parent) as td:
        stage = Path(td) / "result"
        stage.mkdir()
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
            str(fps),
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
        proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        thumbs = []
        try:
            for i, a in enumerate(frames):
                frame = np.rint(np.clip(a * 255, 0, 255)).astype(np.uint8)
                proc.stdin.write(frame.tobytes())
                if i == 3:
                    Image.fromarray(frame).save(stage / "frame-003.png")
                if i in SHEET_FRAMES:
                    thumbs.append(
                        Image.fromarray(frame).resize(
                            (192, 108), Image.Resampling.LANCZOS
                        )
                    )
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
            sheet(thumbs).save(stage / "contact.png")
            stage.rename(folder)
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def main():
    import cv2
    from hy_box_i2v_motion import measure

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--decoder", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[9017, 35161, 52489])
    p.add_argument(
        "--control",
        action="store_true",
        help="Also decode the unchanged T0 as a stationary control",
    )
    args = p.parse_args()
    if not shutil.which("ffmpeg") or not args.decoder.is_file():
        p.error("ffmpeg and the native decoder are required")
    root = args.root
    source = json.loads((root / "reference.json").read_text())
    check_hash(root / "cube.png", source["image_sha256"])
    reference = read_latents(root / "reference.npy")
    if hashlib.sha256(reference.tobytes()).hexdigest() != source["reference_sha256"]:
        raise ValueError("Wrong reference latents")
    image = cv2.imread(str(root / "cube.png"))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        scratch = Path(tmp)
        shared = shared_inputs(scratch)
        common = [v for k, path in shared.items() for v in ("--" + k, str(path))]

        def decode(key, z, target, name):
            if target.exists():
                raise FileExistsError(target)
            latent = write_f32(
                scratch, key, join(reference, z).transpose(3, 0, 1, 2)[None]
            )
            output = scratch / (key + ".rgb")
            subprocess.run(
                [
                    str(args.decoder.resolve()),
                    *common,
                    "--latent",
                    str(latent),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            frames = display(output)
            # Measure before video compression. Use the entire textured table.
            bgr = np.rint(frames[:, :, :, ::-1] * 255).astype(np.uint8)
            result = measure(image, bgr, (0, 0, 1, 1), name)
            result["hashes"] = {
                k: sha256(v)
                for k, v in dict(shared, latent=latent, display=output).items()
            }
            render(frames, target, 24)
            (target / "motion.json").write_text(
                json.dumps(result, allow_nan=False) + "\n"
            )
            print(key, result["summary"], flush=True)
            del frames
            output.unlink()

        if args.control:
            decode("control", reference, root / "control", None)
        for seed in args.seeds:
            dest = root / f"seed{seed}"
            receipt = json.loads((dest / "run.json").read_text())
            if (
                receipt["seed"] != seed
                or not receipt["full_segment_attention"]
                or receipt["source"] != source["reference_sha256"]
            ):
                raise ValueError("Incorrect seed or history")
            for name in ("left", "right"):
                z = read_latents(dest / (name + ".npy"))
                arm = receipt["arms"][name]
                if (
                    arm["noise"] != receipt["noise"]
                    or arm["sha256"] != hashlib.sha256(z.tobytes()).hexdigest()
                ):
                    raise ValueError("Mismatched latent pair")
                decode(f"{seed}-{name}", z, dest / name, name)


if __name__ == "__main__":
    main()
