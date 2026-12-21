"""Decode T2V latent sequences into diagnostic films and temporal contact sheets.

Uses the pinned DCAE-V loader and the production non-overlapping 10-latent
causal tile grid. Each arm starts with its own empty cache. Frames are streamed
to ffmpeg, keeping only one decoded tile and small thumbnails at a time.
These previews are decoder reconstructions, not physical-motion measurements.
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

TILE = 10
FRAMES_PER_LATENT = 4
HEIGHT, WIDTH = 288, 512
LATENT_SHAPE = (30, 9, 16, 32)
SHEET_FRAMES = tuple(range(0, 120, 8)) + (119,)


def read_latents(path):
    a = np.load(path, allow_pickle=False)
    if a.shape != LATENT_SHAPE or a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError(f"{path}: expected finite float32 {LATENT_SHAPE}")
    return a


def tiles(latents):
    """Match upstream temporal_tiled_decode's global tile boundaries."""
    for start in range(0, len(latents), TILE):
        yield latents[start : start + TILE]


def decoded_tiles(model, latents, device="mps"):
    import torch

    cache = {}
    with torch.inference_mode():
        for tile in tiles(latents):
            # HWC with time -> BCTHW, raw encoder latent scale.
            z = torch.from_numpy(tile.copy()).permute(3, 0, 1, 2)[None]
            z = z.to(device=device, dtype=torch.bfloat16).contiguous()
            out = model(z, cache, "decoder.")
            expected = (1, 3, len(tile) * FRAMES_PER_LATENT, HEIGHT, WIDTH)
            if tuple(out.shape) != expected:
                raise ValueError(
                    f"Decoder produced {tuple(out.shape)}, expected {expected}"
                )
            # Transfer as BF16 to CPU before expanding to float32.
            frames = out[0].permute(1, 2, 3, 0).contiguous().cpu().float().numpy()
            del out, z
            if not np.isfinite(frames).all():
                raise ValueError("Nonfinite decoder output")
            yield np.rint(np.clip((frames + 1) * 127.5, 0, 255)).astype(np.uint8)


def sheet(thumbnails):
    if len(thumbnails) != len(SHEET_FRAMES):
        raise ValueError("Incomplete contact sheet")
    w, h, label = 192, 108, 18
    columns = 4
    canvas = Image.new(
        "RGB", (columns * w, ((len(thumbnails) + 3) // 4) * (h + label)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    for i, (frame, thumb) in enumerate(zip(SHEET_FRAMES, thumbnails, strict=True)):
        x, y = (i % columns) * w, (i // columns) * (h + label)
        canvas.paste(thumb, (x, y))
        draw.text((x + 4, y + h + 2), f"Frame {frame}", fill="black")
    return canvas


def render(model, latents, folder, fps):
    """Write into a fresh directory, publishing only after ffmpeg succeeds."""
    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(prefix=".film-", dir=folder.parent) as temp:
        temp = Path(temp)
        movie = temp / "preview.mp4"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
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
            str(movie),
        ]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        thumbnails = []
        cursor = 0
        try:
            for block in decoded_tiles(model, latents):
                for frame in block:
                    proc.stdin.write(frame.tobytes())
                    if cursor in SHEET_FRAMES:
                        thumbnails.append(
                            Image.fromarray(frame).resize(
                                (192, 108), Image.Resampling.LANCZOS
                            )
                        )
                    cursor += 1
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg failed")
            if cursor != 120:
                raise ValueError(f"Expected 120 frames, got {cursor}")
            sheet(thumbnails).save(temp / "contact.png")
            # Rename within the same filesystem for an atomic completed result.
            temp.rename(folder)
        except BaseException:
            if not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise


def benchmark(model, latents):
    """Time the first production tile, including synchronization and CPU transfer."""
    stream = decoded_tiles(model, latents)
    start = time.monotonic()
    try:
        first = next(stream)
        elapsed = time.monotonic() - start
        return len(first), elapsed
    finally:
        stream.close()


def first_slot_panel(model, root, keys):
    """Preview frame 3 from each clean prediction at the causal boundary."""
    path = root / "film" / "formation.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    width, height, label = 320, 180, 22
    preview = Image.new("RGB", (4 * width, len(keys) * (height + label)), "white")
    draw = ImageDraw.Draw(preview)
    for j, key in enumerate(keys):
        for step in range(1, 5):
            z = read_latents(root / f"{key}.clean{step}.npy")
            # No tile in front of the first slot. Never reset the cache in the
            # middle of a movie to stand in for a real late frame.
            frames = next(decoded_tiles(model, z[:1]))
            img = Image.fromarray(frames[-1]).resize(
                (width, height), Image.Resampling.LANCZOS
            )
            x, y = (step - 1) * width, j * (height + label)
            preview.paste(img, (x, y))
            draw.text(
                (x + 6, y + height + 4),
                f"{key}   /   clean prediction {step}   /   frame 3",
                fill="black",
            )
            print(key, "clean", step, flush=True)
    with path.open("xb") as f:
        preview.save(f, "PNG")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("keys", nargs="+", help="Input names, e.g. left right")
    p.add_argument("--step", default="step4", help="Input suffix, e.g. step3")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument(
        "--formation",
        action="store_true",
        help="Preview the first slot of four clean predictions",
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Time the first tile only, without writing a film",
    )
    args = p.parse_args()
    if args.fps <= 0 or not shutil.which("ffmpeg"):
        p.error("Positive fps and ffmpeg are required")
    if (
        not re.fullmatch(r"step[0-9]+", args.step)
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in args.keys)
        or len(set(args.keys)) != len(args.keys)
    ):
        p.error("Use unique simple keys and a step number")
    if args.benchmark and len(args.keys) != 1:
        p.error("Benchmark requires exactly one key")
    from hy_contact_decode import load_decoder

    if args.formation:
        if args.benchmark or args.step != "step4":
            p.error("Formation reads all four clean predictions")
        first_slot_panel(load_decoder(), args.directory, args.keys)
        return
    jobs = []
    for key in args.keys:
        source = args.directory / f"{key}.{args.step}.npy"
        target = args.directory / "film" / f"{key}.{args.step}"
        if target.exists() and not args.benchmark:
            raise FileExistsError(target)
        jobs.append((key, read_latents(source), target))
    model = load_decoder()
    for key, latents, target in jobs:
        if args.benchmark:
            frames, seconds = benchmark(model, latents)
            print(
                f"{key}: first {frames} frames in {seconds:.2f}s; "
                f"rough decode estimate {seconds * (len(latents) / TILE):.2f}s/arm "
                "(excludes model load and video encoding; later tiles may differ)",
                flush=True,
            )
            continue
        start = time.monotonic()
        render(model, latents, target, args.fps)
        print(f"{key}: {target} ({time.monotonic() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
