#!/usr/bin/env python3
"""Generate one text-only HyNomas throw clip from noise.

Run `prepare`, `encode`, `sample`, and `decode` in that order. Encode and
sample use the HyNomas Torch 2.8 environment. Decode uses Torch 2.6 on CPU
to package the input and render the pinned native DCAE-V Metal output.
The output is <graph>/film/throw.mp4. No image, pose, or trajectory is supplied.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

PROMPT = (
    "A wide fixed side-view documentary video of a man in dark blue standing "
    "on a low jetty at the far left of a calm lake. He throws one clearly "
    "visible bright orange fist-sized rock to the right over the water. "
    "The rock is released 1.5 meters above the water with a horizontal "
    "speed of 6 meters per second and an upward speed of 7.5 meters per second. "
    "His arm follows through naturally, the rock arcs across the lake, and "
    "it splashes into the water. The camera stays fixed, perpendicular to "
    "the flight, showing 12 meters across and the full-length man. "
    "Pale clear sky, distant shoreline, natural daylight, sharp focus."
)
SEED = 9017
FPS = 24
SCRATCH = Path("/opt/mldata_ssd/cogni-ml")
WEIGHTS = Path(
    "/opt/mldata_ssd/models/hy-nomas/dcae-v-native-decoder-ebbee483/decoder-bf16.safetensors"
)
WEIGHTS_SHA = "f53c94b06685027b8131b7f52cab519edee1e51287d93d8fdac6a17506f8881b"
PROBE = (
    SCRATCH / "dcae-stage1-c8-20261109.P2cdWV7a/connected/build/dcae_v_decoder_probe"
)
PROBE_SHA = "94b30f49c8625b8d8fb4fe274790ed099ae9fc48abdb8ab3958577693729fd69"
GUARD = (
    SCRATCH
    / "dcae-conv-reduction-20261108.jeXGNXnF/source-v2/examples/support/wan_memory_guard.py"
)
GUARD_SHA = "8a3a323a1ab93caa53f7d58393da6ef7a67f00089b3b8a89c818ccc2b69ee8df"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def paths(graph):
    film = graph.resolve() / "film"
    return film / "throw-t2v", film / "throw.mp4"


def prepare(graph):
    run, movie = paths(graph)
    if movie.exists():
        raise FileExistsError(movie)
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "prompts.json", {"throw": PROMPT})
    print(f"Prepared {run}", flush=True)


def check_prompt(run):
    if json.loads((run / "prompts.json").read_text(encoding="utf-8")) != {
        "throw": PROMPT
    }:
        raise ValueError("Unexpected throw prompt")


def encode(graph):
    from hy_box_prompt_encode import main

    run, _ = paths(graph)
    check_prompt(run)
    main([str(run), "--device", "mps"])


def conditioning(run):
    import numpy as np

    check_prompt(run)
    path = run / "throw.text.npy"
    meta = json.loads((run / "throw.text.json").read_text(encoding="utf-8"))
    arr = np.load(path, allow_pickle=False)
    n = len(arr)
    if (
        meta["array_sha256"] != digest(path.read_bytes())
        or meta["prompt_sha256"] != digest(PROMPT.encode())
        or meta["state"] != 26
        or meta["crop_start"] != 108
        or meta["final_norm"]
        or len(meta["token_ids"]) != 1388
        or not 1 <= n <= 1280
        or arr.shape != (n, 3584)
        or arr.dtype != np.float32
        or not np.isfinite(arr).all()
        or meta["attention_mask"] != [1] * (108 + n) + [0] * (1280 - n)
    ):
        raise ValueError("Invalid text conditioning or provenance")
    return arr, meta


def sample(graph):
    import numpy as np
    import torch
    import hy_box_film as film
    import hy_nomas_scene_response as scene

    run, _ = paths(graph)
    target = run / "throw.step4.npy"
    receipt = run / "sample.json"
    if target.exists() or receipt.exists():
        raise FileExistsError("Sample output already exists")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required")
    text, meta = conditioning(run)
    start = time.monotonic()
    with torch.inference_mode():
        helpers, rope, refiner, time_in, patch, head = film.prelude()
        caption = torch.from_numpy(text[None]).to(film.DEVICE, film.DTYPE)
        noise = torch.randn(
            (1, 32, *film.GRID),
            generator=torch.Generator(device=film.DEVICE).manual_seed(SEED),
            device=film.DEVICE,
            dtype=torch.float32,
        ).to(film.DTYPE)
        x = noise.permute(0, 2, 3, 4, 1).reshape(1, -1, 32)
        noise_hash = digest(x[0].float().cpu().numpy().tobytes())
        sigmas = film.schedule()
        blocks = []
        steps = []
        with torch.autocast(
            device_type=film.DEVICE, dtype=film.DTYPE, cache_enabled=False
        ):
            for step, (sigma, end) in enumerate(
                zip(sigmas[:-1], sigmas[1:], strict=True), 1
            ):
                t = torch.full(
                    (1,), float(sigma * 1000), device=film.DEVICE, dtype=torch.float32
                )
                vec = time_in(t)
                txt = refiner(
                    caption,
                    t,
                    torch.ones(caption.shape[:2], device=film.DEVICE, dtype=torch.bool),
                )
                image = patch.forward_flat(x)
                for index in range(54):
                    if index == len(blocks):
                        blocks.append(
                            scene.make_block(
                                index, helpers, torch.device(film.DEVICE)
                            ).to(film.DTYPE)
                        )
                    image, txt, _ = film.run_block(
                        blocks[index], image, txt, vec, rope, tap=False
                    )
                    if index in (0, 17, 35, 53):
                        torch.mps.synchronize()
                        print(
                            f"step {step} block {index + 1}/54 elapsed {time.monotonic() - start:.1f}s",
                            flush=True,
                        )
                velocity = head(image, vec).float()
                x = (x.float() + float(end - sigma) * velocity).to(film.DTYPE)
                torch.mps.synchronize()
                value = x.float().cpu().numpy()
                if not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite sample at step {step}")
                steps.append(dict(step=step, sha256=digest(value.tobytes())))
        latents = x.float().cpu().numpy().reshape(film.SHAPE)
    with target.open("xb") as f:
        np.save(f, latents, allow_pickle=False)
    write_json(
        receipt,
        dict(
            seed=SEED,
            prompt_sha256=meta["prompt_sha256"],
            text_sha256=meta["array_sha256"],
            noise_sha256=noise_hash,
            grid=film.GRID,
            sigmas=sigmas.tolist(),
            steps=steps,
            latent_sha256=digest(latents.tobytes()),
            torch=torch.__version__,
            checkpoint=str(scene.DIT),
            upstream=str(scene.UPSTREAM),
            dtype="bfloat16",
            guidance_scale=1,
            fps=FPS,
            seconds=time.monotonic() - start,
            conditioning="text only; no image, history, mask, or trajectory",
        ),
    )
    print(f"Sample saved to {target}", flush=True)


def native_reference(path, latents):
    """Package input for the native probe. Pixel zeros are a shape placeholder.

    The probe reads only input.latent. It writes its own output.pixels and does
    not compare against the placeholder. The pinned probe was qualified against
    upstream pixels separately.
    """
    import torch
    from safetensors.torch import save_file

    z = torch.from_numpy(latents.copy()).permute(3, 0, 1, 2)[None].contiguous()
    z = z.to(torch.bfloat16)
    if not torch.equal(z.float(), torch.from_numpy(latents).permute(3, 0, 1, 2)[None]):
        raise ValueError("Sample must contain exactly representable BF16 values")
    save_file(
        {
            "input.latent": z,
            "output.pixels": torch.zeros((1, 3, 120, 288, 512), dtype=torch.bfloat16),
        },
        str(path),
        metadata={"output.pixels": "shape placeholder; not an upstream reference"},
    )


def render_native(pixels, folder):
    import hy_box_film_decode as decoder
    import numpy as np
    from PIL import Image
    from safetensors import safe_open

    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise FileExistsError(folder)
    with safe_open(str(pixels), framework="pt", device="cpu") as source:
        frames = source.get_slice("output.pixels")
        if frames.get_shape() != [1, 3, 120, 288, 512] or frames.get_dtype() != "BF16":
            raise ValueError("Unexpected native decoder output")
        with tempfile.TemporaryDirectory(prefix=".film-", dir=folder.parent) as temp:
            temp = Path(temp)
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
                "512x288",
                "-r",
                str(FPS),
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
                str(temp / "preview.mp4"),
            ]
            proc = subprocess.Popen(command, stdin=subprocess.PIPE)
            thumbnails = []
            try:
                for start in range(0, 120, 40):
                    block = frames[0, :, start : start + 40, :, :]
                    block = block.permute(1, 2, 3, 0).contiguous().float().numpy()
                    if not np.isfinite(block).all():
                        raise ValueError("Nonfinite native decoder output")
                    block = np.rint(np.clip((block + 1) * 127.5, 0, 255)).astype(
                        np.uint8
                    )
                    for offset, frame in enumerate(block):
                        proc.stdin.write(frame.tobytes())
                        if start + offset in decoder.SHEET_FRAMES:
                            thumbnails.append(
                                Image.fromarray(frame).resize(
                                    (192, 108), Image.Resampling.LANCZOS
                                )
                            )
                proc.stdin.close()
                if proc.wait() != 0:
                    raise RuntimeError("ffmpeg failed")
                decoder.sheet(thumbnails).save(temp / "contact.png")
                temp.rename(folder)
            finally:
                if not proc.stdin.closed:
                    proc.stdin.close()
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def decode(graph):
    import hy_box_film_decode as decoder

    run, movie = paths(graph)
    decoded = run / "decoded"
    if movie.exists() or decoded.exists():
        raise FileExistsError("Decode output already exists")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required")
    latents = decoder.read_latents(run / "throw.step4.npy")
    record = json.loads((run / "sample.json").read_text(encoding="utf-8"))
    if digest(latents.tobytes()) != record["latent_sha256"] or record["seed"] != SEED:
        raise ValueError("Sample provenance mismatch")
    if file_digest(PROBE) != PROBE_SHA or file_digest(GUARD) != GUARD_SHA:
        raise ValueError("Native decoder probe or memory guard has changed")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="throw-dcae-", dir=SCRATCH) as tmp:
        tmp = Path(tmp)
        reference, output = tmp / "input.safetensors", tmp / "native.safetensors"
        native_reference(reference, latents)
        reference_sha = file_digest(reference)
        command = [
            sys.executable,
            "-B",
            str(GUARD),
            "--memory-accounting",
            "file-cache",
            "--runtime-floor-pct",
            "10",
            "--max-footprint-mib",
            "14336",
            "--max-swap-growth-mib",
            "64",
            "--timeout-sec",
            "1800",
            "--log",
            str(tmp / "guard.jsonl"),
            "--",
            str(PROBE),
            "--weights",
            str(WEIGHTS),
            "--weights-sha",
            WEIGHTS_SHA,
            "--reference",
            str(reference),
            "--reference-sha",
            reference_sha,
            "--output",
            str(output),
            "--budget-mib",
            "8192",
            "--runs",
            "1",
            "--c8-stage1",
        ]
        print("Starting guarded native DCAE-V decode", flush=True)
        with (run / "decode.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        native_sha = file_digest(output)
        render_native(output, decoded)
        write_json(
            run / "decode.json",
            dict(
                decoder="native DCAE-V C8 stages 1 and 2",
                weights=str(WEIGHTS),
                weights_sha256=WEIGHTS_SHA,
                probe=str(PROBE),
                probe_sha256=PROBE_SHA,
                guard=str(GUARD),
                guard_sha256=GUARD_SHA,
                latent_sha256=record["latent_sha256"],
                reference_sha256=reference_sha,
                reference_pixel_semantics="shape placeholder only; no comparison against these pixels",
                native_output_sha256=native_sha,
                input_shape=[1, 32, 30, 9, 16],
                output_shape=[1, 3, 120, 288, 512],
                fps=FPS,
                command=command,
                seconds=time.monotonic() - start,
            ),
        )
    # Publish without overwriting an existing film.
    os.link(decoded / "preview.mp4", movie)
    (decoded / "preview.mp4").unlink()
    print(f"Film saved to {movie}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "encode", "sample", "decode"))
    p.add_argument("graph", type=Path, help="Graph directory containing film/")
    args = p.parse_args()
    {"prepare": prepare, "encode": encode, "sample": sample, "decode": decode}[
        args.action
    ](args.graph)


if __name__ == "__main__":
    main()
