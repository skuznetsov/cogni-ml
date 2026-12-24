#!/usr/bin/env python3
"""Generate a single HyNomas I2V throw from a fixed photograph.

Stages are prepare, build-decoder, encode, sample and decode. GPU stages require
--allow-gpu. Run those stages under scripts/run_safe.sh on a quiet host.
No future frames, image coordinates, masks or latent edits enter the model.
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID = (30, 13, 13)
SHAPE = (*GRID, 32)
PIXELS = 416
SEED = 9017
KEYS = ("held", "release", "rising", "apex", "falling", "impact")
ACTION = (
    "A documentary photograph of a shirtless man wearing sunglasses standing "
    "waist-deep in a wooded lake. He throws a single small dark stone to the "
    "right at 6 meters per second horizontally and 7.5 meters per second "
    "upward from 1.5 meters above the water. The stone separates from his "
    "fingertips, flies freely through the air, rises to the highest point of "
    "its arc, descends toward the water, and hits the lake surface, producing "
    "a small splash. Natural light, forest in the background, fixed camera."
)

SKIP_SEEDS = (9017, 35161, 52489)
SKIP_ACTION = (
    "A continuous documentary shot of a shirtless man wearing sunglasses "
    "standing waist-deep in a wooded lake, skipping stones. He immediately "
    "flicks a single small flat dark stone from his fingertips to the right "
    "with a low sidearm throw. The same stone skims just above the lake, "
    "touches the surface, bounces back into the air and skips repeatedly "
    "across the water. Each time it touches down a tiny splash trails behind "
    "it. The stone stays visible between the splashes. Natural light, forest "
    "in the background, fixed camera, slow motion."
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def save_array(path, value):
    value = np.asarray(value, dtype=np.float32)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite tensor")
    with path.open("xb") as f:
        np.save(f, value, allow_pickle=False)
    return sha(value.tobytes())


def prepare(root, source, phases, *, skip_seed=None):
    from PIL import Image

    if skip_seed is not None and skip_seed not in SKIP_SEEDS:
        raise ValueError("Invalid skip seed")
    captions = read_json(phases)
    if set(captions) != set(KEYS) or not all(
        isinstance(captions[k], str) and captions[k].strip() for k in KEYS
    ):
        raise ValueError("Expected six phase prompts")
    with Image.open(source) as image:
        if image.size != (512, 512):
            raise ValueError("Expected the original square 512px photo")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("source.png", "phase-prompts.json", "prompts.json", "input.json"):
        if (root / name).exists():
            raise FileExistsError(root / name)
    shutil.copyfile(source, root / "source.png")
    write_json(root / "phase-prompts.json", captions)
    write_json(
        root / "prompts.json",
        {
            "reference": captions["held"],
            "action": ACTION if skip_seed is None else SKIP_ACTION,
        },
    )
    write_json(
        root / "input.json",
        {
            "source_path": str(source.resolve()),
            "source_sha256": file_sha(root / "source.png"),
            "phase_prompts_sha256": file_sha(root / "phase-prompts.json"),
            "prompts_sha256": file_sha(root / "prompts.json"),
            "seed": SEED if skip_seed is None else skip_seed,
            "latent_grid": GRID,
            "output_pixels": [PIXELS, PIXELS],
            "frames": 120,
            "fps": 24,
            "conditioning": "One fixed image and one full-duration action caption",
        },
    )


def check_input(root):
    record = read_json(root / "input.json")
    for name, key in (
        ("source.png", "source_sha256"),
        ("phase-prompts.json", "phase_prompts_sha256"),
        ("prompts.json", "prompts_sha256"),
    ):
        if file_sha(root / name) != record[key]:
            raise ValueError(f"Input changed: {name}")
    prompts = read_json(root / "prompts.json")
    skip = prompts["action"] == SKIP_ACTION
    if not skip and prompts["action"] != ACTION:
        raise ValueError("Unknown action")
    allowed_seeds = SKIP_SEEDS if skip else (SEED,)
    if record["seed"] not in allowed_seeds or record["latent_grid"] != list(GRID):
        raise ValueError("Unexpected seed or grid")
    return record


def build_decoder(root):
    check_input(root)
    native = root / "native"
    native.mkdir()
    original = ROOT / "examples/hy_box_i2v_decode.cr"
    code = original.read_text(encoding="utf-8")
    old_require = 'require "./support/hy_nomas_generation"'
    relative = os.path.relpath(ROOT / "examples/support/hy_nomas_generation", native)
    old_config = "Config.new(total_latent_frames: 35)"
    if code.count(old_require) != 1 or code.count(old_config) != 1:
        raise ValueError("Native decoder source has changed")
    code = code.replace(old_require, f'require "{relative}"').replace(
        old_config,
        "Config.new(total_latent_frames: 35, latent_height: 13, latent_width: 13)",
    )
    source = native / "decode.cr"
    source.write_text(code, encoding="utf-8")
    objects = [
        ROOT / "build" / name
        for name in (
            "bridge.o",
            "metal_mps_command_chain.o",
            "wan_t5_mps_bridge.o",
            "pixelumm_decoder_head_mps_bridge.o",
        )
    ]
    if not all(p.is_file() for p in objects):
        raise FileNotFoundError("Build the native bridge objects first")
    flags = " ".join(map(str, objects)) + (
        " -framework Metal -framework Foundation -framework MetalPerformanceShaders"
        " -framework MetalPerformanceShadersGraph -fuse-ld=/usr/bin/ld -lc++"
    )
    subprocess.run(
        [
            "crystal",
            "build",
            str(source),
            "-o",
            str(native / "decode"),
            "--no-debug",
            "--link-flags=" + flags,
        ],
        check=True,
        cwd=ROOT,
    )
    write_json(
        native / "build.json",
        {
            "original_sha256": file_sha(original),
            "source_sha256": file_sha(source),
            "binary_sha256": file_sha(native / "decode"),
            "objects_sha256": {p.name: file_sha(p) for p in objects},
        },
    )


def encode(root):
    import time
    import torch
    import hy_nomas_scene_response as scene
    from hy_box_i2v_reference import source

    check_input(root)
    if any(root.glob("*.text.*")) or (root / "reference.npy").exists():
        raise FileExistsError("Refusing to overwrite conditioning")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/hy_box_prompt_encode.py"), str(root)],
        check=True,
    )
    start = time.monotonic()
    scene.ref._install_upstream_modules(scene.UPSTREAM)
    encoder = scene.load_encoder(torch.device("mps"))
    vae = sys.modules["hy_dcae_source"]
    with torch.device("meta"):
        model = vae.DCAEV(vae.dc_ae_v_f32t4c32_config())
    model.encoder = encoder
    wrapper = vae.AutoencoderDCAEV(model).eval()
    utils = source("resize", scene.UPSTREAM / "hymm/utils/image_resize.py")
    with patch.dict(
        sys.modules,
        {
            "loguru": SimpleNamespace(logger=logging.getLogger()),
            "hymm.utils.image_resize": utils,
        },
    ):
        reference = source(
            "reference", scene.UPSTREAM / "hymm/pipeline/reference_image.py"
        )
    with torch.inference_mode():
        z = reference.encode_reference_image(
            wrapper,
            root / "source.png",
            height=PIXELS,
            width=PIXELS,
            num_frames=120,
            device="mps",
            dtype=torch.bfloat16,
        )
    data = z[0].permute(1, 2, 3, 0).float().cpu().numpy()
    if data.shape != SHAPE:
        raise ValueError(f"Unexpected reference shape: {data.shape}")
    digest = save_array(root / "reference.npy", data)
    write_json(
        root / "reference.json",
        {
            "image_sha256": file_sha(root / "source.png"),
            "reference_sha256": digest,
            "seconds": time.monotonic() - start,
            "torch": torch.__version__,
        },
    )


def read_conditioning(root):
    import torch

    record = check_input(root)
    prompts = read_json(root / "prompts.json")
    texts = []
    for key in ("reference", "action"):
        path = root / f"{key}.text.npy"
        meta = read_json(root / f"{key}.text.json")
        if (
            file_sha(path) != meta["array_sha256"]
            or sha(prompts[key].encode()) != meta["prompt_sha256"]
            or meta["state"] != 26
            or meta["final_norm"]
            or meta["crop_start"] != 108
        ):
            raise ValueError("Conditioning provenance mismatch")
        text = np.load(path, allow_pickle=False)
        if (
            text.shape != (sum(meta["attention_mask"]) - 108, 3584)
            or text.dtype != np.float32
            or not np.isfinite(text).all()
        ):
            raise ValueError("Invalid text conditioning")
        texts.append(torch.from_numpy(text[None]).to("mps", torch.bfloat16))
    meta = read_json(root / "reference.json")
    ref = np.load(root / "reference.npy", allow_pickle=False)
    if (
        ref.shape != SHAPE
        or ref.dtype != np.float32
        or not np.isfinite(ref).all()
        or sha(ref.tobytes()) != meta["reference_sha256"]
        or record["source_sha256"] != meta["image_sha256"]
    ):
        raise ValueError("Invalid image conditioning")
    return torch.from_numpy(ref), texts, record["seed"]


def noise_pair(torch, reference, seed=SEED):
    g = torch.Generator(device="cpu").manual_seed(seed)
    bank = torch.randn((1, 32, 720, *GRID[1:]), generator=g, dtype=torch.bfloat16)
    eps = torch.randn((1, 32, *GRID), generator=g, dtype=torch.bfloat16)
    clean = reference.permute(3, 0, 1, 2).unsqueeze(0)
    sigma = 0.206897
    noisy = ((1 - sigma) * clean.float() + sigma * eps.float()).to(torch.bfloat16)
    return tuple(
        x.permute(0, 2, 3, 4, 1).reshape(1, -1, 32).contiguous()
        for x in (noisy, bank[:, :, GRID[0] : GRID[0] * 2])
    )


def sample(root):
    import time
    import torch
    import hy_box_film as film
    from hy_box_i2v import cache_attention, tensor_hash
    import hy_nomas_scene_response as scene

    if (root / "sample.npy").exists() or (root / "run.json").exists():
        raise FileExistsError("Refusing to overwrite sample")
    reference, texts, seed = read_conditioning(root)
    history, noise = noise_pair(torch, reference, seed)
    helpers, _, refiner, time_in, patch_layer, head = film.prelude()
    rope0 = helpers[-1].get_nd_rotary_pos_embed(
        [16, 56, 56], GRID, theta=256, use_real=True, device="mps"
    )
    rope1 = tuple(
        x.to("mps")
        for x in helpers[-1].get_rotary_pos_embed_with_offset(
            GRID, GRID[0], 2048, 16, [16, 56, 56], 256
        )
    )
    u = torch.linspace(1, 0, 9)
    schedule = 5 * u / (1 + 4 * u)
    cache = [{} for _ in range(54)]
    blocks = []
    start = time.monotonic()

    def forward(x, caption, sigma, write):
        t = torch.full((1,), float(sigma * 1000), device="mps", dtype=torch.float32)
        vec = time_in(t)
        txt = refiner(
            caption, t, torch.ones(caption.shape[:2], device="mps", dtype=torch.bool)
        )
        img = patch_layer.forward_flat(x)
        for i in range(54):
            if i == len(blocks):
                block = scene.make_block(i, helpers, torch.device("mps")).to(
                    torch.bfloat16
                )
                block.forward_with_cache.__globals__[
                    "causal_attention_with_cache_mp"
                ] = cache_attention
                blocks.append(block)
            img, txt = blocks[i].forward_with_cache(
                img,
                txt,
                vec,
                vec,
                freqs_cis=rope0 if write else rope1,
                kv_cache=cache[i],
                cache_valid_len=0 if write else img.shape[1] + texts[0].shape[1],
                update_cache=write,
                intra_seg_txt_offsets=None,
                intra_seg_vid_windows=None,
                intra_seg_tokens_per_frame=GRID[1] * GRID[2],
            )
            if write and i in (0, 17, 35, 53):
                torch.mps.synchronize()
                print(f"T0 block {i}: {time.monotonic() - start:.1f}s", flush=True)
        return None if write else head(img, vec).float()

    with (
        torch.inference_mode(),
        torch.autocast(device_type="mps", dtype=torch.bfloat16, cache_enabled=False),
    ):
        forward(history.to("mps"), texts[0], 0.206897, True)
        x = noise.to("mps")
        steps = []
        for i, (s, end) in enumerate(zip(schedule[:-1], schedule[1:], strict=True), 1):
            tic = time.monotonic()
            velocity = forward(x, texts[1], s, False)
            x = (x.float() + float(end - s) * velocity).to(torch.bfloat16)
            torch.mps.synchronize()
            steps.append({"seconds": time.monotonic() - tic, "sha256": tensor_hash(x)})
            print(f"Step {i}/8: {steps[-1]['seconds']:.1f}s", flush=True)
    digest = save_array(root / "sample.npy", x.reshape(SHAPE).float().cpu().numpy())
    write_json(
        root / "run.json",
        {
            "seed": seed,
            "reference_sha256": tensor_hash(reference),
            "history_sha256": tensor_hash(history),
            "noise_sha256": tensor_hash(noise),
            "sample_sha256": digest,
            "sigmas": schedule.tolist(),
            "cache_sigma": 0.206897,
            "steps": steps,
            "seconds": time.monotonic() - start,
            "torch": torch.__version__,
            "conditioning": "Full-duration action caption with fixed photograph history",
        },
    )


def write_f32(path, value):
    value = np.ascontiguousarray(value, dtype="<f4")
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite decoder input")
    with path.open("xb") as f:
        value.tofile(f)


def decode_inputs(scratch, root):
    import torch

    sys.path.insert(0, str(ROOT / "spec/support"))
    import hy_nomas_pixelumm_reference as oracle
    import hy_nomas_pixelumm_real_input as real
    from hy_box_i2v_decode import ROOT as MODEL_ROOT

    upstream = MODEL_ROOT / "upstream-911cea6458a8"
    source, digest = oracle.load_upstream(upstream, verify_revision=False)
    if digest != real.UPSTREAM_MODEL_SHA256:
        raise ValueError("Unexpected PixelUMM source")
    _, _, autoencoder = real._load_modules(upstream)
    if file_sha(Path(autoencoder.__file__)) != real.PIXELUMM_NOISE_SHA256:
        raise ValueError("Unexpected PixelUMM noise source")
    grid = (10, 26, 26)
    plan, _, _ = oracle.make_attention_plan(source, grid, tile=8)
    perm = torch.tensor(plan.permutation, dtype=torch.long, device="mps")
    cos, sin = source.mrope_tables(source.QWEN3_8B_GEN, grid, torch.device("mps"))
    noise = autoencoder.PixelUMMDCAELatentDecoder._make_noise(
        SimpleNamespace(seed=42), torch.empty((1, 32, 60, 13, 13), device="mps"), 25, 60
    )
    for key, value in {
        "cos": cos.index_select(1, perm),
        "sin": sin.index_select(1, perm),
        "noise": noise,
    }.items():
        write_f32(scratch / (key + ".f32"), value.float().cpu().numpy())
    ref = np.load(root / "reference.npy", allow_pickle=False)
    sample = np.load(root / "sample.npy", allow_pickle=False)
    run = read_json(root / "run.json")
    if (
        ref.shape != SHAPE
        or sample.shape != SHAPE
        or sha(ref.tobytes()) != run["reference_sha256"]
        or sha(sample.tobytes()) != run["sample_sha256"]
    ):
        raise ValueError("Invalid latent timeline")
    timeline = np.concatenate((ref[-5:], sample), axis=0).transpose(3, 0, 1, 2)[None]
    write_f32(scratch / "latent.f32", timeline)


def render(raw, target):
    from PIL import Image

    shape = (1, 3, 140, PIXELS, PIXELS)
    if raw.stat().st_size != 4 * np.prod(shape):
        raise ValueError("Unexpected decoded video size")
    pixels = np.memmap(raw, dtype="<f4", shape=shape, mode="r")[0, :, 20:].transpose(
        1, 2, 3, 0
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{PIXELS}x{PIXELS}",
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
        str(target / "throw.mp4"),
    ]
    thumbs = []
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i, frame in enumerate(pixels):
            if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                raise ValueError("Invalid decoded pixel values")
            rgb = np.rint(frame * 255).astype(np.uint8)
            proc.stdin.write(rgb.tobytes())
            if i % 8 == 0:
                thumbs.append(
                    Image.fromarray(rgb).resize((144, 144), Image.Resampling.LANCZOS)
                )
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    sheet = Image.new("RGB", (144 * 5, 144 * 3))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % 5) * 144, (i // 5) * 144))
    sheet.save(target / "contact.png")


def decode(root):
    record = check_input(root)
    if read_json(root / "run.json")["seed"] != record["seed"]:
        raise ValueError("Sample seed does not match the prepared input")
    native = root / "native"
    binary = native / "decode"
    if file_sha(binary) != read_json(native / "build.json")["binary_sha256"]:
        raise ValueError("Native decoder changed")
    if (root / "throw.mp4").exists() or (root / "contact.png").exists():
        raise FileExistsError("Refusing to overwrite video")
    with tempfile.TemporaryDirectory(prefix=".decode-", dir=root) as td:
        scratch = Path(td)
        decode_inputs(scratch, root)
        inputs = {
            name: file_sha(scratch / (name + ".f32"))
            for name in ("latent", "noise", "cos", "sin")
        }
        command = [str(binary), "--output", str(scratch / "pixels.f32")]
        for name in inputs:
            command += ["--" + name, str(scratch / (name + ".f32"))]
        subprocess.run(command, check=True)
        result = scratch / "result"
        result.mkdir()
        render(scratch / "pixels.f32", result)
        for name in ("throw.mp4", "contact.png"):
            (result / name).rename(root / name)
        write_json(
            root / "decode.json",
            {
                "inputs_sha256": inputs,
                "video_sha256": file_sha(root / "throw.mp4"),
                "frames": 120,
                "fps": 24,
                "width": PIXELS,
                "height": PIXELS,
                "discarded_overlap_frames": 20,
                "decoder_sha256": file_sha(binary),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("prepare", "build-decoder", "encode", "sample", "decode")
    )
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument(
        "--skip-seed",
        type=int,
        choices=SKIP_SEEDS,
        help="Prepare a skipping-stones trial",
    )
    p.add_argument("--phases", type=Path)
    p.add_argument("--allow-gpu", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    if args.skip_seed is not None and args.stage != "prepare":
        p.error("--skip-seed applies to prepare only")
    if args.stage == "prepare":
        if args.source is None or args.phases is None:
            p.error("prepare requires --source and --phases")
        prepare(root, args.source, args.phases, skip_seed=args.skip_seed)
    elif args.stage == "build-decoder":
        build_decoder(root)
    else:
        if not args.allow_gpu:
            p.error("GPU stages require --allow-gpu")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        {"encode": encode, "sample": sample, "decode": decode}[args.stage](root)


if __name__ == "__main__":
    main()
