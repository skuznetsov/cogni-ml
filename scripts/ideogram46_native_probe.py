#!/usr/bin/env python3
"""Prepare reference inputs and decode a native Ideogram 4.6 denoiser run."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6MRoPE, Ideogram4_6Transformer
from ideogram4.pipeline_ideogram4_6 import (
    Ideogram4_6Pipeline,
    Ideogram4_6PipelineConfig,
    _load_autoencoder,
    check_sizes,
)

from ideogram46_reference import conditioning, load_text_encoder, local_schedule

LATENT_CHANNELS = 128


def synchronize():
    torch.mps.synchronize()


def load_fp8_reference(root, device):
    """Materialize the exact Fp8Linear BF16 operands for the MPS oracle."""
    from safetensors import safe_open

    dtype = torch.bfloat16
    config = Ideogram4_6Config()
    with torch.device("meta"):
        model = Ideogram4_6Transformer(config)
    folder = root / "transformer"
    weight_map = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    unused = set(weight_map)
    state = {}
    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(safe_open(folder / name, framework="pt"))
            for name in set(weight_map.values())
        }

        def read(name):
            unused.remove(name)
            return shards[weight_map[name]].get_tensor(name)

        for name in model.state_dict():
            tensor = read(name)
            if tensor.dtype == torch.float8_e4m3fn:
                scale = read(name + "_scale")
                tensor = tensor.to(dtype) * scale.to(dtype).unsqueeze(1)
            elif tensor.dtype not in (dtype, torch.float32):
                raise ValueError(f"Unexpected dtype for FP8 oracle tensor {name}")
            state[name] = tensor.to(device, dtype)
    if unused:
        raise ValueError(f"Unexpected FP8 oracle tensors {sorted(unused)[:5]}")
    model.load_state_dict(state, assign=True)
    model.rotary_emb = Ideogram4_6MRoPE(
        config.emb_dim // config.num_heads, config.rope_theta, config.mrope_section,
    ).to(device)
    return model.eval()


@torch.inference_mode()
def prepare(args):
    from safetensors.torch import save_file

    device = torch.device("mps")
    dtype = torch.bfloat16
    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    width, height = check_sizes([[]], height=args.height, width=args.width, config=config)
    if (width, height) != (args.width, args.height):
        raise ValueError(f"Use the model's adjusted size {width}x{height}")
    args.output_dir.mkdir(parents=True)
    encoder, tokenizer = load_text_encoder(args.weights, config, device, dtype)
    shape_config = SimpleNamespace(config=Ideogram4_6Config())
    pipeline = Ideogram4_6Pipeline(shape_config, encoder, tokenizer, None, config, device, dtype)
    reports = []
    for index, prompt in enumerate(args.prompt, 1):
        started = time.perf_counter()
        pipeline._verify_prompts([prompt])
        inputs = pipeline._build_inputs([prompt], [[]], height=height, width=width)
        num_text = inputs["cond_len"]
        text = conditioning(pipeline, inputs, compact=False)[0, :num_text].contiguous()
        generator = torch.Generator(device=device).manual_seed(args.seed)
        latent = torch.randn(
            (inputs["num_image_tokens"], LATENT_CHANNELS),
            device=device, dtype=torch.float32, generator=generator,
        )
        synchronize()
        filename = f"{index:02}.safetensors"
        save_file({"text": text.cpu(), "latent": latent.cpu()},
                  args.output_dir / filename)
        reports.append({"file": filename, "prompt": prompt, "text_tokens": num_text,
                        "seconds": time.perf_counter() - started})
    (args.output_dir / "prepare.json").write_text(
        json.dumps({"size": [width, height], "seed": args.seed, "prompts": reports}, indent=2) + "\n"
    )


@torch.inference_mode()
def decode(args):
    device = torch.device("mps")
    dtype = torch.bfloat16
    config = Ideogram4_6PipelineConfig(weights_repo=str(args.weights))
    autoencoder = _load_autoencoder(str(args.weights / config.autoencoder_filename), device, dtype)
    pipeline = Ideogram4_6Pipeline(None, None, None, autoencoder, config, device, dtype)
    pixels = config.patch_size * config.ae_scale_factor
    if args.width % pixels or args.height % pixels:
        raise ValueError(f"Image dimensions must be divisible by {pixels}")
    grid_h, grid_w = args.height // pixels, args.width // pixels
    count = grid_h * grid_w * LATENT_CHANNELS
    for latent_path in args.latent:
        output = latent_path.with_suffix(".png")
        if output.exists() or latent_path.stat().st_size != count * 4:
            raise ValueError(f"Unexpected latent size or existing output for {latent_path}")
        z = torch.from_file(str(latent_path), size=count, dtype=torch.float32)
        if not torch.isfinite(z).all():
            raise ValueError(f"Non-finite latent in {latent_path}")
        (image,) = pipeline._decode(z.to(device).reshape(1, -1, LATENT_CHANNELS),
                                    grid_h=grid_h, grid_w=grid_w)
        with output.open("xb") as handle:
            image.save(handle, format="PNG")
        print(output, flush=True)


@torch.inference_mode()
def denoise_reference(args):
    from safetensors.torch import load_file
    from ideogram4.constants import IMAGE_POSITION_OFFSET, LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR

    device = torch.device("mps")
    dtype = torch.float32
    grid_h, grid_w = args.height // 16, args.width // 16
    if (args.height, args.width) != (16 * grid_h, 16 * grid_w):
        raise ValueError("Image dimensions must be divisible by 16")
    payload = load_file(args.input)
    text, sample = payload["text"], payload["latent"]
    image_rows = grid_h * grid_w
    config = Ideogram4_6Config()
    if text.ndim != 2 or text.shape[1] != config.llm_features_dim or sample.shape != (image_rows, LATENT_CHANNELS):
        raise ValueError("Unexpected native probe input shape")
    text_rows = text.shape[0]
    text_pos = torch.arange(text_rows)[:, None].expand(-1, 3)
    h, w = torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing="ij")
    image_pos = torch.stack((torch.zeros_like(h), h, w), dim=-1).reshape(-1, 3) + IMAGE_POSITION_OFFSET
    positions = torch.cat((text_pos, image_pos)).unsqueeze(0).to(device)
    total_rows = text_rows + image_rows
    indicator = torch.tensor(
        [[LLM_TOKEN_INDICATOR] * text_rows + [OUTPUT_IMAGE_INDICATOR] * image_rows], device=device,
    )
    segments = torch.ones_like(indicator)
    reference = torch.zeros((1, total_rows, config.ref_in_channels), dtype=dtype, device=device)
    features = torch.nn.functional.pad(text.to(device), (0, 0, 0, image_rows)).unsqueeze(0)
    text_padding = torch.zeros((1, text_rows, LATENT_CHANNELS), dtype=dtype, device=device)
    z = sample.to(device).unsqueeze(0)
    started = time.perf_counter()
    model = load_fp8_reference(args.weights, device)
    synchronize()
    print(f"load_seconds={time.perf_counter() - started}", flush=True)
    started = time.perf_counter()
    for step, (t, s) in enumerate(local_schedule(args.height, args.width), 1):
        velocity = model(
            llm_features=features, x=torch.cat((text_padding, z), dim=1), ref_latents=reference,
            t=z.new_full((1,), t), position_ids=positions, segment_ids=segments, indicator=indicator,
        )[:, text_rows:]
        z = z + velocity * (s - t)
        synchronize()
        print(f"step={step} cumulative_seconds={time.perf_counter() - started}", flush=True)
    print(f"denoise_seconds={time.perf_counter() - started}", flush=True)
    z = z.cpu().contiguous()
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite reference latent")
    with args.output.open("xb") as output:
        output.write(z.numpy().tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Local BF16 or FP8 snapshot for the chosen action")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    actions = parser.add_subparsers(required=True)
    make_inputs = actions.add_parser("prepare")
    make_inputs.add_argument("--output-dir", type=Path, required=True)
    make_inputs.add_argument("--prompt", action="append", required=True)
    make_inputs.add_argument("--seed", type=int, default=1729)
    make_inputs.set_defaults(action=prepare)
    decode_latent = actions.add_parser("decode")
    decode_latent.add_argument("--latent", type=Path, action="append", required=True)
    decode_latent.set_defaults(action=decode)
    reference = actions.add_parser("denoise-reference")
    reference.add_argument("--input", type=Path, required=True)
    reference.add_argument("--output", type=Path, required=True)
    reference.set_defaults(action=denoise_reference)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable")
    if args.width <= 0 or args.height <= 0 or not args.weights.is_dir():
        parser.error("Use positive image dimensions and a local model snapshot")
    args.action(args)


if __name__ == "__main__":
    main()
