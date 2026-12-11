#!/usr/bin/env python3
"""Independent official-source CPU/MPS reference for the native VAE decoder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("input_f32", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    import numpy as np
    import torch
    from safetensors import safe_open

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    sys.path.insert(0, str(args.upstream / "src"))
    from ideogram4.autoencoder import AutoEncoderParams, Decoder, convert_diffusers_state_dict
    from ideogram4.latent_norm import LATENT_SCALE, LATENT_SHIFT

    latent_bytes = args.input_f32.read_bytes()
    expected_bytes = 1024 * 128 * 4
    if len(latent_bytes) != expected_bytes:
        raise ValueError(f"expected {expected_bytes} latent bytes, got {len(latent_bytes)}")
    packed = torch.from_numpy(np.frombuffer(latent_bytes, dtype="<f4").copy()).view(1, 1024, 128)

    params = AutoEncoderParams(resolution=512, in_channels=3, ch=128, out_ch=3,
                               ch_mult=[1, 2, 4, 4], num_res_blocks=2, z_channels=32)
    decoder = Decoder(ch=params.ch, out_ch=params.out_ch, ch_mult=params.ch_mult,
                      num_res_blocks=params.num_res_blocks, in_channels=params.in_channels,
                      resolution=params.resolution, z_channels=params.z_channels)
    checkpoint = args.model_dir / "vae" / "diffusion_pytorch_model.safetensors"
    with safe_open(checkpoint, framework="pt", device="cpu") as reader:
        selected = {
            key: reader.get_tensor(key)
            for key in reader.keys()
            if key.startswith("decoder.") or key.startswith("post_quant_conv.")
        }
    converted = convert_diffusers_state_dict(selected)
    decoder_state = {key.removeprefix("decoder."): value
                     for key, value in converted.items() if key.startswith("decoder.")}
    incompatible = decoder.load_state_dict(decoder_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"decoder state mismatch: {incompatible}")
    dtype = torch.bfloat16
    device = torch.device(args.device)
    decoder = decoder.eval().to(device=device, dtype=dtype)

    scale = torch.tensor(LATENT_SCALE, dtype=torch.float32).view(1, 1, 128)
    shift = torch.tensor(LATENT_SHIFT, dtype=torch.float32).view(1, 1, 128)
    patch = (packed * scale + shift).view(1, 32, 32, 2, 2, 32)
    latent = patch.permute(0, 5, 1, 3, 2, 4).contiguous().view(1, 32, 64, 64).to(device=device, dtype=dtype)

    with torch.inference_mode():
        decoded = decoder(latent).float()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    nhwc = decoded.permute(0, 2, 3, 1).contiguous().cpu().numpy()[0]
    np.asarray(nhwc, dtype="<f4").tofile(args.output_dir / "reference.f32")
    rgb = np.rint((nhwc.clip(-1.0, 1.0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    ppm = args.output_dir / "reference.ppm"
    with ppm.open("wb") as output:
        output.write(b"P6\n512 512\n255\n")
        output.write(rgb.tobytes(order="C"))
    print(f"saved official {args.device} VAE reference to {args.output_dir}")


if __name__ == "__main__":
    main()
