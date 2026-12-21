"""Frozen Hy-Nomas DCAE and double-block prefix response experiment.

Uses upstream source blocks and actual checkpoint weights. Text is a fixed zero
hidden token, so this is a prefix diagnostic, not a complete denoiser.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
_ref_spec = importlib.util.spec_from_file_location(
    "hy_nomas_reference", ROOT / "spec/support/hy_nomas_reference.py"
)
ref = importlib.util.module_from_spec(_ref_spec)
_ref_spec.loader.exec_module(ref)

MODEL = Path("/opt/mldata_ssd/models/hy-nomas")
UPSTREAM = MODEL / "upstream-a31c0fe0bcc4"
ENCODER = MODEL / "dcae-v-encoder-bf16.safetensors"
DIT = (
    MODEL
    / "dit-distilled-bac719a8/weights/diffusion_pytorch_model_ema_0_995.safetensors"
)


def load_encoder(device):
    path = UPSTREAM / "hymm/models/vae/autoencoder_dcae_v.py"
    spec = importlib.util.spec_from_file_location("hy_dcae_source", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    with torch.device("meta"):
        encoder = module.DCAEVEncoder(module.dc_ae_v_f32t4c32_config().encoder)
    with safe_open(str(ENCODER), framework="pt") as f:
        state = {
            k.removeprefix("encoder."): f.get_tensor(k)
            for k in f.keys()
            if k.startswith("encoder.")
        }
        encoder.load_state_dict(state, strict=True, assign=True)
    return encoder.to(device=device, dtype=torch.bfloat16).eval()


def block_adapter(q, k, v, **kwargs):
    q, k, v = [torch.cat(x, dim=1).transpose(1, 2) for x in (q, k, v)]
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).contiguous().flatten(2)


def make_block(index, helpers, device):
    cls = ref._extract_pinned_block(
        UPSTREAM, torch, block_adapter, helpers[-1].apply_rotary_emb, helpers
    )
    block = cls(
        hidden_size=2048,
        heads_num=16,
        mlp_width_ratio=4.0,
        mlp_act_type="gelu_tanh",
        attn_mode="magi_mp_causal",
        qk_norm=True,
        qk_norm_type="rms",
        qkv_bias=True,
        dtype=torch.float32,
        device=torch.device("meta"),
    )
    prefix = f"double_blocks.{index}."
    with safe_open(str(DIT), framework="pt") as f:
        state = {
            k[len(prefix) :]: f.get_tensor(k).float()
            for k in f.keys()
            if k.startswith(prefix)
        }
        block.load_state_dict(state, strict=True, assign=True)
    return block.to(device).eval()


def weight(name, device):
    with safe_open(str(DIT), framework="pt") as f:
        return f.get_tensor(name).to(device=device, dtype=torch.float32)


def linear(x, prefix, device):
    return torch.nn.functional.linear(
        x, weight(prefix + ".weight", device), weight(prefix + ".bias", device)
    )


def make_pair(source, delta, noise, t, next_source=None):
    """Perturb the first slot only when measuring temporal transport."""
    if next_source is not None:
        base = np.stack([source, next_source])
        perturbation = np.stack([delta, np.zeros_like(delta)])
    else:
        base, perturbation = source, delta
    return torch.stack(
        [
            torch.from_numpy((1 - t) * (base + sign * perturbation)).to(noise.device)
            + t * noise
            for sign in (1, -1)
        ]
    )


def main():
    global MODEL, UPSTREAM, ENCODER, DIT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--blocks", type=int, default=54)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--category", help="Restrict to one input category")
    parser.add_argument(
        "--temporal",
        action="store_true",
        help="Inject into the first of two slots and read the second",
    )
    args = parser.parse_args()
    if not 1 <= args.blocks <= 54:
        parser.error("--blocks must be in 1..54")
    MODEL = args.model_root
    UPSTREAM = args.upstream or MODEL / "upstream-a31c0fe0bcc4"
    ENCODER = MODEL / "dcae-v-encoder-bf16.safetensors"
    DIT = (
        MODEL
        / "dit-distilled-bac719a8/weights/diffusion_pytorch_model_ema_0_995.safetensors"
    )
    from scene_response_inputs import injection, requests

    rows = requests(args.cases)
    if args.category:
        rows = [row for row in rows if row["category"] == args.category]
    if not rows:
        parser.error("No matching cases")
    if args.limit:
        rows = rows[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    helpers = ref._install_upstream_modules(UPSTREAM)
    device = torch.device(args.device)
    start = time.monotonic()
    with torch.inference_mode():
        print("Loading DCAE", flush=True)
        encoder = load_encoder(device)
        print("DCAE loaded", flush=True)
        sources = []
        for row in rows:
            # Stretch to the square grid supplied by the experiment.
            image = (
                Image.open(row["image"])
                .convert("RGB")
                .resize((512, 512), Image.Resampling.LANCZOS)
            )
            pixels = np.asarray(image).copy().astype(np.float32) / 127.5 - 1
            frames = 8 if args.temporal else 4
            x = (
                torch.from_numpy(pixels)
                .permute(2, 0, 1)[None, :, None]
                .repeat(1, 1, frames, 1, 1)
            )
            z = encoder(x.to(device=device, dtype=torch.bfloat16))
            if z.shape[2] != frames // 4:
                raise ValueError(f"Unexpected encoder temporal shape {z.shape}")
            print("Encoded", row["id"], flush=True)
            source = z[0, :, 0].permute(1, 2, 0).float().cpu().numpy()
            if args.temporal:
                row["_next_source"] = z[0, :, 1].permute(1, 2, 0).float().cpu().numpy()
            delta = injection(source, row["point"], row["drag"]).astype(np.float32)
            sources.append((row, source, delta))
        del encoder
        if args.device == "mps":
            torch.mps.empty_cache()
        t = 0.35
        slots = 2 if args.temporal else 1
        noise_shape = (slots, 16, 16, 32) if args.temporal else (16, 16, 32)
        noise = torch.randn(
            noise_shape, generator=torch.Generator().manual_seed(1729)
        ).to(device)
        timestep = torch.tensor([350.0], device=device)
        half = 128
        freqs = torch.exp(
            -np.log(10000) * torch.arange(half, device=device).float() / half
        )
        phase = timestep[:, None] * freqs
        t_embed = torch.cat([phase.cos(), phase.sin()], -1)
        vec = linear(
            torch.nn.functional.silu(linear(t_embed, "time_in.mlp.0", device)),
            "time_in.mlp.2",
            device,
        )
        cos, sin = helpers[-1].get_nd_rotary_pos_embed(
            [16, 56, 56], (slots, 16, 16), theta=256, use_real=True, device=device
        )
        assert torch.isfinite(vec).all(), "nonfinite timestep"
        states = []
        for row, source, delta in sources:
            xs = make_pair(source, delta, noise, t, row.get("_next_source"))
            h = torch.nn.functional.linear(
                xs.reshape(2, slots * 256, 32),
                weight("img_in.proj.weight", device).reshape(2048, 32),
                weight("img_in.proj.bias", device),
            )
            assert torch.isfinite(h).all(), "nonfinite projection"
            txt = torch.zeros((2, 1, 2048), dtype=torch.float32, device=device)
            states.append((row, source, delta, xs, h, txt))
        for i in range(args.blocks):
            block = make_block(i, helpers, device)
            updated = []
            for row, source, delta, xs, h, txt in states:
                h, txt = block(
                    h,
                    txt,
                    vec.expand(2, -1),
                    vec.expand(2, -1),
                    freqs_cis=(cos, sin),
                    text_mask=None,
                    attn_param={"num_prompts": 1},
                    txt_tokens_per_block=1,
                    prompt_video_boundaries=[0, slots * 256],
                )
                assert torch.isfinite(h).all() and torch.isfinite(txt).all(), (
                    f"nonfinite block {i}"
                )
                updated.append((row, source, delta, xs, h, txt))
            states = updated
            del block
            print(
                f"block {i + 1}/{args.blocks} elapsed {time.monotonic() - start:.1f}s",
                flush=True,
            )
        for row, source, delta, xs, h, txt in states:
            shift, scale = linear(
                torch.nn.functional.silu(vec), "final_layer.adaLN_modulation.1", device
            ).chunk(2, -1)
            norm = torch.nn.functional.layer_norm(h, (2048,), eps=1e-6)
            v = linear(
                norm * (1 + scale[:, None]) + shift[:, None],
                "final_layer.linear",
                device,
            )
            assert torch.isfinite(v).all(), "nonfinite velocity"
            clean = (
                (xs.float().reshape(2, slots * 256, 32) - t * v.float())
                .reshape(2, slots, 16, 16, 32)
                .cpu()
                .numpy()
            )
            clean = clean[:, -1]
            extra = {"target_source": row["_next_source"]} if args.temporal else {}
            np.savez(
                args.output / (row["id"] + ".npz"),
                source=source,
                delta=delta,
                plus=clean[0],
                minus=clean[1],
                **extra,
            )
    metadata = {
        "blocks": args.blocks,
        "device": args.device,
        "dit_compute": "float32",
        "encoder_compute": "bfloat16",
        "sigma": 0.35,
        "timestep": 350,
        "noise_seed": 1729,
        "frames": 8 if args.temporal else 4,
        "temporal": args.temporal,
        "source_size": [512, 512],
        "latent_layout": "HWC",
        "text_conditioning": "one zero hidden token",
        "scope": (
            "first-slot intervention, second-slot readout"
            if args.temporal
            else "same-slot intervention and readout"
        ),
        "checkpoint": str(DIT),
        "encoder": str(ENCODER),
        "upstream": str(UPSTREAM),
        "seconds": time.monotonic() - start,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                "blocks": args.blocks,
                "seconds": time.monotonic() - start,
                "scope": metadata["scope"],
            }
        )
    )


if __name__ == "__main__":
    main()
