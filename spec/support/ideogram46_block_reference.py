#!/usr/bin/env python3
"""Write an isolated block comparison from the pinned upstream implementation."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from ideogram4.modeling_ideogram4_6 import Ideogram4_6MRoPE, Ideogram4_6TransformerBlock
from ideogram4.quantized_loading import swap_linears_to_fp8


def load_block(model, layer, packed_format):
    directory = model / "transformer"
    index = directory / "diffusion_pytorch_model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    prefix = f"layers.{layer}."
    shards = {}
    for name, shard in weight_map.items():
        if name.startswith(prefix):
            shards.setdefault(shard, []).append(name)

    state = {}
    for shard, names in shards.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as checkpoint:
            for name in names:
                state[name.removeprefix(prefix)] = checkpoint.get_tensor(name)
    if packed_format == "nf4":
        from bitsandbytes.functional import QuantState, dequantize_4bit

        for name in tuple(state):
            if name.endswith(".weight") and state[name].dtype == torch.uint8:
                fields = {key: state.pop(key) for key in tuple(state) if key.startswith(f"{name}.")}
                quantization = QuantState.from_dict(fields, device=torch.device("cpu"))
                state[name] = dequantize_4bit(state[name], quantization).bfloat16()
    with torch.device("meta"):
        block = Ideogram4_6TransformerBlock(4608, 12288, 18, 1e-5, 512)
        if packed_format == "fp8":
            swap_linears_to_fp8(block, state, torch.bfloat16)
    block.load_state_dict(state, assign=True)
    return block.eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", default=33, type=int)
    parser.add_argument("--layer", default=0, type=int)
    parser.add_argument("--format", default="fp8", choices=("fp8", "nf4"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    block = load_block(args.model, args.layer, args.format)
    rng = torch.Generator().manual_seed(1729)
    x = (torch.randn((1, args.tokens, 4608), generator=rng) * 0.25).bfloat16()
    adaln = (torch.randn((1, 1, 512), generator=rng) * 0.125).bfloat16()
    slots = torch.arange(args.tokens, dtype=torch.int32)
    image_slots = (slots - 7).clamp_min(0)
    image_positions = 65536 + torch.stack(
        (torch.zeros_like(slots), image_slots // 32, image_slots % 32), dim=-1
    )
    positions = torch.where(slots[:, None] < 7, slots[:, None], image_positions).unsqueeze(0)
    rope = Ideogram4_6MRoPE(256, 5_000_000, (24, 20, 20))
    cos, sin = (table.bfloat16() for table in rope(positions))
    segments = torch.ones((1, args.tokens), dtype=torch.int32)
    expected = block(x, segments, cos, sin, adaln).float()
    assert torch.isfinite(expected).all()
    args.output.mkdir(parents=True)
    for name, value in {
        "input.f32": x.float(),
        "adaln.f32": adaln.float(),
        "positions.i32": positions,
        "output.f32": expected,
    }.items():
        value.contiguous().numpy().tofile(args.output / name)
    (args.output / "manifest.json").write_text(
        json.dumps({"layer": args.layer, "tokens": args.tokens, "format": args.format}) + "\n"
    )


if __name__ == "__main__":
    main()
