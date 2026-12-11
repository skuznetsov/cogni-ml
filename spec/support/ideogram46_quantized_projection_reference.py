#!/usr/bin/env python3
"""Export an official quantized attention projection and a CPU GEMM oracle."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def write_tensor(directory, name, tensor):
    array = tensor.contiguous().view(torch.uint8).numpy()
    (directory / name).write_bytes(array.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=257)
    parser.add_argument("--projection", choices=("out", "qkv"), default="qkv")
    parser.add_argument("--format", choices=("fp8", "nf4"), default="fp8")
    parser.add_argument("--activation-capture", type=Path)
    args = parser.parse_args()
    if not 0 < args.tokens <= 2048:
        parser.error("--tokens must be in 1..2048")
    if args.activation_capture and args.projection != "qkv":
        parser.error("the activation capture contains the QKV input")
    torch.set_num_threads(4)
    parameter, output_dim = {"out": ("o", 4608), "qkv": ("qkv", 13824)}[args.projection]
    prefix = f"layers.0.attention.{parameter}"
    with safe_open(args.shard, framework="pt") as checkpoint:
        weight = checkpoint.get_tensor(f"{prefix}.weight")
        if args.format == "fp8":
            scale = checkpoint.get_tensor(f"{prefix}.weight_scale")
            if weight.dtype != torch.float8_e4m3fn or weight.shape != (output_dim, 4608):
                raise ValueError("Unexpected FP8 projection dimensions or dtype")
            if scale.dtype != torch.float32 or scale.shape != (output_dim,):
                raise ValueError("Unexpected per-output row scale dimensions or dtype")
            expanded = weight.bfloat16() * scale.bfloat16().unsqueeze(1)
            packed = [("weight.fp8", weight), ("scale.f32", scale)]
        else:
            from bitsandbytes.functional import QuantState, dequantize_4bit

            state_keys = (
                f"{prefix}.weight.{suffix}"
                for suffix in ("absmax", "quant_map", "quant_state.bitsandbytes__nf4")
            )
            state_tensors = {key: checkpoint.get_tensor(key) for key in state_keys}
            state_tensor = state_tensors[f"{prefix}.weight.quant_state.bitsandbytes__nf4"]
            metadata = json.loads(state_tensor.numpy().tobytes())
            scale = state_tensors[f"{prefix}.weight.absmax"]
            codebook = state_tensors[f"{prefix}.weight.quant_map"]
            if metadata != {"quant_type": "nf4", "blocksize": 64, "dtype": "float32", "shape": [output_dim, 4608]}:
                raise ValueError(f"Unexpected NF4 quantization state: {metadata}")
            count = output_dim * 4608
            if (weight.dtype, weight.shape) != (torch.uint8, (count // 2, 1)):
                raise ValueError("Unexpected packed NF4 weight")
            if (scale.dtype, scale.shape) != (torch.float32, (count // 64,)):
                raise ValueError("Unexpected NF4 block scales")
            if (codebook.dtype, codebook.shape) != (torch.float32, (16,)):
                raise ValueError("Unexpected NF4 codebook")
            state = QuantState.from_dict(state_tensors, device=torch.device("cpu"))
            expanded = dequantize_4bit(weight, state).bfloat16()
            packed = [("weight.nf4", weight), ("scale.f32", scale), ("codebook.f32", codebook)]

    if args.activation_capture:
        with safe_open(args.activation_capture, framework="pt") as capture:
            activation = capture.get_tensor("input").squeeze(0)[:args.tokens]
        if activation.shape != (args.tokens, 4608) or activation.dtype != torch.bfloat16:
            raise ValueError("Expected captured BF16 activation with enough tokens")
    else:
        generator = torch.Generator().manual_seed(1729)
        activation = torch.randn((args.tokens, 4608), generator=generator).bfloat16()

    # Keep the dot products in Float32 to compare before the final BF16 cast.
    expected = F.linear(activation.float(), expanded.float())
    if not expected.isfinite().all():
        raise ValueError("Invalid reference output")
    args.output.mkdir(parents=True)
    for name, tensor in (
        *packed,
        ("input.f32", activation.float()),
        ("expanded.bf16", expanded),
        ("output.f32", expected),
    ):
        write_tensor(args.output, name, tensor)


if __name__ == "__main__":
    main()
