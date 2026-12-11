#!/usr/bin/env python3
"""Emit a CPU witness for the no-reference FP8 denoiser boundary."""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
from pathlib import Path
import subprocess
import sys

UPSTREAM_REVISION = "8d4685de27e2ba222dee8c757842c923f4cbb67d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_bytes(tensor) -> bytes:
    import torch

    return tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()


def encode_f32(tensor) -> str:
    import torch
    import numpy as np

    data = tensor.detach().to(dtype=torch.float32).contiguous().numpy()
    return base64.b64encode(data.astype("<f4", copy=False).tobytes()).decode("ascii")


def load_boundary_model(upstream: Path, weights: Path):
    import torch
    from safetensors import safe_open

    source_root = upstream / "src"
    sys.path.insert(0, str(source_root))
    from ideogram4.modeling_ideogram4_6 import (  # noqa: PLC0415
        Ideogram4_6Config,
        Ideogram4_6Transformer,
    )
    from ideogram4.quantized_loading import swap_linears_to_fp8  # noqa: PLC0415

    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"expected upstream {UPSTREAM_REVISION}, found {revision}")

    index = weights / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    config = Ideogram4_6Config()
    if config.llm_features_dim != 53248 or config.emb_dim != 4608 or config.in_channels != 128:
        raise ValueError("pinned upstream Ideogram boundary dimensions changed")

    module_prefixes = (
        "input_proj",
        "llm_cond_norm",
        "llm_cond_proj",
        "t_embedding.mlp_in",
        "t_embedding.mlp_out",
        "adaln_proj",
        "embed_image_indicator",
        "reference_latent_indicator",
        "ref_latent_proj",
        "final_layer.adaln_modulation",
        "final_layer.linear",
    )
    fp8_linears = {
        "input_proj",
        "llm_cond_proj",
        "t_embedding.mlp_in",
        "t_embedding.mlp_out",
        "adaln_proj",
        "ref_latent_proj",
        "final_layer.adaln_modulation",
        "final_layer.linear",
    }
    selected_names = sorted(
        name
        for name in weight_map
        if any(name == prefix or name.startswith(prefix + ".") for prefix in module_prefixes)
        and not name.endswith(".weight.quant_state.bitsandbytes__nf4")
    )
    tensors = {}
    tensor_digest = hashlib.sha256()
    with contextlib.ExitStack() as stack:
        shards = {
            filename: stack.enter_context(
                safe_open(weights / "transformer" / filename, framework="pt", device="cpu")
            )
            for filename in sorted({weight_map[name] for name in selected_names})
        }
        for name in selected_names:
            tensor = shards[weight_map[name]].get_tensor(name)
            if any(name == f"{prefix}.weight" for prefix in fp8_linears):
                if tensor.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"expected FP8 E4M3 weights for {name}, found {tensor.dtype}")
            raw = tensor_bytes(tensor)
            tensor_digest.update(name.encode("utf-8"))
            tensor_digest.update(str(tuple(tensor.shape)).encode("ascii"))
            tensor_digest.update(str(tensor.dtype).encode("ascii"))
            tensor_digest.update(raw)
            tensors[name] = tensor

    with torch.device("meta"):
        model = Ideogram4_6Transformer(config)
    swap_linears_to_fp8(model, tensors, compute_dtype=torch.bfloat16)

    modules = {
        "input_proj": model.input_proj,
        "llm_cond_norm": model.llm_cond_norm,
        "llm_cond_proj": model.llm_cond_proj,
        "t_embedding.mlp_in": model.t_embedding.mlp_in,
        "t_embedding.mlp_out": model.t_embedding.mlp_out,
        "adaln_proj": model.adaln_proj,
        "embed_image_indicator": model.embed_image_indicator,
        "reference_latent_indicator": model.reference_latent_indicator,
        # Upstream executes this projection even though the no-reference mask
        # clears its result. Loading it lets the oracle call Transformer.forward.
        "ref_latent_proj": model.ref_latent_proj,
        "final_layer.adaln_modulation": model.final_layer.adaln_modulation,
        "final_layer.linear": model.final_layer.linear,
    }
    for prefix, module in modules.items():
        local = {
            name[len(prefix) + 1 :]: tensor
            for name, tensor in tensors.items()
            if name.startswith(prefix + ".")
        }
        result = module.load_state_dict(local, strict=True, assign=True)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError(f"incomplete upstream module load for {prefix}: {result}")

    # Only the boundary is under test; removing the 34 transformer blocks keeps
    # the CPU oracle small while the real upstream forward executes both sides.
    model.layers = torch.nn.ModuleList([])
    model.eval()
    return model, revision, sha256(index), tensor_digest.hexdigest(), config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")

    import torch

    torch.set_num_threads(min(8, torch.get_num_threads()))
    model, revision, index_hash, tensor_hash, config = load_boundary_model(
        args.upstream.resolve(), args.weights.resolve()
    )
    from ideogram4.constants import LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR

    generator = torch.Generator(device="cpu").manual_seed(460813)
    text_tokens, image_tokens = 1, 1
    total_tokens = text_tokens + image_tokens
    text = torch.randn((text_tokens, config.llm_features_dim), generator=generator, dtype=torch.float32)
    latent = torch.randn((image_tokens, config.in_channels), generator=generator, dtype=torch.float32)
    timestep = torch.tensor([0.3141592741], dtype=torch.float32)

    llm_features = torch.randn((1, total_tokens, config.llm_features_dim), generator=generator, dtype=torch.float32)
    llm_features[:, :text_tokens] = text
    x = torch.randn((1, total_tokens, config.in_channels), generator=generator, dtype=torch.float32)
    x[:, text_tokens:] = latent
    ref_latents = torch.zeros((1, total_tokens, config.ref_in_channels), dtype=torch.float32)
    indicator = torch.tensor([[LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR]], dtype=torch.long)
    position_ids = torch.tensor([[[0, 0, 0], [65536, 0, 0]]], dtype=torch.int32)
    segment_ids = torch.zeros((1, total_tokens), dtype=torch.long)

    captured = {}

    def capture_final_inputs(_module, inputs, kwargs):
        captured["hidden"] = inputs[0].detach().to(torch.float32).contiguous()
        captured["adaln"] = kwargs["c"].detach().to(torch.float32).contiguous()

    def capture_final_linear_input(_module, inputs):
        captured["final_linear_input"] = inputs[0].detach().contiguous()

    def capture_adaln_proj_input(_module, inputs):
        captured["adaln_proj_input"] = inputs[0].detach().contiguous()

    hook = model.final_layer.register_forward_pre_hook(capture_final_inputs, with_kwargs=True)
    linear_hook = model.final_layer.linear.register_forward_pre_hook(capture_final_linear_input)
    adaln_hook = model.adaln_proj.register_forward_pre_hook(capture_adaln_proj_input)
    with torch.inference_mode():
        velocity = model(
            llm_features=llm_features,
            x=x,
            ref_latents=ref_latents,
            t=timestep,
            position_ids=position_ids,
            segment_ids=segment_ids,
            indicator=indicator,
        ).detach()
    hook.remove()
    linear_hook.remove()
    adaln_hook.remove()
    velocity_image = velocity[:, text_tokens:].contiguous()

    adaln_proj = model.adaln_proj
    adaln_weight_bf16 = adaln_proj.weight.to(torch.bfloat16) * adaln_proj.weight_scale.to(
        torch.bfloat16
    ).unsqueeze(1)
    adaln_bias = adaln_proj.bias.to(torch.float32)
    adaln_proj_input = captured["adaln_proj_input"].reshape(-1, config.emb_dim).to(torch.float64)
    adaln_abs_product_sum = torch.matmul(
        adaln_proj_input.abs(), adaln_weight_bf16.to(torch.float64).abs().T
    ) + adaln_bias.to(torch.float64).abs()

    final_linear = model.final_layer.linear
    final_weight_bf16 = final_linear.weight.to(torch.bfloat16) * final_linear.weight_scale.to(
        torch.bfloat16
    ).unsqueeze(1)
    final_bias = final_linear.bias.to(torch.float32)
    final_linear_input = captured["final_linear_input"][:, text_tokens:].to(torch.float64)
    final_abs_product_sum = torch.matmul(
        final_linear_input.abs(), final_weight_bf16.to(torch.float64).abs().T
    ) + final_bias.to(torch.float64).abs()

    expected = {
        "provenance": {
            "upstream_revision": revision,
            "modeling_source_sha256": sha256(args.upstream / "src" / "ideogram4" / "modeling_ideogram4_6.py"),
            "quantized_loading_source_sha256": sha256(args.upstream / "src" / "ideogram4" / "quantized_loading.py"),
            "generation_path": "official Ideogram4_6Transformer.forward with the 34 layers removed; actual FP8 boundary tensors",
            "weights_snapshot": args.weights.name,
            "weights_index_sha256": index_hash,
            "selected_boundary_tensors_sha256": tensor_hash,
            "torch_version": torch.__version__,
        },
        "shape": {
            "text_tokens": text_tokens,
            "image_tokens": image_tokens,
            "hidden": config.emb_dim,
            "llm_features": config.llm_features_dim,
            "latent_channels": config.in_channels,
            "adaln": config.adanln_dim,
        },
        "timestep_f32": float(timestep.item()),
        "text_f32_le_base64": encode_f32(text),
        "latents_f32_le_base64": encode_f32(latent),
        "latents_bf16_input_proj_f32_le_base64": encode_f32(
            latent.to(dtype=torch.bfloat16).to(dtype=torch.float32)
        ),
        "hidden_bf16_values_f32_le_base64": encode_f32(captured["hidden"]),
        "adaln_bf16_values_f32_le_base64": encode_f32(captured["adaln"]),
        "adaln_linear_abs_product_sum_f32_le_base64": encode_f32(adaln_abs_product_sum),
        "velocity_image_bf16_values_f32_le_base64": encode_f32(velocity_image),
        "velocity_linear_abs_product_sum_f32_le_base64": encode_f32(final_abs_product_sum),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(expected, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "upstream_revision": revision,
        "weights_snapshot": args.weights.name,
        "selected_boundary_tensors_sha256": tensor_hash,
        "hidden_shape": list(captured["hidden"].shape),
        "velocity_image_shape": list(velocity_image.shape),
        "velocity_linear_abs_product_sum_shape": list(final_abs_product_sum.shape),
        "adaln_linear_abs_product_sum_shape": list(adaln_abs_product_sum.shape),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
