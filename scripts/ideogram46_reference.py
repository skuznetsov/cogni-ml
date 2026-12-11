#!/usr/bin/env python3
"""Generate offline Ideogram 4.6 Dev reference images on Apple Silicon."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

UPSTREAM_REVISION = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
WEIGHTS_REVISION = "3293483fef40536b15b2edbb9696ecb870432493"


def load_pipeline(weights, device, dtype):
    import torch
    from ideogram4.modeling_ideogram4_6 import (
        Ideogram4_6Config,
        Ideogram4_6MRoPE,
        Ideogram4_6Transformer,
    )
    from ideogram4.pipeline_ideogram4_6 import (
        Ideogram4_6Pipeline,
        Ideogram4_6PipelineConfig,
        _load_autoencoder,
    )
    from safetensors import safe_open

    config = Ideogram4_6PipelineConfig(weights_repo=str(weights))
    dit_config = Ideogram4_6Config()
    with torch.device("meta"):
        transformer = Ideogram4_6Transformer(dit_config)

    index_path = weights / config.conditional_index_filename
    weight_map = json.loads(index_path.read_text())["weight_map"]
    checkpoint_names = set(weight_map)
    state = {}
    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(safe_open(index_path.parent / name, framework="pt"))
            for name in sorted(set(weight_map.values()))
        }
        for name in transformer.state_dict():
            if name.endswith(".attention.qkv.weight"):
                prefix = name.removesuffix("qkv.weight")
                names = [f"{prefix}to_{part}.weight" for part in ("q", "k", "v")]
            elif name.endswith(".attention.o.weight"):
                names = [name.removesuffix("o.weight") + "to_out.0.weight"]
            else:
                names = [name]
            tensors = [shards[weight_map[key]].get_tensor(key) for key in names]
            if any(tensor.dtype not in (torch.bfloat16, torch.float32) for tensor in tensors):
                raise ValueError(f"Expected the BF16 checkpoint at {name}")
            tensor = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
            state[name] = tensor.to(device=device, dtype=dtype)
            checkpoint_names.difference_update(names)
    if checkpoint_names:
        raise ValueError(f"Unexpected DiT keys: {sorted(checkpoint_names)[:5]}")
    transformer.load_state_dict(state, assign=True)
    # This non-persistent buffer must stay Float32: image positions start at 65536.
    transformer.rotary_emb = Ideogram4_6MRoPE(
        dit_config.emb_dim // dit_config.num_heads, dit_config.rope_theta, dit_config.mrope_section
    ).to(device)
    transformer.eval()
    print("DiT loaded", flush=True)

    encoder, tokenizer = load_text_encoder(weights, config, device, dtype)
    print("Text encoder loaded", flush=True)
    autoencoder = _load_autoencoder(str(weights / config.autoencoder_filename), device, dtype)
    return Ideogram4_6Pipeline(transformer, encoder, tokenizer, autoencoder, config, device, dtype)


def load_text_encoder(weights, config, device, dtype):
    from transformers import AutoModel, AutoTokenizer

    text_config = json.loads((weights / config.text_encoder_subfolder / "config.json").read_text())
    if "quantization_config" in text_config or text_config.get("ideogram_fp8_weight_only"):
        raise ValueError("Expected the BF16 text encoder")
    tokenizer = AutoTokenizer.from_pretrained(
        weights / config.tokenizer_subfolder, local_files_only=True
    )
    encoder = AutoModel.from_pretrained(
        weights / config.text_encoder_subfolder,
        dtype=dtype,
        device_map={"": str(device)},
        local_files_only=True,
    ).eval()
    return encoder, tokenizer


def local_schedule(height, width):
    from ideogram4.sampler_configs import PRESETS_4_6
    from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals

    preset = PRESETS_4_6["V4_6_TURBO_12"]
    transform = get_schedule_for_resolution(
        (height, width), known_mean=preset.mu, std=preset.std, alpha=preset.alpha
    )
    # The upstream logit-normal transform uses Float64, which MPS lacks.
    sigmas = transform(make_step_intervals(preset.num_steps)).tolist()
    return list(zip(sigmas[:0:-1], sigmas[-2::-1]))


def conditioning(pipeline, inputs, compact):
    import torch

    cond_len = inputs["cond_len"]
    limit = cond_len if compact else None
    arguments = [
        inputs[key][:, :limit]
        for key in ("token_ids", "text_position_ids", "indicator")
    ]
    text = pipeline._encode_text(*arguments)
    if compact:
        # Image slots follow the single unpadded prompt and cannot influence
        # earlier causal activations. Only text slots reach llm_cond_proj.
        return torch.nn.functional.pad(text, (0, 0, 0, inputs["num_image_tokens"]))
    return text


def compare_conditioning(pipeline, inputs):
    import torch

    times = {"full": [], "compact": []}
    comparisons = []
    for pair in range(4):
        modes = ("compact", "full") if pair % 2 else ("full", "compact")
        outputs = {}
        for mode in modes:
            started = time.perf_counter()
            outputs[mode] = conditioning(pipeline, inputs, mode == "compact")[:, :inputs["cond_len"]]
            if pipeline.device.type == "mps":
                torch.mps.synchronize()
            if pair:
                times[mode].append(time.perf_counter() - started)
        full = outputs["full"]
        compact = outputs["compact"]
        if not torch.isfinite(full).all().item() or not torch.isfinite(compact).all().item():
            raise RuntimeError("Invalid text conditioning A/B output")
        delta = (full.float() - compact.float()).abs()
        comparisons.append({
            "identical": torch.equal(full, compact),
            "max_abs_delta": delta.max().item(),
            "mean_abs_delta": delta.mean().item(),
        })
    return {
        "identical": all(pair["identical"] for pair in comparisons),
        "max_abs_delta": max(pair["max_abs_delta"] for pair in comparisons),
        "mean_abs_delta": max(pair["mean_abs_delta"] for pair in comparisons),
        "text_tokens": inputs["cond_len"],
        "image_tokens": inputs["num_image_tokens"],
        "elapsed_seconds": times,
    }


def generate(pipeline, prompt, height, width, seed, compact_text=False, capture=None, compare_text=False):
    import torch
    from ideogram4.pipeline_ideogram4_6 import check_sizes

    def synchronize():
        if pipeline.device.type == "mps":
            torch.mps.synchronize()

    stages = {}
    started = time.perf_counter()
    width, height = check_sizes([[]], height=height, width=width, config=pipeline.config)
    pipeline._verify_prompts([prompt])
    inputs = pipeline._build_inputs([prompt], [[]], height=height, width=width)
    cond_len = inputs["cond_len"]

    llm_features = conditioning(pipeline, inputs, compact_text)
    synchronize()
    stages["conditioning_seconds"] = time.perf_counter() - started

    shape = (1, inputs["num_image_tokens"], pipeline.conditional_transformer.config.in_channels)
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)
    z = torch.randn(shape, device=pipeline.device, dtype=torch.float32, generator=generator)
    padding = z.new_zeros((1, cond_len, shape[-1]))
    times = local_schedule(height, width)
    synchronize()
    started = time.perf_counter()
    for index, (t, s) in enumerate(times):
        if index == 0 and capture is not None:
            qkv = pipeline.conditional_transformer.layers[0].attention.qkv

            def capture_qkv(module, args, out):
                from safetensors.torch import save_file

                save_file(
                    {
                        "input": args[0].detach().cpu().contiguous(),
                        "qkv": out.detach().cpu().contiguous(),
                    },
                    capture,
                )

            hook = qkv.register_forward_hook(capture_qkv)
        else:
            hook = None
        try:
            velocity = pipeline.conditional_transformer(
                llm_features=llm_features,
                x=torch.cat([padding, z], dim=1),
                ref_latents=inputs["ref_latents"],
                t=z.new_full((1,), t),
                position_ids=inputs["position_ids"],
                segment_ids=inputs["segment_ids"],
                indicator=inputs["indicator"],
            )[:, cond_len:]
        finally:
            if hook is not None:
                hook.remove()
        z = z + velocity * (s - t)
    synchronize()
    stages["denoise_seconds"] = time.perf_counter() - started
    if not torch.isfinite(z).all().item():
        raise RuntimeError("Non-finite final latent")
    started = time.perf_counter()
    (image,) = pipeline._decode(z, grid_h=inputs["grid_h"], grid_w=inputs["grid_w"])
    synchronize()
    stages["decode_seconds"] = time.perf_counter() - started
    if compare_text:
        stages["conditioning_ab"] = compare_conditioning(pipeline, inputs)
    return image, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Local pinned BF16 snapshot")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for PNGs and timing")
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--compute-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--compact-text", action="store_true")
    parser.add_argument("--compare-compact-text", action="store_true", help="Run a paired conditioning A/B for prompt one")
    parser.add_argument("--capture-qkv", action="store_true", help="Capture prompt one's first block-0 QKV")
    args = parser.parse_args()

    import torch
    import transformers

    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable")
    if not (args.weights / "model_index.json").is_file():
        parser.error("--weights must point to the local BF16 model snapshot")
    if any(not prompt.strip() for prompt in args.prompt):
        parser.error("--prompt must not be empty")
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    args.output_dir.mkdir(parents=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.compute_dtype]
    device = torch.device(args.device)

    print(f"Loading Ideogram 4.6 Dev on {device} ({dtype})", flush=True)
    started = time.perf_counter()
    with torch.inference_mode():
        pipeline = load_pipeline(args.weights.resolve(), device, dtype)
        if device.type == "mps":
            torch.mps.synchronize()
        report = {
            "upstream_revision": UPSTREAM_REVISION,
            "expected_weights_revision": WEIGHTS_REVISION,
            "weights_path": str(args.weights.resolve()),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": args.device,
            "compute_dtype": args.compute_dtype,
            "seed": args.seed,
            "size": [args.width, args.height],
            "steps": 12,
            "compact_text": args.compact_text,
            "load_seconds": time.perf_counter() - started,
            "images": [],
        }

        for index, prompt in enumerate(args.prompt, 1):
            print(f"Generating reference image {index}", flush=True)
            capture = None
            if args.capture_qkv and index == 1:
                capture = str(args.output_dir / "first-qkv.safetensors")
            image, stages = generate(
                pipeline, prompt, args.height, args.width, args.seed, args.compact_text, capture,
                compare_text=args.compare_compact_text and index == 1,
            )
            filename = f"{index:02}.png"
            image.save(args.output_dir / filename)
            measurements = {"file": filename, "prompt": prompt, **stages}
            report["images"].append(measurements)
            print(json.dumps(measurements), flush=True)
    (args.output_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
