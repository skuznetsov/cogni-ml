#!/usr/bin/env python3
"""Export compact HyNomas video prompt conditioning from local Qwen weights."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("/opt/mldata_ssd/models/hy-nomas")
CHECKPOINT = MODEL / "qwen25-vl-7b"
UPSTREAM = MODEL / "upstream-911cea6458a8"
SCENE_UPSTREAM = MODEL / "upstream-a31c0fe0bcc4"


def helper(name):
    path = ROOT / "examples/support" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_prompts(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("prompts.json must be a nonempty object")
    for key, prompt in value.items():
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key):
            raise ValueError("prompt keys must be safe lowercase identifiers")
        if not isinstance(prompt, str) or not prompt.strip() or "\0" in prompt:
            raise ValueError(f"invalid prompt for {key}")
        if len(prompt.encode("utf-8")) > 65536:
            raise ValueError(f"prompt exceeds 64 KiB: {key}")
    return value


def compact_crop(hidden, crop_start, mask):
    """Keep only attended suffix rows after running the full padded decoder."""
    if hidden.ndim != 3 or hidden.shape[0] != 1 or len(mask) != hidden.shape[1]:
        raise ValueError("unexpected hidden or mask shape")
    suffix = mask[crop_start:]
    if not suffix or any(x not in (0, 1) for x in suffix) or not suffix[0]:
        raise ValueError("invalid crop mask")
    count = sum(suffix)
    if suffix != [1] * count + [0] * (len(suffix) - count):
        raise ValueError("expected right padding")
    return hidden[:, crop_start : crop_start + count, :]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--scene-upstream", type=Path, default=SCENE_UPSTREAM)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import torch
    from safetensors import safe_open

    prompts = validate_prompts(
        json.loads((args.directory / "prompts.json").read_text(encoding="utf-8"))
    )
    for key in prompts:
        for suffix in (".text.npy", ".text.json"):
            if (args.directory / (key + suffix)).exists():
                raise FileExistsError(f"refusing to overwrite output for {key}")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    prompt_helper = helper("qwen25_hy_nomas_prompt_reference")
    pretrained = helper("qwen25_pretrained_reference")
    # The prompt helper pins the 911 checkout; the scene checkout must have the
    # same encoder and template sources before we use that rendering contract.
    for rel, digest in (
        ("hymm/models/text_encoder/encoder.py", prompt_helper.UPSTREAM_ENCODER_SHA256),
        ("configs/constants.py", prompt_helper.UPSTREAM_CONSTANTS_SHA256),
    ):
        if prompt_helper._sha256_file(args.scene_upstream / rel) != digest:
            raise ValueError(f"scene upstream differs from prompt contract: {rel}")
    receipt = args.checkpoint / "checkpoint-download.json"
    prepared = {}
    with tempfile.TemporaryDirectory() as temp:
        for key, prompt in prompts.items():
            path = Path(temp) / (key + ".txt")
            path.write_text(prompt, encoding="utf-8")
            prepared[key] = prompt_helper.build_prompt(
                args.checkpoint, receipt, args.upstream, path
            )

    config = json.loads((args.checkpoint / "config.json").read_text())
    values = pretrained._text_config(config)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    receipt_data = json.loads(receipt.read_text())
    for name in set(index.values()):
        if (
            Path(name).name != name
            or (args.checkpoint / name).stat().st_size
            != receipt_data["files"][name]["nbytes"]
        ):
            raise ValueError(f"checkpoint shard size mismatch: {name}")
    modeling, configuration, sources, version = (
        pretrained._load_upstream_helper()._import_official(torch)
    )
    cfg = pretrained._parse_text_config(configuration, values)
    device = torch.device(args.device)
    keys = list(prepared)
    ids = torch.tensor([prepared[k][0]["token_ids"] for k in keys], dtype=torch.long)
    masks = torch.tensor(
        [prepared[k][0]["attention_mask"] for k in keys],
        dtype=torch.long,
        device=device,
    )
    # Selected embedding rows avoid loading the unused vision and LM heads.
    unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    with safe_open(
        str(args.checkpoint / index[pretrained.EMBEDDING_KEY]),
        framework="pt",
        device="cpu",
    ) as f:
        emb = f.get_slice(pretrained.EMBEDDING_KEY)
        rows = torch.stack([emb[int(i)] for i in unique])
    if rows.dtype != torch.bfloat16:
        raise ValueError("embedding is not BF16")
    hidden = rows.to(device)[inverse.to(device)]
    del rows
    length = ids.shape[1]
    pos = torch.arange(length, device=device)
    positions = pos.view(1, 1, -1).expand(3, len(keys), -1).contiguous()
    rotary = modeling.Qwen2_5_VLRotaryEmbedding(config=cfg, device=device).eval()
    with torch.inference_mode():
        cos, sin = rotary(hidden, positions)
        causal = modeling.create_causal_mask(
            config=cfg,
            input_embeds=hidden,
            attention_mask=masks,
            cache_position=pos,
            past_key_values=None,
            position_ids=None,
        )
        for i in range(pretrained.PREFIX_LAYER_COUNT):
            with torch.device("meta"):
                layer = modeling.Qwen2_5_VLDecoderLayer(cfg, layer_idx=i)
            shapes = pretrained._expected_weight_names(layer)
            groups = {}
            for name in shapes:
                full = f"model.layers.{i}.{name}"
                groups.setdefault(index[full], []).append((name, full))
            state = {}
            for shard, entries in groups.items():
                with safe_open(
                    str(args.checkpoint / shard), framework="pt", device="cpu"
                ) as f:
                    for name, full in entries:
                        tensor = f.get_tensor(full)
                        if (
                            tensor.dtype != torch.bfloat16
                            or tuple(tensor.shape) != shapes[name]
                        ):
                            raise ValueError(f"invalid decoder tensor {full}")
                        state[name] = tensor.to(device)
            layer.load_state_dict(state, strict=True, assign=True)
            del state
            layer.eval()
            hidden = layer(
                hidden_states=hidden,
                attention_mask=causal,
                position_ids=None,
                past_key_values=None,
                cache_position=pos,
                position_embeddings=(cos, sin),
                output_attentions=False,
                use_cache=False,
            )[0]
            del layer
            print(f"Qwen layer {i + 1}/26", flush=True)
        if not torch.isfinite(hidden).all().item():
            raise ValueError("nonfinite Qwen output")
        for j, key in enumerate(keys):
            meta = prepared[key][1]
            crop = compact_crop(
                hidden[j : j + 1], meta["crop_start"], meta["attention_mask"]
            )
            array = crop[0].float().cpu().numpy()
            output = args.directory / (key + ".text.npy")
            receipt_out = args.directory / (key + ".text.json")
            if output.exists() or receipt_out.exists():
                raise FileExistsError(f"refusing to overwrite output for {key}")
            np.save(output, array, allow_pickle=False)
            record = {
                "schema": "hy_box_prompt_text_v1",
                "model_revision": prompt_helper.MODEL_REVISION,
                "state": 26,
                "final_norm": False,
                "dtype": "float32 expanded from bfloat16",
                "shape": list(array.shape),
                "crop_start": meta["crop_start"],
                "token_ids": meta["token_ids"],
                "attention_mask": meta["attention_mask"],
                "prompt_sha256": meta["prompt_sha256"],
                "template_sha256": meta["template_sha256"],
                "array_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "checkpoint_receipt_sha256": hashlib.sha256(
                    receipt.read_bytes()
                ).hexdigest(),
                "transformers_version": version,
            }
            receipt_out.write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Wrote {output}: {array.shape}", flush=True)


if __name__ == "__main__":
    main()
