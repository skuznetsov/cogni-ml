#!/usr/bin/env python3
"""Describe anonymous masked PNGs with the local Qwen2.5-VL checkpoint.

Run with the hy-nomas-oracle-torch2.8.0 Python. Outputs are indexed in
argument order. No filename, PNG metadata, scene prompt, or candidate text
is supplied to the model. The input pixels must already be masked.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

CHECKPOINT = Path("/opt/mldata_ssd/models/hy-nomas/qwen25-vl-7b")
PROMPT = (
    "Describe the main visible object in this image in one or two short English "
    "sentences. Include its visible shape, colors, and pattern or texture if any. "
    "If the object is unclear, say so."
)
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 256 * 28 * 28


def offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def load_image(path):
    from PIL import Image

    with Image.open(path) as source:
        if source.format != "PNG":
            raise ValueError("expected PNG input")
        source.load()
        # A new image prevents embedded textual metadata from surviving.
        rgba = source.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (127, 127, 127, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")


class InputProcessor:
    """Use the official image preprocessing and Qwen chat template locally."""

    def __init__(self, checkpoint):
        # The existing oracle environment has an incompatible optional
        # torchvision registration. The slow processor uses Pillow/NumPy.
        from transformers.utils import import_utils

        import_utils._torchvision_available = False
        from transformers import AutoTokenizer
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(checkpoint), local_files_only=True, trust_remote_code=False
        )
        self.images = Qwen2VLImageProcessor(min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
            }
        ]
        self.template = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if self.template.count("<|image_pad|>") != 1:
            raise ValueError("unexpected local tokenizer image template")

    def __call__(self, image):
        pixels = self.images(images=image, return_tensors="pt")
        grid = pixels["image_grid_thw"][0]
        count = int(grid.prod().item()) // self.images.merge_size**2
        if count < 1:
            raise ValueError("image produced no visual tokens")
        # Same expansion as Qwen2_5_VLProcessor, for one image.
        text = self.template.replace("<|image_pad|>", "<|image_pad|>" * count, 1)
        tokens = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        image_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if int((tokens["input_ids"] == image_id).sum().item()) != count:
            raise ValueError("image token count mismatch")
        return {**tokens, **pixels}


def load_model(checkpoint, device):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration

    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    dtype = torch.bfloat16
    model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise RuntimeError(f"checkpoint loading reported {key}: {info[key]}")
    return model.to(device).eval()


def caption(model, processor, image, device, max_new_tokens):
    import torch

    inputs = {key: value.to(device) for key, value in processor(image).items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
        )
    continuation = output[:, inputs["input_ids"].shape[1] :]
    return processor.tokenizer.batch_decode(
        continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", type=Path, nargs="+", help="masked PNGs in output order")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="check images and CPU preprocessing without loading the model",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.max_new_tokens <= 256:
        parser.error("--max-new-tokens must be between 1 and 256")
    offline()
    processor = InputProcessor(args.checkpoint)
    model = None if args.check_inputs else load_model(args.checkpoint, args.device)
    results = []
    for index, path in enumerate(args.png):
        start = time.monotonic()
        try:
            image = load_image(path)
            if args.check_inputs:
                inputs = processor(image)
                result = {
                    "index": index,
                    "status": "preprocessed",
                    "image_grid_thw": inputs["image_grid_thw"].tolist(),
                }
            else:
                description = caption(model, processor, image, args.device, args.max_new_tokens)
                result = {
                    "index": index,
                    "status": "captioned" if description else "empty",
                    "caption": description,
                }
        except Exception as error:
            # Do not emit paths or image metadata in the result.
            result = {"index": index, "status": "error", "error_type": type(error).__name__}
        result["elapsed_seconds"] = round(time.monotonic() - start, 3)
        results.append(result)
    print(json.dumps({"schema": "scene_region_caption.v1", "results": results}, ensure_ascii=False))
    return int(any(item["status"] == "error" for item in results))


if __name__ == "__main__":
    sys.exit(main())
