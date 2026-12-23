#!/usr/bin/env python3
"""Recheck anonymous region captions offline with a fixed fragment-aware prompt."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from scene_region_caption import (
    CHECKPOINT,
    InputProcessor,
    PROMPT,
    caption,
    load_image,
    load_model,
    offline,
)

FRAGMENT_PROMPT = (
    "Describe only what is visible in this image. It may be a fragment or "
    "background. Give the visible colors and shapes briefly. If the object "
    "cannot be identified, say unknown. Do not guess or repeat."
)


SHORT_PROMPT = (
    "Name the visible item or fragment in one short noun phrase. "
    "Mention color and pattern if clear. If uncertain, answer unknown."
)


DETAIL_PROMPT = (
    "Describe the visible item in one short noun phrase. Include the base color "
    "and, if patterned, the color and shape of the pattern. If unclear, answer unknown."
)


def set_prompt(processor, prompt):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    processor.template = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if processor.template.count("<|image_pad|>") != 1:
        raise ValueError("unexpected local tokenizer image template")


def warnings(text):
    words = text.lower().split()
    triples = list(zip(words, words[1:], words[2:]))
    repeated = len(triples) != len(set(triples))
    flags = []
    if repeated:
        flags.append("repeated phrase")
    if "addcriterion" in text.lower():
        flags.append("generation artifact")
    if not text.strip():
        flags.append("empty")
    return flags


def background_like(record, source_size):
    width, height = source_size
    return (
        record["bbox"] == [0, 0, width, height] and record["area_pixels"] * 5 >= 3 * width * height
    )


def inspect_inputs(processor, manifest, out):
    audit = {"schema": "scene_region_recheck_inputs.v1", "prompts": {}}
    for label, prompt in (
        ("original", PROMPT),
        ("fragment", FRAGMENT_PROMPT),
        ("short", SHORT_PROMPT),
    ):
        set_prompt(processor, prompt)
        audit["prompts"][label] = {
            "template": processor.template,
            "image_placeholder_count": processor.template.count("<|image_pad|>"),
        }
    audit["images"] = []
    for item in manifest:
        inputs = processor(load_image(out / item["image"]))
        image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        audit["images"].append(
            {
                "image": item["image"],
                "grid_thw": inputs["image_grid_thw"].tolist(),
                "visual_tokens": int((inputs["input_ids"] == image_id).sum().item()),
            }
        )
    (out / "input-audit.json").write_text(json.dumps(audit, indent=2) + "\n")


def matched_views(context, mask, image, offset):
    """Match the mask pixels, their placement and token grid across backgrounds."""
    from PIL import Image, ImageStat

    if mask.mode != "L" or any(mask.histogram()[1:-1]) or mask.getextrema() != (0, 255):
        raise ValueError("Expected both foreground and background")
    padded = Image.new("RGB", context.size, (127, 127, 127))
    padded.paste(image, offset)
    expected = Image.composite(context, Image.new("RGB", context.size, (127, 127, 127)), mask)
    if padded.tobytes() != expected.tobytes():
        raise ValueError("Foreground or registration mismatch")
    exterior = mask.point(lambda x: 255 - x)
    color = tuple(round(x) for x in ImageStat.Stat(context, exterior).mean)
    flat = Image.new("RGB", context.size, color)
    return {
        "padded": padded,
        "flat": Image.composite(context, flat, mask),
        "surround": Image.composite(flat, context, mask),
    }


def margin(scene, record):
    x0, y0, x1, y1 = record["bbox"]
    return max(0, x0 - 36), max(0, y0 - 36), min(scene.width, x1 + 36), min(scene.height, y1 + 36)


def check_clicks(root, out, processor, checkpoint, device):
    """Compare two short flat-background queries on every prior grid selection."""
    from PIL import Image

    grid = root / "grid"
    stats = json.loads((grid / "stats.json").read_text())
    scene = load_image(root / "generation/image.png")
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(checkpoint, device)
    cache, results = {}, []
    for record in stats["regions"]:
        ident = record["id"]
        case = dict(id=ident, click=record["click"], bbox=record["bbox"])
        if background_like(record, stats["source_size"]):
            results.append({**case, "warnings": ["background-like mask"], "raw": None})
            continue
        box = margin(scene, record)
        mask = Image.open(grid / "masks" / (ident + ".png")).convert("L").crop(box)
        crop = record["crop_bbox"]
        view = matched_views(
            scene.crop(box),
            mask,
            load_image(grid / "crops" / (ident + ".png")),
            (crop[0] - box[0], crop[1] - box[1]),
        )["flat"]
        path = out / (ident + ".png")
        view.save(path)
        stamp = hashlib.sha256(path.read_bytes()).hexdigest()
        if stamp not in cache:
            cache[stamp] = []
            for prompt in (SHORT_PROMPT, DETAIL_PROMPT):
                set_prompt(processor, prompt)
                cache[stamp].append(caption(model, processor, load_image(path), device, 80))
        raw, detail = cache[stamp]
        results.append(
            {
                **case,
                "image": path.name,
                "sha256": stamp,
                "raw": raw,
                "warnings": warnings(raw),
                "detail": detail,
                "detail_warnings": warnings(detail),
            }
        )
        print(ident, raw, "/", detail, flush=True)
    (out / "clicks.json").write_text(
        json.dumps(
            dict(
                prompt=SHORT_PROMPT,
                detail_prompt=DETAIL_PROMPT,
                unique_inputs=len(cache),
                results=results,
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


def prepare(root, out):
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((root / "regions/stats.json").read_text())["regions"]
    scene = load_image(root / "generation/image.png")
    cases = []
    for ident in ("009", "010", "011"):
        record = next(r for r in stats if r["id"] == ident)
        context = margin(scene, record)
        cases.append(
            (
                f"region-{ident}",
                root / f"regions/crops/{ident}.png",
                scene.crop(context),
                context,
                record["crop_bbox"],
            )
        )
    for name in ("l2-c1-p0", "l2-c1-p1"):
        path = root / f"stimuli/{name}.png"
        cases.append((f"stimulus-{name}", path, None, None, None))
    manifest = []
    for i, (source_id, path, context, box, crop) in enumerate(cases):
        image = load_image(path)
        variants = {
            "isolated": image,
            "enlarged": image.resize((image.width * 2, image.height * 2), Image.Resampling.BICUBIC),
        }
        if context is not None:
            if image.size != context.size:
                mask = (
                    Image.open(root / ("regions/masks/" + source_id[-3:] + ".png"))
                    .convert("L")
                    .crop(box)
                )
                variants.update(
                    matched_views(context, mask, image, (crop[0] - box[0], crop[1] - box[1]))
                )
            variants["context"] = context
        for variant, pixels in variants.items():
            name = f"{i:02d}-{variant}.png"
            pixels.save(out / name)
            manifest.append(
                {
                    "case": i,
                    "source_id": source_id,
                    "variant": variant,
                    "image": name,
                    "size": list(pixels.size),
                    "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest(),
                }
            )
    return manifest


def requested(label, variant):
    return (
        label == "fragment"
        or (label == "original" and variant == "isolated")
        or (label == "short" and variant != "enlarged")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument(
        "--inspect-inputs",
        action="store_true",
        help="check tokenization and image grids without loading model weights",
    )
    parser.add_argument(
        "--click-check",
        action="store_true",
        help="Apply the short flat query to existing SAM grid masks",
    )
    args = parser.parse_args()
    offline()
    processor = InputProcessor(args.checkpoint)
    if args.click_check:
        if args.inspect_inputs:
            parser.error("Choose only one mode")
        return check_clicks(
            args.source, args.out / "clicks", processor, args.checkpoint, args.device
        )
    manifest = prepare(args.source, args.out)
    inspect_inputs(processor, manifest, args.out)
    if args.inspect_inputs:
        return
    results = []
    model = load_model(args.checkpoint, args.device)
    # Isolated and enlarged images share the same prompt. Context uses the
    # same generic prompt and is a separate, explicitly labeled intervention.
    for prompt_id, prompt in (
        ("original", PROMPT),
        ("fragment", FRAGMENT_PROMPT),
        ("short", SHORT_PROMPT),
    ):
        set_prompt(processor, prompt)
        for item in manifest:
            if not requested(prompt_id, item["variant"]):
                continue
            raw = caption(model, processor, load_image(args.out / item["image"]), args.device, 80)
            results.append({**item, "prompt": prompt_id, "raw": raw, "warnings": warnings(raw)})
            (args.out / "results.json").write_text(
                json.dumps(
                    {
                        "schema": "scene_region_recheck.v1",
                        "prompts": {
                            "original": PROMPT,
                            "fragment": FRAGMENT_PROMPT,
                            "short": SHORT_PROMPT,
                        },
                        "results": results,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n"
            )
            print(f"{item['case']} {item['variant']} {prompt_id}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
