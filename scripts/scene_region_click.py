"""Extract independent SAM 3 click masks and anonymous neutral-background crops.

Only the crops directory is intended for a blind reader. The masks and stats
retain source coordinates and should be kept outside the reader's view.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from itertools import combinations

from PIL import Image, ImageChops


def read_clicks(value, width, height):
    if not isinstance(value, list) or not value:
        raise ValueError("clicks must be a nonempty list of [x, y] pairs")
    for point in value:
        if not isinstance(point, list) or len(point) != 2 or any(type(v) is not int for v in point):
            raise ValueError("each click must be an integer [x, y] pair")
        x, y = point
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"click {point} lies outside {width}x{height}")
    return value


def source_rgb(path):
    # Match the native worker's neutral-gray handling of transparent pixels.
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (127, 127, 127, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def read_mask(mask_path, size):
    with Image.open(mask_path) as image:
        if image.size != size or image.mode != "L":
            raise ValueError("worker mask must be source-sized grayscale")
        mask = image.copy()
    histogram = mask.histogram()
    if sum(histogram[1:255]):
        raise ValueError("worker mask must contain only 0 and 255")
    return mask


def write_crop(source, mask_path, crop_path, padding):
    mask = read_mask(mask_path, source.size)
    histogram = mask.histogram()
    bbox = mask.getbbox()
    area = histogram[255]
    if bbox is None:
        return {"bbox": None, "crop_bbox": None, "area_pixels": 0}
    left, top, right, bottom = bbox
    width, height = source.size
    crop_bbox = (
        max(0, left - padding),
        max(0, top - padding),
        min(width, right + padding),
        min(height, bottom + padding),
    )
    crop = Image.composite(
        source.crop(crop_bbox),
        Image.new(
            "RGB", (crop_bbox[2] - crop_bbox[0], crop_bbox[3] - crop_bbox[1]), (127, 127, 127)
        ),
        mask.crop(crop_bbox),
    )
    # A new image has no source PNG metadata or embedded filename.
    clean = Image.new("RGB", crop.size)
    clean.paste(crop)
    clean.save(crop_path, format="PNG")
    return {"bbox": list(bbox), "crop_bbox": list(crop_bbox), "area_pixels": area}


def request_mask(worker, frozen, path, request_id, point):
    x, y = point
    request = {"id": request_id, "image": str(frozen), "output": str(path), "points": [f"+{x},{y}"]}
    worker.stdin.write(json.dumps(request) + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("SAM worker terminated before responding")
    response = json.loads(line)
    if response.get("id") != request_id or not response.get("ok"):
        raise RuntimeError(f"SAM worker failed for request {request_id}")
    return {k: response.get(k) for k in ("hit", "load_us", "encode_us", "decode_us")}


def mask_area(mask):
    return mask.histogram()[255]


def mask_iou(first, second):
    intersection = mask_area(ImageChops.darker(first, second))
    union = mask_area(first) + mask_area(second) - intersection
    return intersection / union if union else 0.0


def choose_parent(child, point, neighbors):
    """Choose the medoid of a unique largest agreeing group of eligible masks."""
    width, height = child.size
    child_area = mask_area(child)
    decision = {
        "child_area": child_area,
        "selected_neighbor": None,
        "reason": "child_not_small",
        "neighbors": [],
        "pair_iou": [],
    }
    if not child_area:
        decision["reason"] = "empty_child"
        return None, decision
    if child_area * 100 >= width * height:
        return None, decision
    eligible = {}
    for index, neighbor_point, mask in neighbors:
        area = mask_area(mask)
        intersection = mask_area(ImageChops.darker(child, mask))
        contains = mask.getpixel(point) != 0
        coverage = intersection / child_area
        accepted = (
            contains
            and coverage >= 0.9
            and area >= 4 * child_area
            and area * 5 <= 3 * width * height
        )
        decision["neighbors"].append(
            {
                "index": index,
                "point": list(neighbor_point),
                "area": area,
                "contains_click": contains,
                "child_coverage": coverage,
                "eligible": accepted,
            }
        )
        if accepted:
            eligible[index] = mask
    similarities = {}
    for a, b in combinations(sorted(eligible), 2):
        value = mask_iou(eligible[a], eligible[b])
        similarities[a, b] = value
        decision["pair_iou"].append({"neighbors": [a, b], "iou": value})

    def similarity(a, b):
        return 1.0 if a == b else similarities[tuple(sorted((a, b)))]

    groups = []
    for size in range(len(eligible), 1, -1):
        groups = [
            group
            for group in combinations(sorted(eligible), size)
            if all(similarity(a, b) >= 0.85 for a, b in combinations(group, 2))
        ]
        if groups:
            break
    if not groups:
        decision["reason"] = "no_agreement"
        return None, decision
    if len(groups) != 1:
        decision["reason"] = "ambiguous_agreement"
        return None, decision
    group = groups[0]
    selected = max(group, key=lambda a: (sum(similarity(a, b) for b in group), -a))
    decision.update(
        reason="parent_selected",
        selected_neighbor=selected,
        selected_area=mask_area(eligible[selected]),
        agreement=list(group),
    )
    return eligible[selected], decision


def query_parent(worker, frozen, root, request_id, child, point):
    width, height = child.size
    area = mask_area(child)
    if not area or area * 100 >= width * height:
        return choose_parent(child, point, [])
    x, y = point
    dx, dy = max(1, round(width * 0.03)), max(1, round(height * 0.03))
    offsets = ((-dx, 0), (dx, 0), (0, -dy), (0, dy))
    neighbors = []
    skipped = []
    for index, (ox, oy) in enumerate(offsets):
        p = (x + ox, y + oy)
        if not (0 <= p[0] < width and 0 <= p[1] < height):
            skipped.append({"index": index, "point": list(p)})
            continue
        path = root / f"neighbor-{index}.png"
        request_mask(worker, frozen, path, f"{request_id}-neighbor-{index}", p)
        neighbors.append((index, p, read_mask(path, child.size)))
        path.unlink()
    selected, decision = choose_parent(child, point, neighbors)
    decision["skipped_outside_frame"] = skipped
    return selected, decision


def grid_points(width, height):
    # De-duplicate centers for images narrower or shorter than eight pixels.
    return list(
        dict.fromkeys(
            ((2 * x + 1) * width // 16, (2 * y + 1) * height // 16)
            for y in range(8)
            for x in range(8)
        )
    )


def mask_bits(mask):
    packed = mask.convert("1", dither=Image.Dither.NONE).tobytes()
    return packed, int.from_bytes(packed, "little")


def background_like(mask):
    return (
        mask.getbbox() == (0, 0, *mask.size) and mask_area(mask) * 5 >= 3 * mask.width * mask.height
    )


def bit_iou(a, b, area_a, area_b):
    intersection = (a & b).bit_count()
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def build_scene_grid(worker, frozen, grid_dir, size):
    grid_dir.mkdir()
    proposals = []
    for index, point in enumerate(grid_points(*size)):
        path = grid_dir / f"{index:03d}.png"
        request_mask(worker, frozen, path, f"grid-{index}", point)
        mask = read_mask(path, size)
        packed, bits = mask_bits(mask)
        proposals.append(
            {
                "index": index,
                "point": point,
                "packed": packed,
                "bits": bits,
                "area": mask_area(mask),
                "background_like": background_like(mask),
                "path": path,
            }
        )
    # Pairwise comparisons are bounded by 64 choose 2 and reused for every child.
    for proposal in proposals:
        proposal["agreeing"] = []
    for a, b in combinations(proposals, 2):
        if bit_iou(a["bits"], b["bits"], a["area"], b["area"]) >= 0.85:
            a["agreeing"].append(b["index"])
            b["agreeing"].append(a["index"])
    return proposals


def choose_scene_parent(child, point, proposals):
    child_area = mask_area(child)
    decision = {
        "child_area": child_area,
        "child_background_like": background_like(child),
        "selected_grid_index": None,
        "reason": "no_agreement",
        "candidates": [],
    }
    if not child_area:
        decision["reason"] = "empty_child"
        return None, decision
    _, child_bits = mask_bits(child)
    width, height = child.size
    stride = (width + 7) // 8
    x, y = point
    eligible = []
    for proposal in proposals:
        area = proposal["area"]
        if proposal["background_like"] or area < 4 * child_area or area * 5 > 3 * width * height:
            continue
        contains = bool(proposal["packed"][y * stride + x // 8] & (128 >> (x % 8)))
        coverage = (proposal["bits"] & child_bits).bit_count() / child_area
        if contains and coverage >= 0.9:
            eligible.append(proposal)
    indices = {p["index"] for p in eligible}
    supported = []
    for proposal in eligible:
        # Two distinct eligible grid masks, including this proposal, must agree.
        agreeing = [i for i in proposal["agreeing"] if i in indices]
        decision["candidates"].append(
            {"index": proposal["index"], "area": proposal["area"], "agreeing": agreeing}
        )
        if agreeing:
            supported.append(proposal)
    if not supported:
        return None, decision
    selected = max(supported, key=lambda p: (p["area"], len(p["agreeing"]), -p["index"]))
    decision.update(
        reason="parent_selected",
        selected_grid_index=selected["index"],
        selected_area=selected["area"],
    )
    return selected["path"], decision


def extract(
    image_path,
    clicks,
    out,
    binary,
    model,
    padding=8,
    precision="fp32",
    parent=False,
    scene_parent=False,
):
    if parent and scene_parent:
        raise ValueError("parent and scene_parent are mutually exclusive")
    if padding < 0:
        raise ValueError("padding must be nonnegative")
    source = source_rgb(image_path)
    clicks = read_clicks(clicks, *source.size)
    out = Path(out).absolute()
    if out.exists():
        raise ValueError("output directory must not already exist")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".region-click-", dir=out.parent) as tmp:
        root = Path(tmp)
        result = root / "result"
        masks = result / "masks"
        crops = result / "crops"
        masks.mkdir(parents=True)
        crops.mkdir()
        if parent or scene_parent:
            (result / "children").mkdir()
        # Freeze decoded pixels at a unique path for the worker's path cache.
        frozen = root / "source.png"
        source.save(frozen, format="PNG")
        records = []
        with tempfile.TemporaryFile(mode="w+") as errors:
            command = [str(binary), "--model", str(model), "--precision", precision, "--worker"]
            with subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
                bufsize=1,
            ) as worker:
                try:
                    proposals = (
                        build_scene_grid(worker, frozen, result / "grid", source.size)
                        if scene_parent
                        else []
                    )
                    for i, (x, y) in enumerate(clicks, 1):
                        name = f"{i:03d}.png"
                        mask_path = masks / name
                        response = request_mask(worker, frozen, mask_path, str(i), (x, y))
                        decision = None
                        if parent:
                            shutil.copyfile(mask_path, result / "children" / name)
                            child = read_mask(mask_path, source.size)
                            selected, decision = query_parent(
                                worker, frozen, root, str(i), child, (x, y)
                            )
                            if selected is not None:
                                selected.save(mask_path, format="PNG")
                        elif scene_parent:
                            shutil.copyfile(mask_path, result / "children" / name)
                            child = read_mask(mask_path, source.size)
                            selected, decision = choose_scene_parent(child, (x, y), proposals)
                            if selected is not None:
                                shutil.copyfile(selected, mask_path)
                        geometry = write_crop(source, mask_path, crops / name, padding)
                        record = {"id": f"{i:03d}", "click": [x, y], **geometry, "worker": response}
                        if parent or scene_parent:
                            record["parent"] = decision
                        if scene_parent:
                            record["background_like"] = background_like(
                                read_mask(mask_path, source.size)
                            )
                        records.append(record)
                finally:
                    worker.stdin.close()
                    worker.wait()
                if worker.returncode:
                    raise RuntimeError(f"SAM worker exited with status {worker.returncode}")
        stats = {
            "source_size": list(source.size),
            "background_rgb": [127, 127, 127],
            "padding_pixels": padding,
            "precision": precision,
            "bbox_convention": "left,top,right,bottom; right and bottom exclusive",
            "regions": records,
        }
        if parent:
            stats["parent_mode"] = True
        if scene_parent:
            stats["scene_parent_mode"] = True
            stats["scene_grid"] = [
                {k: p[k] for k in ("index", "point", "area", "background_like", "agreeing")}
                for p in proposals
            ]
        (result / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        result.rename(out)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--clicks", type=Path, help="JSON list of integer [x,y] pairs")
    parser.add_argument("--point", action="append", help="Independent pixel click x,y; repeatable")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", default=os.environ.get("SAM3_CLICK_BIN"))
    parser.add_argument("--model", default=os.environ.get("SAM3_MODEL_BUNDLE"))
    parser.add_argument("--padding", type=int, default=8)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--parent", action="store_true", help="try agreeing larger neighbor masks for small regions"
    )
    mode.add_argument(
        "--scene-parent",
        action="store_true",
        help="select the largest supported enclosing mask from a scene grid",
    )
    args = parser.parse_args()
    if bool(args.clicks) == bool(args.point):
        parser.error("provide exactly one of --clicks or --point")
    if not args.binary or not args.model:
        parser.error("--binary and --model (or SAM3_CLICK_BIN and SAM3_MODEL_BUNDLE) are required")
    try:
        clicks = (
            json.loads(args.clicks.read_text())
            if args.clicks
            else [[int(v) for v in point.split(",")] for point in args.point]
        )
        stats = extract(
            args.image,
            clicks,
            args.out,
            args.binary,
            args.model,
            args.padding,
            args.precision,
            args.parent,
            args.scene_parent,
        )
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"wrote {len(stats['regions'])} regions to {args.out}")


if __name__ == "__main__":
    main()
