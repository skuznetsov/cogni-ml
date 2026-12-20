"""Evaluate native affine scene renders against independently sampled native layers."""

import argparse
import html
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter, distance_transform_edt

from qwen_image21_scene_cutout_score import dilate, erode, load_alpha
from qwen_image21_scene_memory_score import MODELS, OBJECTS, SWORD, load, recognize
from qwen_image21_video_score import edges, mae

SIZE = 192
SCENE = 512


def grid(size):
    y, x = np.indices((size, size), dtype=np.float64)
    return x + 0.5, y + 0.5


def parameters(pose):
    x, y = float(pose["x"]) * 16 + 96, float(pose["y"]) * 16 + 96
    angle, scale = float(pose.get("angle", 0)), float(pose.get("scale", 1))
    if not np.isfinite([x, y, angle, scale]).all() or not 0.5 <= scale <= 1.5:
        raise ValueError(f"Invalid affine pose: {pose}")
    return x, y, np.deg2rad(angle), scale


def to_local(x, y, pose):
    cx, cy, a, scale = parameters(pose)
    dx, dy = (x - cx) / scale, (y - cy) / scale
    c, s = np.cos(a), np.sin(a)
    return c * dx + s * dy + 96, -s * dx + c * dy + 96


def to_scene(x, y, pose):
    cx, cy, a, scale = parameters(pose)
    dx, dy = (x - 96) * scale, (y - 96) * scale
    c, s = np.cos(a), np.sin(a)
    return cx + c * dx - s * dy, cy + s * dx + c * dy


def sample(image, x, y, mode="nearest"):
    """Bilinear sampling at pixel centers, without OpenCV coordinate quantization."""
    coords = np.stack((y - 0.5, x - 0.5))
    if image.ndim == 2:
        return map_coordinates(image.astype(float), coords, order=1, mode=mode, cval=0)
    return np.stack(
        [
            map_coordinates(
                image[..., i].astype(float), coords, order=1, mode=mode, cval=0
            )
            for i in range(image.shape[2])
        ],
        axis=-1,
    )


def warp_layer(layer, alpha, pose):
    x, y = to_local(*grid(SCENE), pose)
    # Transparent padding includes partial coverage at the crop boundary.
    opacity = sample(alpha / 255.0, x, y, "grid-constant")
    rgb = sample(layer, x, y)
    return rgb, opacity, x, y


def register(scene, pose):
    return sample(scene, *to_scene(*grid(SIZE), pose))


def as_rgb(image):
    return np.rint(image).clip(0, 255).astype(np.uint8)


def edge_stats(ref, out, region):
    a, z = edges(as_rgb(ref)) & region, edges(as_rgb(out)) & region
    precision = (
        float((distance_transform_edt(~a)[z] <= 2).mean())
        if z.any() and a.any()
        else 0.0
    )
    recall = (
        float((distance_transform_edt(~z)[a] <= 2).mean())
        if z.any() and a.any()
        else 0.0
    )
    return dict(
        reference_edges=int(a.sum()),
        output_edges=int(z.sum()),
        precision_2px=precision,
        recall_2px=recall,
        f1_2px=2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
    )


def measure(scene, plate, layers, alphas, poses):
    warped = {obj: warp_layer(layers[obj], alphas[obj], poses[obj]) for obj in OBJECTS}
    masks = {obj: warped[obj][1] >= 0.5 for obj in OBJECTS}
    if (masks["ninja"] & masks["box"]).any():
        raise ValueError("Overlapping objects require a separate occlusion evaluation")
    hard_exterior = ~(dilate(masks["ninja"], 2) | dilate(masks["box"], 2))
    support = (warped["ninja"][1] > 0) | (warped["box"][1] > 0)
    background = ~maximum_filter(support, size=3)
    if not background.any():
        raise ValueError("No background pixels")
    delta = np.abs(scene.astype(np.int16) - plate.astype(np.int16))[background]
    result = {
        "background": dict(
            pixels=int(background.sum()),
            rgb_mae=float(delta.mean()),
            hard_mask_mismatches=int(
                np.count_nonzero(hard_exterior & (scene != plate).any(axis=-1))
            ),
            mismatched_pixels=int((delta.max(axis=1) > 0).sum()),
            max_channel_error=int(delta.max()),
        )
    }
    for obj in OBJECTS:
        rgb, opacity, x, y = warped[obj]
        interior = erode(opacity >= 0.999, 4)
        if not interior.any():
            raise ValueError(f"No eroded interior for {obj}")
        entry = dict(
            interior_pixels=int(interior.sum()),
            interior_rgb_mae=mae(rgb[interior], scene[interior]),
        )
        if obj == "ninja":
            left, top, right, bottom = SWORD
            region = interior & (x >= left) & (x < right) & (y >= top) & (y < bottom)
            if not region.any():
                raise ValueError("No transformed handle pixels")
            entry["handle"] = dict(
                pixels=int(region.sum()),
                rgb_mae=mae(rgb[region], scene[region]),
                **edge_stats(rgb, scene, region),
            )
        result[obj] = entry
    # Forward and inverse resampling of the native box is the orientation control.
    rgb, opacity, _, _ = warped["box"]
    control = rgb * opacity[..., None] + plate * (1 - opacity[..., None])
    registered = register(scene, poses["box"])
    result["box"]["registered_mae"] = mae(
        registered[5:-5, 5:-5], layers["box"][5:-5, 5:-5]
    )
    return result, as_rgb(registered), as_rgb(register(control, poses["box"]))


def evaluate(root, binary):
    poses = json.loads((root / "poses.json").read_text())
    source = load(root / "source" / "box.png", SIZE)
    records = []
    result = {
        "notes": {
            "sampling": "Independent bilinear RGB sampling at pixel centers, clockwise degrees about the 192px crop center. Four-pixel erosion avoids layer seams.",
            "background": "RGB outside nonzero bilinear alpha and its 3x3 convolution footprint. Also count changes outside a 50% mask dilated by a 2px ellipse.",
            "handle": "Transformed sword ROI within eroded interior; Canny edge F1 permits 2px tolerance.",
            "ocr": "Inverse-registered box OCR counts distinct source words. Control forward-warps the isolated native box onto the plate and inverse-warps it with the same bilinear sampler.",
            "limitations": "Native layer RGB is the reference, not the original photograph. OCR and edges do not certify fine detail. Resampling, clipping and decoder seams can affect scores. Overlap is excluded.",
        },
        "models": {},
    }
    for model in MODELS:
        plate = load(root / "bank" / model / "slate.png", SCENE)
        layers = {
            obj: load(root / "layers" / model / f"{obj}-cutout.png", SIZE)
            for obj in OBJECTS
        }
        alphas = {
            obj: load_alpha(root / "bank" / model / f"{obj}-cutout.png")
            for obj in OBJECTS
        }
        stages = result["models"][model] = {}
        for stage, pose in poses.items():
            if pose.get("background") != "slate" or pose.get("cover") != "none":
                raise ValueError(f"Unsupported scene: {stage}")
            scene = load(root / "affine" / model / f"{stage}.png", SCENE)
            metrics, registered, control = measure(scene, plate, layers, alphas, pose)
            stages[stage] = metrics
            records.append((metrics["box"], registered, control))
    readings = recognize(
        binary, [source] + [im for _, a, b in records for im in (a, b)]
    )
    result["source_box_ocr"] = readings[0]
    words = set(readings[0]["words"])
    for i, (entry, _, _) in enumerate(records):
        for label, reading in zip(
            ("registered_ocr", "resampling_control_ocr"),
            readings[1 + 2 * i : 3 + 2 * i],
        ):
            hits = sorted(words & set(reading["words"]))
            entry[label] = dict(
                **reading, source_word_hits=hits, source_word_count=len(hits)
            )
    return result


def gallery(scores):
    sections = []
    for model, stages in scores["models"].items():
        cards = []
        for stage, m in stages.items():
            path = quote(f"affine/{model}/{stage}.png", safe="/")
            h = m["ninja"]["handle"]
            box = m["box"]
            title = html.escape(stage)
            cards.append(
                f'<article><h3>{title}</h3><a href="{path}"><img src="{path}" alt="{title}"></a>'
                f"<p>Handle F1 {h['f1_2px']:.3f} · MAE {h['rgb_mae']:.2f}<br>"
                f"Registered box MAE {box['registered_mae']:.2f} · OCR "
                f"{box['registered_ocr']['source_word_count']}/{len(scores['source_box_ocr']['words'])} "
                f"(control {box['resampling_control_ocr']['source_word_count']})<br>"
                f"Beyond seam · {m['background']['mismatched_pixels']} changed</p></article>"
            )
        sections.append(
            f"<section><h2>{html.escape(model)}</h2><div>{''.join(cards)}</div></section>"
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Affine scene comparison</title><style>
body{font:15px system-ui,sans-serif;max-width:1500px;margin:auto;padding:24px;background:#f3f2ec;color:#202c24}
section div{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
article{background:#fffef8;border:1px solid #d8d9cf;border-radius:10px;padding:12px}img{width:100%;display:block}h1,h2{font-family:Georgia,serif}h3{margin:0 0 8px}
</style><h1>Affine scene comparison</h1><p>Open each image for the native PNG. OCR compares inverse-registered text against a resampling control. Metrics describe partial evidence only.</p><p><a href="affine-score.json">Measurements and limitations</a></p>"""
        + "".join(sections)
        + "</html>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ocr", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    scores = evaluate(root, args.ocr.resolve())
    (root / "affine-score.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )
    (root / "comparison.html").write_text(gallery(scores))
    print(root / "affine-score.json")
    print(root / "comparison.html")


if __name__ == "__main__":
    main()
