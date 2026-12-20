"""Score saved cutout scene renders against source crops and clean plates."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from qwen_image21_scene_memory_score import (
    MODELS,
    OBJECTS,
    POSITIONS,
    SWORD,
    crop_scene,
    load,
    recognize,
)
from qwen_image21_video_score import edges, mae

BACKGROUNDS = ("slate", "sand")
STAGES = (
    "start",
    "moved",
    "hide_ninja",
    "return_ninja",
    "hide_box",
    "return_box",
    "extra",
    "legacy",
)


def position(stage, obj):
    # Shutters cover the indicated object at its moved position.
    return POSITIONS[
        "moved" if stage == "legacy" or stage.startswith("hide_") else stage
    ][obj]


def load_alpha(path):
    with Image.open(path) as image:
        if image.size != (192, 192) or image.mode != "RGBA":
            raise ValueError(f"Expected 192px RGBA cutout: {path}")
        return np.asarray(image)[..., 3].copy()


def dilate(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype("uint8"), kernel).astype(bool)


def erode(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.erode(
        mask.astype("uint8"), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)


def handle_metrics(ref, out, alpha):
    x, y, r, b = SWORD
    region = np.zeros(alpha.shape, dtype=bool)
    region[y:b, x:r] = True
    region &= erode(alpha >= 128, 2)
    if not region.any():
        raise ValueError("No foreground pixels in handle region")
    a, z = edges(ref) & region, edges(out) & region
    if not a.any():
        raise ValueError("No source edges in foreground handle region")
    precision = float(np.mean(distance_transform_edt(~a)[z] <= 2)) if z.any() else 0.0
    recall = float(np.mean(distance_transform_edt(~z)[a] <= 2)) if z.any() else 0.0
    return {
        "foreground_pixels": int(region.sum()),
        "foreground_rgb_mae": mae(ref[region], out[region]),
        "edge_precision_2px": precision,
        "edge_recall_2px": recall,
        "edge_f1_2px": (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ),
        "source_edges": int(a.sum()),
        "output_edges": int(z.sum()),
    }


def background_metrics(scene, plate, stage, alphas):
    ninja = position(stage, "ninja")
    box = position(stage, "box")
    x, y = (v * 16 for v in ninja)
    bx, by = (v * 16 for v in box)
    ninja_square = np.zeros((512, 512), dtype=bool)
    box_square = np.zeros_like(ninja_square)
    ninja_square[y : y + 192, x : x + 192] = True
    box_square[by : by + 192, bx : bx + 192] = True
    foreground = np.zeros_like(ninja_square)
    foreground[y : y + 192, x : x + 192] = alphas["ninja"] >= 128
    shutter = np.zeros_like(ninja_square)
    if stage.startswith("hide_"):
        cx, cy = (v * 16 for v in position(stage, stage[5:]))
        shutter[cy : cy + 192, cx : cx + 192] = True
    outside = ~(ninja_square | box_square)
    inside_old = ninja_square & ~dilate(foreground, 4) & ~box_square & ~shutter
    boundary = dilate(foreground, 8) & ~foreground & ~box_square & ~shutter
    distant = outside & ~dilate(ninja_square, 8) & ~dilate(box_square, 8) & ~shutter
    masks = {
        "old_ninja_square": inside_old,
        "ninja_boundary": boundary,
        "distant": distant,
    }
    error = np.abs(scene.astype("float32") - plate).mean(axis=2)
    return {
        key: {
            "pixels": int(mask.sum()),
            "rgb_mae": float(error[mask].mean()) if mask.any() else None,
        }
        for key, mask in masks.items()
    }


def comparison(stages):
    """Report deltas for the same pose and retain extra as a separate pose."""

    def summary(stage):
        entry = stages[stage]
        ninja, box = entry["ninja"], entry["box"]
        return {
            "foreground_rgb_mae": ninja["foreground_rgb_mae"],
            "edge_f1_2px": ninja["edge_f1_2px"],
            "source_word_count": box["source_word_count"],
            "heading": box["heading"],
            "background_rgb_mae": {
                k: v["rgb_mae"] for k, v in entry["background"].items()
            },
        }

    legacy, moved, extra = (summary(s) for s in ("legacy", "moved", "extra"))
    delta = {
        k: moved[k] - legacy[k]
        for k in ("foreground_rgb_mae", "edge_f1_2px", "source_word_count")
    }
    delta["background_rgb_mae"] = {
        k: (
            moved["background_rgb_mae"][k] - v
            if v is not None and moved["background_rgb_mae"][k] is not None
            else None
        )
        for k, v in legacy["background_rgb_mae"].items()
    }
    return {
        "legacy": legacy,
        "moved": moved,
        "extra": extra,
        "moved_minus_legacy": delta,
    }


def evaluate(root, binary):
    source = {obj: load(root / "source" / f"{obj}.png", 192) for obj in OBJECTS}
    records = []
    result = {
        "notes": {
            "foreground": "Handle ROI intersected with source alpha >=128 eroded by 2 px. Edge precision and recall use Canny within this region with 2 px tolerance.",
            "background": "RGB MAE against native clean plate. Old ninja square excludes alpha dilated 4 px and box. Boundary is the exterior 8 px ninja silhouette band excluding box. Distant excludes both squares and their 8 px bands. All regions exclude shutters.",
            "ocr": "Distinct eligible words also recognized in the source box. The heading requires top-quarter OCR.",
            "visibility": "Covered objects are excluded from foreground and OCR measurements. Alpha is a supplied cutout estimate.",
        },
        "models": {},
    }
    for model in MODELS:
        alphas = {
            obj: load_alpha(root / "bank" / model / f"{obj}-cutout.png")
            for obj in OBJECTS
        }
        model_result = result["models"][model] = {}
        for bg in BACKGROUNDS:
            plate = load(root / "bank" / model / f"{bg}.png", 512)
            bg_result = model_result[bg] = {}
            for stage in STAGES:
                scene = load(root / "proof" / model / bg / f"{stage}.png", 512)
                entry = bg_result[stage] = {
                    "background": background_metrics(scene, plate, stage, alphas)
                }
                for obj in OBJECTS:
                    if stage == f"hide_{obj}":
                        entry[obj] = {"covered": True}
                        continue
                    crop = crop_scene(scene, position(stage, obj))
                    if obj == "ninja":
                        entry[obj] = {
                            "covered": False,
                            **handle_metrics(source[obj], crop, alphas[obj]),
                        }
                    else:
                        entry[obj] = {"covered": False}
                        records.append((entry[obj], crop))
    readings = recognize(binary, [source["box"]] + [crop for _, crop in records])
    result["source_box_ocr"] = readings[0]
    for (entry, _), reading in zip(records, readings[1:]):
        hits = sorted(set(reading["words"]) & set(readings[0]["words"]))
        entry.update(
            heading=reading["heading"],
            words=reading["words"],
            source_word_hits=hits,
            source_word_count=len(hits),
        )
    for model in MODELS:
        result.setdefault("comparisons", {})[model] = {
            bg: comparison(result["models"][model][bg]) for bg in BACKGROUNDS
        }
    return result


def gallery(scores):
    def link(path):
        return quote(path.as_posix(), safe="/")

    def card(path, title, pos=None, detail=""):
        url = link(path)
        if pos is None:
            image = f'<img class="native" src="{url}" alt="{title}">'
        else:
            x, y = (v * 16 for v in pos)
            image = (
                f'<span class="crop"><img src="{url}" alt="{title}" '
                f'style="left:{-100 * x / 192:.5f}%;top:{-100 * y / 192:.5f}%"></span>'
            )
        return f'<article><h3>{title}</h3><a href="{url}">{image}</a><p>{detail}</p></article>'

    sections = []
    for model in MODELS:
        for bg in BACKGROUNDS:
            stages = scores["models"][model][bg]
            summary_rows = []
            for stage in ("legacy", "moved", "extra"):
                item = scores["comparisons"][model][bg][stage]
                background = item["background_rgb_mae"]
                values = [
                    f"{item['foreground_rgb_mae']:.2f}",
                    f"{item['edge_f1_2px']:.3f}",
                    str(item["source_word_count"]),
                    "Yes" if item["heading"] else "No",
                    *(
                        f"{v:.2f}" if v is not None else "—"
                        for v in background.values()
                    ),
                ]
                summary_rows.append(
                    f"<tr><th>{stage.title()}</th>{''.join(f'<td>{v}</td>' for v in values)}</tr>"
                )
            table = (
                '<div class="scroll"><table><thead><tr><th>Pose</th><th>Handle MAE</th><th>Edge F1</th>'
                "<th>Words</th><th>Heading</th><th>Old square MAE</th>"
                "<th>Boundary MAE</th><th>Distant MAE</th></tr></thead><tbody>"
                + "".join(summary_rows)
                + "</tbody></table></div>"
            )
            rows = []
            for obj, label in (("ninja", "Sword handle"), ("box", "Drug Facts")):
                cards = [card(Path("source") / f"{obj}.png", "Source crop")]
                for stage, title in (
                    ("legacy", "Legacy rectangle"),
                    ("moved", "Transferred"),
                    (f"hide_{obj}", "Covered"),
                    (f"return_{obj}", "Revealed"),
                    ("extra", "Additional position"),
                ):
                    m = stages[stage][obj]
                    if m["covered"]:
                        detail = "Fully covered"
                    elif obj == "ninja":
                        detail = (
                            f"Edge F1 {m['edge_f1_2px']:.3f} · precision {m['edge_precision_2px']:.3f} "
                            f"· recall {m['edge_recall_2px']:.3f} · RGB MAE {m['foreground_rgb_mae']:.2f}"
                        )
                    else:
                        detail = f"Heading {'read' if m['heading'] else 'missed'} · {m['source_word_count']} source words"
                    path = Path("proof") / model / bg / f"{stage}.png"
                    cards.append(card(path, title, position(stage, obj), detail))
                rows.append(f'<h3>{label}</h3><div class="grid">{"".join(cards)}</div>')
            scenes = []
            for stage in STAGES:
                metrics = stages[stage]["background"]
                detail = " · ".join(
                    (
                        f"{k.replace('_', ' ')} {v['rgb_mae']:.2f}"
                        if v["rgb_mae"] is not None
                        else f"{k} unavailable"
                    )
                    for k, v in metrics.items()
                )
                scenes.append(
                    card(
                        Path("proof") / model / bg / f"{stage}.png",
                        stage.replace("_", " ").title(),
                        detail=detail,
                    )
                )
            for stage, title in (
                ("partial_overlap", "Ninja in front"),
                ("box_in_front", "Box covers ninja"),
            ):
                scenes.append(card(Path("proof") / model / bg / f"{stage}.png", title))
            sections.append(
                f"<section><h2>{model.title()} / {bg.title()}</h2>{table}{''.join(rows)}"
                f'<h3>Full rendered scenes</h3><div class="scenes">{"".join(scenes)}</div></section>'
            )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Cutout scene comparison</title>
<style>
body{font:15px system-ui,sans-serif;background:#f3f2ec;color:#202c24;margin:auto;max-width:1500px;padding:clamp(12px,3vw,40px)}
h1,h2{font-family:Georgia,serif}h1{font-size:40px}section{border-top:1px solid #c9cdc3;margin:32px 0}
.grid,.scenes{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin-bottom:22px}
.scenes{grid-template-columns:repeat(4,minmax(0,1fr))}
article{background:#fffef8;border:1px solid #d8d9cf;border-radius:10px;padding:10px;min-width:0}
h3{font-size:15px;margin:0 0 8px}p{line-height:1.45}article p{font-size:13px;color:#4b5849}
.native,.crop{display:block;width:100%;aspect-ratio:1;object-fit:contain}
.crop{position:relative;overflow:hidden}.crop img{position:absolute;width:266.666667%;max-width:none;height:auto}
.scroll{overflow-x:auto}table{border-collapse:collapse;margin:12px 0 24px;font-size:13px}th,td{padding:6px 10px;border-bottom:1px solid #d8d9cf;text-align:left}
@media(max-width:1050px){.grid,.scenes{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><h1>Cutout scene comparison</h1>
<p>Source crops, legacy rectangular context and transferred cutouts. Open any tile for its original PNG.
The covered and revealed views show the indicated object at the moved position.</p>
<p>Handle metrics use an eroded foreground mask. Scene captions show clean-plate RGB MAE for the old ninja square,
its boundary and distant background. OCR and edges are partial measurements.</p>
<p><a href="cutout-score.json">Measurements</a> · <a href="proof/verified.json">Layer visibility, seam checks and timings</a></p>
"""
        + "".join(sections)
        + "</html>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ocr", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    scores = evaluate(root, args.ocr.resolve())
    (root / "cutout-score.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )
    (root / "comparison.html").write_text(gallery(scores))
    print(root / "cutout-score.json")
    print(root / "comparison.html")


if __name__ == "__main__":
    main()
