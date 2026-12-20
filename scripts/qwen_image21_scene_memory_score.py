"""Compare native scene outputs with source crops and solo decodes offline."""

import argparse
import html
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from qwen_image21_video_score import edge_match, edges, mae, read_text

MODELS = ("qwen", "ideogram")
OBJECTS = ("ninja", "box")
# Native 192 px crops; scene positions are in 16 px tokens.
POSITIONS = {"start": {"ninja": (2, 4), "box": (18, 15)}}
MOVED = {"ninja": (17, 3), "box": (3, 16)}
POSITIONS.update({k: MOVED for k in ("moved", "return_ninja", "return_box")})
POSITIONS.update(
    {
        "hide_ninja": {"ninja": (17, 3), "box": (17, 3)},
        "hide_box": {"ninja": (3, 16), "box": (3, 16)},
    }
)
POSITIONS["extra"] = {"ninja": (14, 17), "box": (1, 2)}
SWORD = (30, 19, 82, 97)  # Back-view sword handle in ninja22_072.


def load(path, size):
    with Image.open(path) as image:
        if image.size != (size, size):
            raise ValueError(f"Unexpected dimensions: {path}: {image.size}")
        return np.asarray(image.convert("RGB")).copy()


def crop_scene(image, position):
    x, y = (v * 16 for v in position)
    if x < 0 or y < 0 or x + 192 > 512 or y + 192 > 512:
        raise ValueError(f"Crop outside scene: {position}")
    return image[y : y + 192, x : x + 192].copy()


def recognize(binary, images):
    """Use the existing OCR executable on exact, unscaled RGB crops."""
    with tempfile.TemporaryDirectory(prefix="scene-ocr-") as tmp:
        paths = []
        for i, image in enumerate(images):
            path = Path(tmp) / f"{i:05d}.png"
            Image.fromarray(image).save(path)
            paths.append(path)
        proc = subprocess.run(
            [str(binary), *map(str, paths)], check=True, capture_output=True, text=True
        )
        rows = json.loads(proc.stdout)
        if [r["name"] for r in rows] != [p.name for p in paths]:
            raise ValueError("OCR source mismatch")
        return [read_text(r["lines"]) for r in rows]


def measure(obj, ref, image):
    result = {"rgb_mae": mae(ref, image)}
    if obj == "ninja":
        result["sword_edge_f1_2px"] = edge_match(edges(ref), edges(image), SWORD)
        x, y, r, b = SWORD
        result["sword_rgb_mae"] = mae(ref[y:b, x:r], image[y:b, x:r])
    return result


def evaluate(root, binary):
    source = {obj: load(root / "source" / f"{obj}.png", 192) for obj in OBJECTS}
    records = []
    backgrounds = {}
    for model in MODELS:
        solo = {obj: load(root / "bank" / model / f"{obj}.png", 192) for obj in OBJECTS}
        for obj in OBJECTS:
            records.append((model, "solo", obj, solo[obj], None, False))
        backgrounds[model] = {}
        for mode in ("proof", "raw"):
            for stage, positions in POSITIONS.items():
                scene = load(root / mode / model / f"{stage}.png", 512)
                label = stage if mode == "proof" else "raw_" + stage
                unowned = np.ones((512, 512), dtype=bool)
                for obj, position in positions.items():
                    covered = stage == f"hide_{obj}"
                    records.append(
                        (
                            model,
                            label,
                            obj,
                            crop_scene(scene, position),
                            position,
                            covered,
                        )
                    )
                    x, y = (v * 16 for v in position)
                    unowned[y : y + 192, x : x + 192] = False
                error = abs(scene[unowned].astype(float) - [220, 218, 211]).mean(
                    axis=-1
                )
                backgrounds[model][label] = dict(
                    mae=float(error.mean()), over_45=int((error > 45).sum())
                )
    boxes = [source["box"]] + [r[3] for r in records if r[2] == "box"]
    texts = iter(recognize(binary, boxes))
    source_text = next(texts)
    result = {
        "notes": {
            "measurement": "RGB MAE on 0–255 scale, sword edge F1 at 2 px tolerance.",
            "ocr": "Distinct dictionary words also present in source; heading requires top-quarter OCR.",
            "covered": "Fully occluded target crop measures resemblance only; exclude from recovery claims.",
            "solo_comparison": "MAE to the same model's solo decode at the corresponding pose.",
        },
        "models": {},
    }
    for model, stage, obj, image, position, covered in records:
        metrics = measure(obj, source[obj], image)
        if obj == "box":
            reading = next(texts)
            hits = sorted(set(reading["words"]) & set(source_text["words"]))
            metrics.update(
                heading=reading["heading"],
                dictionary_words=reading["words"],
                source_word_hits=hits,
                source_word_count=len(hits),
            )
        model_data = result["models"].setdefault(model, {})
        if stage != "solo":
            metrics["solo_rgb_mae"] = mae(solo_for(root, model, obj), image)
        model_data.setdefault(stage, {})[obj] = {
            "covered": covered,
            "position_tokens": position,
            "metrics": metrics,
        }
    result["source_box_ocr"] = source_text
    result["outside_observations"] = backgrounds
    return result


def solo_for(root, model, obj):
    return load(root / "bank" / model / f"{obj}.png", 192)


def gallery(scores):
    def url(path):
        return quote(path.as_posix(), safe="/")

    def picture(path, position=None):
        link = url(path)
        if position is None:
            view = f'<img class="native" src="{link}" alt="Native crop">'
        else:
            x, y = (v * 16 for v in position)
            view = (
                f'<span class="crop"><img src="{link}" alt="Scene crop" '
                f'style="left:{-100 * x / 192:.5f}%;top:{-100 * y / 192:.5f}%"></span>'
            )
        return f'<a href="{link}">{view}</a>'

    total = len(scores["source_box_ocr"]["words"])
    sections = []
    for model, name in (("qwen", "Qwen Image 2.1"), ("ideogram", "Ideogram 4.6 Dev")):
        rows = []
        for obj, subject in (("ninja", "Sword handle"), ("box", "Drug Facts")):
            cards = [
                f"<article><h3>Camera crop</h3>{picture(Path('source') / (obj + '.png'))}"
                f"<p>{'IMG_6322 · 072' if obj == 'ninja' else 'IMG_6321 · 044'}</p></article>"
            ]
            for stage, title in (
                ("solo", "Solo VAE"),
                ("raw_moved", "Direct copy"),
                ("moved", "With context"),
                ("hide_" + obj, "Fully covered"),
                ("return_" + obj, "Revealed"),
            ):
                record = scores["models"][model][stage][obj]
                if stage == "solo":
                    path = Path("bank") / model / f"{obj}.png"
                elif stage == "raw_moved":
                    path = Path("raw") / model / "moved.png"
                else:
                    path = Path("proof") / model / f"{stage}.png"
                m = record["metrics"]
                if record["covered"]:
                    detail = "0 of 144 tokens visible"
                else:
                    if obj == "ninja":
                        detail = f"Edge F1 {m['sword_edge_f1_2px']:.3f} · ROI MAE {m['sword_rgb_mae']:.2f}"
                    else:
                        detail = f"{'Heading read' if m['heading'] else 'Heading missed'} · {m['source_word_count']}/{total} words"
                cards.append(
                    f"<article><h3>{title}</h3>{picture(path, record['position_tokens'])}"
                    f"<p>{html.escape(detail)}</p></article>"
                )
            rows.append(f'<h3>{subject}</h3><div class="grid">{"".join(cards)}</div>')
        scenes = []
        for mode, stage, title in (
            ("proof", "start", "Start"),
            ("raw", "moved", "Direct copy"),
            ("proof", "moved", "Moved with context"),
            ("proof", "extra", "Additional position"),
        ):
            link = url(Path(mode) / model / f"{stage}.png")
            scenes.append(
                f'<article><h3>{title}</h3><a href="{link}"><img class="native" src="{link}" alt="{title}"></a></article>'
            )
        sections.append(
            f"<section><h2>{name}</h2>{''.join(rows)}<h3>Full native decodes</h3>"
            f'<div class="grid wide">{"".join(scenes)}</div></section>'
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene Lab · Object memory</title><style>
body{font:15px system-ui,sans-serif;margin:0 auto;padding:clamp(12px,3vw,42px);max-width:1440px;color:#202c24;background:#f3f2ec}
h1,h2{font-family:Georgia,serif;letter-spacing:-.03em}h1{font-size:42px;margin:12px 0}h2{font-size:32px}
.grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin-bottom:24px}
.wide{grid-template-columns:repeat(4,minmax(0,1fr))}
article{background:#fffef8;border:1px solid #d8d9cf;border-radius:12px;padding:10px;min-width:0}
h3{font-size:15px;margin:0 0 10px}p{margin:8px 0;max-width:88ch;line-height:1.45;color:#4b5849}
article p{font-size:13px}.native,.crop{display:block;width:100%;aspect-ratio:1;object-fit:contain}
.crop{position:relative;overflow:hidden}.crop img{position:absolute;width:266.666667%;max-width:none;height:auto}
a{color:inherit}section{margin:36px 0;border-top:1px solid #c9cdc3}b{font-size:12px;letter-spacing:.12em}
@media(max-width:1100px){.grid{grid-template-columns:repeat(3,minmax(0,1fr))}.wide{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:640px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}h1{font-size:32px}article{padding:6px}}
</style><b>SCENE LAB / TWO VIDEO OBSERVATIONS</b><h1>Object memory through occlusion</h1>
<p>Compare direct token copy with four rings of context. Each tile opens the original PNG.
The last two columns cover one object completely and restore the same pose.</p>
<p>Edge F1 allows two pixels of displacement in the handle region. OCR counts distinct dictionary
words recognized in the original panel. Neither measure certifies every detail.</p>
<p><a href="score.json">Measurements</a> · <a href="proof/verified.json">Timing and hashes</a></p>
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
    (root / "score.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n"
    )
    (root / "comparison.html").write_text(gallery(scores))
    print(root / "score.json")
    print(root / "comparison.html")


if __name__ == "__main__":
    main()
