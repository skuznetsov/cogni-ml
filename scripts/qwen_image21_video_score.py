"""Score the withheld view against model output, direct retrieval and ablations."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import qwen_image21_composition as comp
import qwen_image21_video_data as data
import qwen_image21_video_memory as memory

# Manual target-only diagnostic rectangles: helmet, sword, hand or forearm.
# No scoring coordinates are available to the predictor.
WINDOWS = {
    "hand": [(68, 45, 115, 101), (110, 20, 143, 68), (0, 88, 40, 125)],
    "front": [(65, 49, 116, 99), (96, 14, 132, 59), (99, 124, 150, 172)],
    "left": [(72, 35, 122, 91), (111, 6, 151, 56), (0, 99, 36, 140)],
    "carton": [(70, 17, 125, 80), (21, 86, 52, 135), (135, 77, 180, 115)],
    "back": [(66, 30, 121, 80), (30, 19, 82, 97), (139, 78, 192, 119)],
    "profile": [(80, 28, 135, 86), (143, 9, 175, 84), (23, 102, 82, 137)],
    "return": [(74, 30, 129, 92), (103, 0, 142, 45), (1, 109, 48, 154)],
}
WORDS = set(
    "active ingredient purpose propylene glycol lubricant uses temporary relief burning irritation dryness discomfort exposure wind protectant prevent".split()
)


def read_text(lines):
    words = set()
    heading = False
    for line in lines:
        text = line["text"].lower()
        tokens = re.findall("[a-z]+", text)
        if "".join(tokens) == "drugfacts" and line["box"][1] < 0.24:
            heading = True
        words.update(set(tokens) & WORDS)
    return {"heading": heading, "words": sorted(words)}


def edges(rgb):
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(im, (3, 3), 0.8), 20, 50, L2gradient=True) > 0


def edge_match(ref, out, rect):
    """Contour F1 with two-pixel tolerance. Empty reference regions abstain."""
    x, y, r, b = rect
    a = ref[y:b, x:r]
    z = out[y:b, x:r]
    if not a.any():
        return None
    if not z.any():
        return 0.0
    recall = np.mean(distance_transform_edt(~z)[a] <= 2)
    precision = np.mean(distance_transform_edt(~a)[z] <= 2)
    return float(2 * recall * precision / max(1e-10, precision + recall))


def mae(x, y):
    return float(np.abs(x.astype("f") - y).mean())


def metrics(case, ref, out):
    is_box = case not in WINDOWS
    rects = (
        [(6, 2, 186, 32), (6, 32, 186, 65), (6, 67, 186, 160)]
        if is_box
        else WINDOWS[case]
    )
    a, z = edges(ref), edges(out)
    f1 = [edge_match(a, z, rect) for rect in rects]
    roi = [mae(ref[y:b, x:r], out[y:b, x:r]) for x, y, r, b in rects]
    return dict(
        mae=mae(ref, out),
        roi_mae=float(np.mean(roi)),
        f1=f1,
        edge=float(np.mean([v for v in f1 if v is not None])),
    )


def paths(root, model, case, rows):
    folder = root / model / "png"
    a, b, c = rows
    out = {"raw": root / "crops" / (data.name(c) + ".png")}
    out.update(
        {
            k: folder / (data.name(r) + ".png")
            for k, r in zip(("first", "last", "native"), rows)
        }
    )
    out["copy"] = out["first" if memory.choose_memory(rows) else "last"]
    for key in ["net", "off"] + (["hold"] if case in data.TURNS else []):
        out[key] = folder / f"{case}_{key}.png"
    return out


def recognize(binary, files):
    files = sorted(set(files))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    result = subprocess.run(
        [str(binary), *map(str, files)], check=True, capture_output=True, text=True
    )
    rows = json.loads(result.stdout)
    if [p.name for p in files] != [r["name"] for r in rows]:
        raise ValueError("OCR source mismatch")
    return {p: r["lines"] for p, r in zip(files, rows)}


def score(root, model, binary):
    cases = {k: v for i in data.CLIPS for k, v in data.events(i).items()}
    images = {k: paths(root, model, k, v) for k, v in cases.items()}
    lines = recognize(
        binary,
        [p for k, items in images.items() if k not in WINDOWS for p in items.values()],
    )
    result = {}
    for case, rows in cases.items():
        rgb = {k: comp.png(p)[..., :3].copy() for k, p in images[case].items()}
        measures = {k: metrics(case, rgb["raw"], v) for k, v in rgb.items()}
        if case not in WINDOWS:
            ocr = {k: read_text(lines[p]) for k, p in images[case].items()}
            for k, o in ocr.items():
                o["hits"] = sorted(set(o["words"]) & set(ocr["raw"]["words"]))
                measures[k].update(o)
        result[case] = dict(
            clip=rows[0]["clip"],
            obj=rows[0]["obj"],
            ids=[r["i"] for r in rows],
            base="first" if memory.choose_memory(rows) else "last",
            scores=measures,
            movement=mae(rgb["net"], rgb["copy"]),
        )
        if case in data.TURNS:
            result[case]["angle_effect"] = mae(rgb["net"], rgb["hold"])
    comp.save_json(
        root / model / "ocr.json",
        {str(k.relative_to(root)): v for k, v in lines.items()},
    )
    comp.save_json(root / model / "scores.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("ocr", type=Path)
    args = p.parse_args()
    for model in comp.CHANNELS:
        result = score(args.root, model, args.ocr)
        print(
            model,
            "case: MAE / ROI MAE / edges; heading / small words; movement; yaw effect",
        )
        for k, v in result.items():

            def display(z):
                s = v["scores"][z]
                text = (
                    f" {int(s['heading'])}/{len(s['hits'])}" if "heading" in s else ""
                )
                return f"{z} {s['mae']:.1f}/{s['roi_mae']:.1f}/{s['edge']:.2f}{text}"

            print(
                k,
                *(display(z) for z in ("raw", "native", "copy", "net", "off")),
                round(v["movement"], 2),
                round(v.get("angle_effect", 0), 2),
            )
