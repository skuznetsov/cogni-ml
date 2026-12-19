#!/usr/bin/env python3
"""Oracle-only token transport diagnostic for aligned marked pendant moves.

No training or editor predictions. Inputs and targets are frozen native latents.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

GRID = 12
CASES = (
    ("data", "t00", "t01"),
    ("data", "t01", "t00"),
    ("fresh", "t12", "t13"),
    ("fresh", "t13", "t12"),
)
VARIANTS = {
    "center": "center",
    "halo1": "halo1",
    "strip5": "strip5",
    "surround": "surround",
    "swap": "strip5",
    "swap_center": "center",
    "delta_center": "center",
    "delta_halo1": "halo1",
}


def read_mask(path):
    return np.asarray(Image.open(path).convert("RGB"))[..., 2] > 0


def masks(object_pixels, dy):
    """Destination token masks. Strip spans five full-width token rows."""
    if dy % 16:
        raise ValueError("Only integer token displacements are supported")
    if object_pixels.shape != (192, 192) or not object_pixels.any():
        raise ValueError("Expected a nonempty 192x192 object mask")
    center = object_pixels.reshape(GRID, 16, GRID, 16).any(axis=(1, 3))
    yy = np.nonzero(center)[0]
    mid = (int(yy.min()) + int(yy.max())) // 2
    strip = np.zeros((GRID, GRID), dtype=bool)
    strip[max(0, mid - 2) : min(GRID, mid + 3)] = True
    if (center & ~strip).any():
        raise ValueError("Object exceeds five-row strip")
    halo = ndimage.binary_dilation(center, structure=np.ones((3, 3)))
    return dict(center=center, halo1=halo, strip5=strip, surround=strip & ~center)


def translate(z, dy):
    if dy % 16 or abs(dy) >= 192:
        raise ValueError("Expected an in-range integer token displacement")
    shift = dy // 16
    result = np.zeros_like(z)
    valid = np.zeros((GRID, GRID), dtype=bool)
    for row in range(GRID):
        source_row = row - shift
        if 0 <= source_row < GRID:
            result[row] = z[source_row]
            valid[row] = True
    return result, valid


def paste(source, target, mask, dy):
    moved, valid = translate(source, dy)
    if (mask & ~valid).any():
        raise ValueError("Paste would read outside source")
    out = target.copy()
    out[mask] = moved[mask]
    return out


def load_z(path, channels):
    z = np.fromfile(path, dtype="<f4")
    if z.size != GRID * GRID * channels or not np.isfinite(z).all():
        raise ValueError(f"Invalid latent: {path}")
    return z.reshape(GRID, GRID, channels)


def contrast_metrics(source_delta, target_delta, mask):
    """Compare a transported paired color difference with its target."""
    x, y = source_delta[mask].ravel(), target_delta[mask].ravel()
    xx, yy = float(x @ x), float(y @ y)
    if xx == 0 or yy == 0:
        return dict(cosine=None, gain=None, relative_error=None)
    return dict(
        cosine=float(x @ y / np.sqrt(xx * yy)),
        gain=float(x @ y / yy),
        relative_error=float(np.linalg.norm(x - y) / np.sqrt(yy)),
    )


def prepare(root, out, codec):
    channels = {"qwen": 64, "ideogram": 128}[codec]
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    contrasts = []
    for series, key, partner in CASES:
        folder = root / series
        row = next(r for r in json.loads((folder / "rows.json").read_text()) if r["key"] == key)
        if row["dx"] != 0 or row["dy"] != 80:
            raise ValueError("Unexpected motion")
        zdir = folder / "z" / codec
        target = load_z(zdir / f"{key}_b.f32", channels)
        source = load_z(zdir / f"{key}_a.f32", channels)
        alternate = load_z(zdir / f"{partner}_a.f32", channels)
        region = masks(read_mask(folder / "masks" / f"{key}_b.png"), row["dy"])
        source_delta = translate(source - alternate, row["dy"])[0]
        target_delta = target - load_z(zdir / f"{partner}_b.f32", channels)
        for variant, mask in region.items():
            contrasts.append(
                dict(key=key, region=variant, **contrast_metrics(source_delta, target_delta, mask))
            )
        for variant, support in VARIANTS.items():
            mask = region[support]
            is_swap = variant.startswith(("swap", "delta"))
            if variant.startswith("delta"):
                # Changing color only. The matching destination geometry is
                # supplied, and the alternate target is used for scoring only.
                candidate = target.copy()
                candidate[mask] -= source_delta[mask]
            else:
                candidate = paste(alternate if is_swap else source, target, mask, row["dy"])
            name = f"{key}_{variant}"
            candidate.astype("<f4").tofile(out / f"{name}.f32")
            reference = partner if is_swap else key
            ref = load_z(zdir / f"{reference}_b.f32", channels)
            delta = candidate - ref
            manifest.append(
                dict(
                    name=name,
                    series=series,
                    key=key,
                    reference=reference,
                    tokens=int(mask.sum()),
                    latent_rmse=float(np.sqrt(np.mean(delta**2))),
                    inside_rmse=float(np.sqrt(np.mean(delta[mask] ** 2))),
                    outside_rmse=float(np.sqrt(np.mean(delta[~mask] ** 2))),
                )
            )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "contrasts.json").write_text(json.dumps(contrasts, indent=2))


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255


def score(root, out, codec):
    records = json.loads((out / "manifest.json").read_text())
    for record in records:
        folder = root / record["series"]
        key, ref = record["key"], record["reference"]
        candidate = read_rgb(out / "png" / (record["name"] + ".png"))
        target = read_rgb(folder / "png" / codec / f"{ref}_b.png")
        marks = read_rgb(folder / "masks" / f"{ref}_marks.png").max(axis=2) > 0.5
        obj = read_mask(folder / "masks" / f"{ref}_b.png")
        outside = ~ndimage.binary_dilation(obj, iterations=4)
        error = np.abs(candidate - target).mean(axis=2)
        record.update(
            frame_mae=float(error.mean()),
            mark_mae=float(error[marks].mean()),
            outside_mae=float(error[outside].mean()),
        )
        if record["reference"] != key:
            original = read_rgb(folder / "png" / codec / f"{key}_b.png")
            record["original_mark_mae"] = float(np.abs(candidate - original).mean(axis=2)[marks].mean())
    (out / "scores.json").write_text(json.dumps(records, indent=2))
    return records


def score_bases(root, out, codec):
    """Compare two unmarked bases and two transfer supports on aligned moves."""
    from qwen_image21_marked_score import engraving_gain, score as marked_score
    from qwen_image21_phase_score import score as phase_score

    results = {}
    for series in ("data", "fresh"):
        folder = root / series
        for row in json.loads((folder / "rows.json").read_text()):
            if row["group"] != "aligned":
                continue
            key = row["key"]
            png = folder / "png" / codec
            a, b, clear = [read_rgb(png / f"{key}_{s}.png") for s in ("a", "b", "clear")]
            raw = read_rgb(folder / "oracle" / f"{key}_b.png")
            fields = [
                read_rgb(folder / "masks" / f"{key}_{s}.png") for s in ("a", "b", "marks", "fixed")
            ]
            results[key] = {}
            for method in (
                "b",
                "context",
                "residual",
                "predicted_full",
                "blank_gated",
                "blank_face",
                "blank_halo",
                "blank_full",
            ):
                loc = png if method in ("b", "context", "residual") else out / "png" / codec
                im = read_rgb(loc / f"{key}_{method}.png")
                metrics = marked_score(a, b, clear, im, *fields)
                metrics["engraving_gain"] = engraving_gain(im, raw, row["b"])
                strict = phase_score(b, raw, im, fields[1], fields[2], row["b"], row["dx"], row["dy"])
                metrics["phase_passes"] = strict["passes"]
                metrics["engraving_mae"] = strict["engraving_mae"]
                results[key][method] = metrics
    if len(results) != 14:
        raise ValueError("Expected all 14 aligned cases")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score", "bases"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("codec", choices=("qwen", "ideogram"))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.out, args.codec)
    else:
        evaluate = score_bases if args.mode == "bases" else score
        print(json.dumps(evaluate(args.root, args.out, args.codec), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
