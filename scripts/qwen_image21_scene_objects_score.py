#!/usr/bin/env python3
"""Replay Scene Lab poses and score native VAE output against matched interventions."""

import argparse
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image

CHANNELS = {"qwen": 64, "ideogram": 128}
CASES = {
    "cast": "Jade shadows Amber",
    "move": "Move Jade down",
    "spin": "Rotate Jade 90°",
    "low": "Lower Jade",
    "light": "Turn the light",
    "split": "Shadow across receivers",
    "full_jade": "Concentric · Jade in front",
    "full_amber": "Concentric · Amber in front",
    "partial_jade": "Offset · Jade in front",
    "partial_amber": "Offset · Amber in front",
}


def post(port, route, payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/scene-lab/{route}",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        return response.read(), float(response.headers["X-Scene-Ms"])


def fetch(root, port):
    rows = json.loads((root / "rows.json").read_text())
    if len(rows) != len(CASES) or {r["key"] for r in rows} != CASES.keys():
        raise ValueError("Expected the ten held-out interventions")
    results = {}
    for codec, channels in CHANNELS.items():
        native, pred = root / "native" / codec, root / "pred" / codec
        for directory in (native, pred):
            directory.mkdir(parents=True, exist_ok=True)
        times, decode, errors = [], [], []
        for replay in (False, True):
            for row in reversed(rows) if replay else rows:
                key = row["key"]
                pose = {k: row[k] for k in ("objects", "azimuth", "elevation")}
                path = native / f"{key}.f32"
                data, ms = post(port, f"latent/{codec}", pose)
                if replay:
                    if path.read_bytes() != data:
                        raise ValueError(f"Replay mismatch for {codec} {key}")
                    continue
                a = np.frombuffer(data, "<f4")
                b = np.fromfile(root / "mlx" / codec / path.name, "<f4")
                if a.shape != (144 * channels,) or a.shape != b.shape:
                    raise ValueError("Wrong latent shape")
                error = float(np.max(np.abs(a - b)))
                if not error <= 1e-4:
                    raise ValueError(f"MLX mismatch for {codec} {key}: {error}")
                errors.append(error)
                times.append(ms)
                path.write_bytes(data)
                png, ms = post(port, f"decode/{codec}", pose)
                (pred / f"{key}.png").write_bytes(png)
                decode.append(ms)
        results[codec] = dict(max_abs=max(errors), latent_ms=times, decode_ms=decode)
        print(codec, results[codec], flush=True)
    (root / "replay.json").write_text(json.dumps(results, indent=2) + "\n")


def read(folder, key):
    with Image.open(folder / f"{key}.png") as image:
        if image.size != (192, 192):
            raise ValueError(f"Wrong dimensions for {key}")
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def interior(mask):
    """Exclude one pixel around the selected footprint."""
    padded = np.pad(mask, 1)
    return np.logical_and.reduce([
        padded[y:y + 192, x:x + 192] for y in range(3) for x in range(3)
    ])


def measure(root, codec):
    masks = {k: read(root / "masks", k) for k in CASES}
    pred = {k: read(root / "pred" / codec, k) for k in CASES}
    ref = {k: read(root / "round" / codec, k) for k in CASES}
    results = {}

    def compare(name, a, b, region, direction=1):
        if not region.any():
            raise ValueError(f"No evidence in {name}")
        def delta(images):
            return direction * (images[b][region] - images[a][region]).mean(axis=1)
        actual, target = delta(pred), delta(ref)
        results[name] = {
            "pixels": int(region.sum()),
            "mean_delta": float(actual.mean()), "reference_delta": float(target.mean()),
            "positive_fraction": float((actual > 0).mean()),
            "mae": float(np.abs(pred[b][region] - ref[b][region]).mean()),
            "stale_mae": float(np.abs(pred[a][region] - ref[b][region]).mean()),
        }

    # The mask carries visible owner, attenuation due to movable shapes and slab ID.
    # All regions are selected from geometry before looking at either prediction.
    a = masks["cast"]
    for key in ("move", "spin", "light", "low"):
        b = masks[key]
        diff = a[..., 1] - b[..., 1]
        for owner, name in ((0, "slab"), (2, "amber")):
            common = (a[..., 0] == owner) & (b[..., 0] == owner)
            if owner == 0:
                common &= a[..., 2] == 1
            for sign, label in ((1, "uncover"), (-1, "darken")):
                region = interior(common & (diff * sign >= 160))
                if region.sum() >= 16:
                    compare(f"{key}_{name}_{label}", "cast", key, region, sign)
    # Rotating a penumbra changes many pixels by less than the strong
    # footprint threshold. Count both lobes using the signed change in
    # occluded rays as a weight. Exclude object and slab boundaries only.
    b = masks["spin"]
    common = interior((a[..., 0] == 0) & (b[..., 0] == 0) & (a[..., 2] == 1))
    weight = (a[..., 1] - b[..., 1])[common] / 255
    if not np.any(weight > 0) or not np.any(weight < 0):
        raise ValueError("Missing rotation shadow lobes")
    for label, images in (("pred", pred), ("ref", ref)):
        delta = (images["spin"] - images["cast"])[common].mean(axis=1)
        results[f"spin_shadow_{label}"] = float(np.average(weight * delta > 0, weights=np.abs(weight)))
    compare("spin_silhouette", "cast", "spin",
            (a[..., 0] == 1) ^ (masks["spin"][..., 0] == 1))
    for kind in ("full", "partial"):
        old, new = f"{kind}_jade", f"{kind}_amber"
        change = (masks[old][..., 0] == 1) & (masks[new][..., 0] == 2)
        region = interior(change)
        compare(kind, old, new, region)
        for key, color in ((old, "jade"), (new, "amber")):
            sign = 1 if color == "amber" else -1
            for label, images in (("pred", pred), ("ref", ref)):
                rgb = images[key][region]
                results[kind][f"{label}_{color}"] = float((sign * (rgb[:, 0] - rgb[:, 2]) > 0).mean())

    # A no-op on the distant third object is also a counterexample to global drift.
    violet = interior((a[..., 0] == 3) & (masks["move"][..., 0] == 3))
    results["move_violet_mae"] = float(np.abs(pred["cast"][violet] - pred["move"][violet]).mean())
    for name, slab in (("slab", 1), ("table", 0)):
        # Measure a soft overlap on the whole receiver, including stray dark pixels.
        mask = masks["split"]
        region = interior((mask[..., 0] == 0) & (mask[..., 2] == slab))
        target = mask[..., 1][region] / 255
        if target.sum() < 20:
            raise ValueError(f"Insufficient shadow on {name}")
        clear = read(root / "round" / codec, "split_clear")[region].mean(axis=1)
        result = {}
        for label, images in (("pred", pred), ("ref", ref)):
            intensity = images["split"][region].mean(axis=1)
            opacity = np.clip((clear - intensity) / (0.61 * np.maximum(clear, 1)), 0, 1)
            result[label] = float(np.minimum(target, opacity).sum() / np.maximum(target, opacity).sum())
        results[f"split_{name}_iou"] = result
    return results


def check_response(metrics):
    if metrics["spin_shadow_pred"] <= 0.5:
        raise ValueError("Shadow did not follow rotation")
    for name in ("move_amber_uncover", "move_slab_uncover", "move_slab_darken",
                 "spin_silhouette", "full", "partial"):
        entry = metrics[name]
        if not entry["mae"] < entry["stale_mae"]:
            raise ValueError(f"No improvement over retaining the previous pose in {name}")
        if name.startswith("move_") and not entry["positive_fraction"] > 0.5:
            raise ValueError(f"Missing shadow response in {name}")


def gallery(root):
    columns = [
        ("Geometry", "frames"), ("Qwen · projected", "pred/qwen"),
        ("Ideogram · projected", "pred/ideogram"),
        ("Qwen · control", "round/qwen"), ("Ideogram · control", "round/ideogram"),
    ]
    lines = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene Lab · visibility and shadow probes</title>
<style>
body{background:#f6f5ed;color:#24372c;font:16px/1.5 system-ui;margin:3vw auto;padding:0 18px;max-width:1180px}
h1{font:normal 44px Georgia;margin:0}p{max-width:800px}a{color:inherit}
main{overflow:auto}table{width:100%;border-spacing:5px}th{font-size:14px;text-align:left}
td,th{padding:4px}td img{width:100%;min-width:148px;display:block;border-radius:6px}
thead th{background:#e7e9de;padding:8px}tbody th{max-width:130px}tr:nth-child(even){background:#eeeee6}
</style><h1>Scene Lab</h1>
<p>Ten controlled poses at 192 × 192. Each projection goes directly from scene features
to a latent and then through the native decoder. Each control encodes and decodes the
geometry image with the same VAE. Open any image to inspect its original PNG.</p>
<p>Compare Amber in the first two rows. Only Jade moves. Look for darkening on the
lower slab, color drift on Violet and remnants of the hidden surface after a depth change.
<a href="scores.json">Measurements</a></p><main><table><thead><tr><th>Intervention</th>"""]
    lines.extend(f"<th>{title}</th>" for title, _ in columns)
    lines.append("</tr></thead><tbody>")
    for key, label in CASES.items():
        lines.append(f"<tr><th>{label}</th>")
        for title, folder in columns:
            src = f"{folder}/{key}.png"
            lines.append(f'<td><a href="{src}"><img src="{src}" alt="{title} — {label}"></a></td>')
        lines.append("</tr>")
    lines.append("</tbody></table></main></html>")
    (root / "index.html").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, help="Refresh exports and decodes from local Studio")
    args = parser.parse_args()
    if args.port is not None:
        fetch(args.root, args.port)
    scores = {codec: measure(args.root, codec) for codec in CHANNELS}
    (args.root / "scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    gallery(args.root)
    for codec, metrics in scores.items():
        check_response(metrics)
        print(codec, "responded to motion, rotation and both depth swaps")


if __name__ == "__main__":
    main()
