"""Audit first-step FFN transplants and render the saved native outputs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from qwen_image21_scene_wrist_angle import estimate, read_png
from qwen_image21_scene_wrist_student import latent


def transfer(receiver, donor, patched):
    """Signed component along the prompt contrast, and residual donor distance."""
    r, d, p = (x.astype(float).ravel() for x in (receiver, donor, patched))
    axis = d - r
    norm = np.linalg.norm(axis)
    if not norm:
        raise ValueError("No donor contrast")
    return dict(
        projection=float((p - r) @ axis / norm**2),
        distance_ratio=float(np.linalg.norm(p - d) / norm),
    )


def sign_flip(up, hold, down):
    """Extrapolate from hold and one endpoint, without using the opposite target."""
    a, b = (x.astype(float).ravel() - hold.astype(float).ravel() for x in (up, down))
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if not norm_a or not norm_b:
        raise ValueError("A command is identical to hold")
    error = np.linalg.norm(a + b)
    return dict(
        cosine=float(a @ b / (norm_a * norm_b)),
        up_error_vs_hold=float(error / norm_a),
        down_error_vs_hold=float(error / norm_b),
    )


def silhouette(image):
    # The 45-degree crop has a dark toy against a pale desk in this box.
    # A vertical centroid is a direction check, not an angle estimate.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[48:200, 145:220]
    result = {}
    for threshold in (70, 90, 110):
        y = np.nonzero(gray < threshold)[0]
        result[str(threshold)] = float(y.mean() + 48) if y.size else None
    return result


def analyze(root):
    folder = root / "trace" / "result"
    info = json.loads((folder / "trace.json").read_text())
    layers = info["layers"]
    if [e["layer"] for e in layers] != list(range(32)):
        raise ValueError("Expected 32 residuals in execution order")
    ordered = sorted(layers, key=lambda e: e["rms"])
    if info["top"] != [e["layer"] for e in ordered[::-1][:4]] or info["low"] != [
        e["layer"] for e in ordered[:4]
    ]:
        raise ValueError("Layer selection does not match the captured RMS ranking")
    for ext in ("f32", "png"):
        if (folder / f"up-1.{ext}").read_bytes() != (
            folder / f"up-from-up-self.{ext}"
        ).read_bytes():
            raise ValueError("Changed self transplant")
    src = read_png(root / "45" / "source.png")
    info.update(images={}, effects={}, source_y=silhouette(src), linear={})
    for steps in [1, 4]:
        z = [latent(folder / f"{name}-{steps}.f32") for name in ("up", "hold", "down")]
        info["linear"][str(steps)] = dict(
            full=sign_flip(*z), hand_box=sign_flip(*(a[2:11, 7:16] for a in z))
        )
        for name in ("up", "hold", "down"):
            image = read_png(folder / f"{name}-{steps}.png")
            info["images"][f"{name}-{steps}"] = dict(
                angle=estimate(src, image), y=silhouette(image)
            )
        for donor, receiver in (("up", "down"), ("down", "up")):
            for group in ("top", "low"):
                tag = f"{receiver}-from-{donor}-{group}" + ("-4" if steps == 4 else "")
                image = read_png(folder / f"{tag}.png")
                info["images"][tag] = dict(
                    angle=estimate(src, image), y=silhouette(image)
                )
                info["effects"][tag] = transfer(
                    latent(folder / f"{receiver}-{steps}.f32"),
                    latent(folder / f"{donor}-{steps}.f32"),
                    latent(folder / f"{tag}.f32"),
                )
    return info


def gallery(info):
    def card(tag, label):
        if tag == "source":
            path = "../../45/source.png"
            y = info["source_y"]["90"]
        else:
            path = tag + ".png"
            y = info["images"][tag]["y"]["90"]
        caption = f"y = {y:.1f} px" if y is not None else "No silhouette"
        effect = info["effects"].get(tag)
        if effect:
            caption += f" · projection {effect['projection']:+.1%}"
        return f'<figure><img width="256" height="256" src="{path}" alt="{label}"><figcaption><b>{label}</b><br>{caption}</figcaption></figure>'

    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wrist motion · FFN intervention</title>
<style>body{background:#10151d;color:#e6edf4;font:15px/1.5 system-ui;margin:auto;padding:24px;max-width:1152px}h1{font-size:32px;letter-spacing:-.04em}p{color:#b7c5d4;max-width:84ch}a,b,summary{color:#68d9d0}figure{margin:0;min-width:0}figcaption{padding:5px 0;font-variant-numeric:tabular-nums}img{width:100%;height:auto;border-radius:8px}.row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:12px 0 22px}summary{cursor:pointer}table{font-variant-numeric:tabular-nums;text-align:right}td,th{padding:3px 12px}@media(max-width:760px){.row{grid-template-columns:repeat(2,minmax(0,1fr))}body{padding:12px}td,th{padding:3px}}</style>
<a href="../../comparison.html">Local wrist study</a>
<h1>Can FFN updates steer the hand?</h1>
<p>Same source, seed and full target. The three prompts request 30° up, 0° and 30° down. The y value tracks the center of dark pixels in a fixed box over the distal hand. Larger y means lower on the page. Finger shape can also change this measure.</p>"""
    ]
    for steps in (4, 1):
        parts.append(
            f'<section id="steps{steps}"><h2>{steps} Euler step{"s" if steps > 1 else ""} from full noise</h2><div class="row">'
        )
        parts.append(card("source", "Bent input"))
        for name in ("up", "hold", "down"):
            parts.append(card(f"{name}-{steps}", name.capitalize()))
        parts.append(
            '</div><p>Only the first pass receives donor FFN values. High and low select four layers by RMS difference. Projection measures latent movement toward the donor relative to the original contrast. It does not measure degrees.</p><div class="row">'
        )
        for donor, receiver in (("up", "down"), ("down", "up")):
            for group in ("top", "low"):
                tag = f"{receiver}-from-{donor}-{group}" + ("-4" if steps == 4 else "")
                parts.append(card(tag, f"{receiver.capitalize()} + {donor} · {group}"))
        parts.append("</div></section>")
    parts.append(
        "<details><summary>32 gated FFN updates at t = 1</summary><table><tr><th>Layer</th><th>RMS Δ</th><th>Relative L2</th><th>Hand box share</th></tr>"
    )
    for row in info["layers"]:
        parts.append(
            f"<tr><td>{row['layer']}</td><td>{row['rms']:.4f}</td><td>{row['relative_l2']:.2%}</td><td>{row['palm_fraction']:.2%}</td></tr>"
        )
    parts.append(
        '</table></details><p><a href="assessment.json">Measurements and angle rejection reasons</a></p></html>'
    )
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    info = analyze(args.root)
    dest = args.root / "trace" / "result"
    (dest / "assessment.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    (dest / "comparison.html").write_text(gallery(info))


if __name__ == "__main__":
    main()
