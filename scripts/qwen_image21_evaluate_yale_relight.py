#!/usr/bin/env python3
"""Evaluate paired Yale relighting images. Requires numpy and Pillow.

Usage: python3 scripts/qwen_image21_evaluate_yale_relight.py manifest.json output.json
Manifest is a JSON array of {key,id,az,el,source,target,pred,oracle,noop?}.
Paths are relative to the manifest directory unless absolute. Images must be
192x192, with the 168x192 Yale crop padded by 12 pixels on each side.

All intensities are grayscale in [0,1]. Regions are fixed in pixel coordinates
(left, top, right, bottom; upper bounds exclusive), without test-time alignment.
These are image-space proxies, not shadow segmentation or catchlight detection.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REGIONS = {
    "face": (12, 0, 180, 192),
    "nose": (72, 73, 120, 122),
    "left_eye": (33, 32, 79, 66),
    "right_eye": (113, 32, 159, 66),
}


def crop(image, region):
    x0, y0, x1, y1 = REGIONS[region]
    return image[y0:y1, x0:x1]


def load_image(path):
    with Image.open(path) as im:
        if im.size != (192, 192):
            raise ValueError(f"{path}: expected 192x192, got {im.size}")
        return np.asarray(im.convert("L"), dtype=np.float64) / 255.0


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def peak_contrast(eye):
    # Positive high-frequency luminance residual. A fixed 5-tap binomial
    # low-pass suppresses broad shading; 99th percentile reduces hot-pixel impact.
    k = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16
    p = np.pad(eye, ((0, 0), (2, 2)), mode="edge")
    smooth = sum(k[i] * p[:, i:i + eye.shape[1]] for i in range(5))
    p = np.pad(smooth, ((2, 2), (0, 0)), mode="edge")
    smooth = sum(k[i] * p[i:i + eye.shape[0], :] for i in range(5))
    return float(np.percentile(np.maximum(eye - smooth, 0), 99))


def measure(image, source, target):
    out = {}
    for region in REGIONS:
        a, s, t = (crop(x, region) for x in (image, source, target))
        out[f"{region}_mae"] = mae(a, t)
        if region.endswith("_eye"):
            out[f"{region}_peak_contrast_error"] = abs(peak_contrast(a) - peak_contrast(t))
        delta = t - s
        denominator = float(np.sum(delta * delta))
        # Undefined for identical target/source in this region.
        out[f"{region}_signed_transfer"] = (
            float(np.sum((a - s) * delta) / denominator) if denominator > 1e-12 else None
        )
        out[f"{region}_change_mae"] = mae(a, s)
    # Difference in left-versus-right nose intensity relative to source.
    nose_delta = crop(image - source, "nose")
    out["nose_signed_asymmetry_change"] = float(
        nose_delta[:, :24].mean() - nose_delta[:, 24:].mean()
    )
    return out


def evaluate(row, base):
    required = ("key", "id", "az", "el", "source", "target", "pred", "oracle")
    missing = [k for k in required if k not in row]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    imgs = {k: load_image(base / row[k]) for k in ("source", "target", "pred", "oracle")}
    if row.get("noop") is not None:
        imgs["noop"] = load_image(base / row["noop"])
    source, target = imgs["source"], imgs["target"]
    metrics = {name: measure(imgs[name], source, target)
               for name in ("source", "pred", "oracle", "noop") if name in imgs}
    paired = {}
    for baseline in ("source", "noop"):
        if baseline not in metrics:
            continue
        for metric, value in metrics["pred"].items():
            if (metric.endswith("_mae") and not metric.endswith("_change_mae")) or metric.endswith("_peak_contrast_error"):
                paired[f"{baseline}_minus_pred_{metric}"] = metrics[baseline][metric] - value
    target_nose_delta = crop(target - source, "nose")
    paired["target_nose_signed_asymmetry_change"] = float(
        target_nose_delta[:, :24].mean() - target_nose_delta[:, 24:].mean()
    )
    result = {"key": row["key"], "id": row["id"], "az": row["az"], "el": row["el"],
              "metrics": metrics, "paired": paired}
    if "split" in row:
        result["split"] = row["split"]
    return result


def summarize_values(values):
    vals = [v for v in values if v is not None]
    return {"n": len(vals), "mean": float(np.mean(vals)) if vals else None}


def summarize(rows):
    buckets = defaultdict(list)
    for row in rows:
        for method, metrics in row["metrics"].items():
            for metric, value in metrics.items():
                buckets[f"{method}.{metric}"].append(value)
        for metric, value in row["paired"].items():
            buckets[f"paired.{metric}"].append(value)
    return {k: summarize_values(v) for k, v in sorted(buckets.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if not isinstance(manifest, list) or not manifest:
        parser.error("manifest must be a nonempty array")
    keys = [str(row["key"]) for row in manifest]
    if len(set(keys)) != len(keys):
        parser.error("duplicate manifest keys")
    rows = [evaluate(row, args.manifest.parent) for row in manifest]
    subjects = defaultdict(list)
    for row in rows:
        subjects[str(row["id"])].append(row)
    per_subject = {sid: {"count": len(group), "summary": summarize(group)}
                   for sid, group in sorted(subjects.items())}
    macro = defaultdict(list)
    for subject in per_subject.values():
        for metric, stat in subject["summary"].items():
            macro[metric].append(stat["mean"])
    result = {
        "count": len(rows), "subject_count": len(subjects),
        "regions_xyxy": REGIONS,
        "interpretation": {
            "signed_transfer": "Projection of image minus real source onto target minus real source. 0 means no aligned change, 1 means target-sized aligned change. Orthogonal error is not measured by this value.",
            "paired": "Baseline minus prediction error, positive favors prediction. Noop is decoded source when supplied.",
            "eyes": "Fixed eye crops and positive high-pass 99th percentile contrast are weak proxies for catchlights; they do not localize reflections or distinguish artifacts.",
            "nose": "Fixed crop and signed left-right luminance change are proxies for nose shadows and also respond to alignment and global lighting.",
            "oracle": "VAE decode of target, compared with real target; a reconstruction reference, not a strict upper bound.",
            "aggregation": "Pooled pairs and equal-weight subject means; missing values excluded with counts. No independence or significance assumed.",
        },
        "pooled": summarize(rows), "subject_macro": {k: summarize_values(v) for k, v in sorted(macro.items())},
        "by_subject": per_subject, "pairs": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
