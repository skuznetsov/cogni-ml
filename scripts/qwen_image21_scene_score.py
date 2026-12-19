#!/usr/bin/env python3
"""Score scene adapters. Usage: SCRIPT ROOT {qwen,ideogram}

Inputs are rows.json, masks/KEY.png and png/CODEC/KEY{,_clear,_pred}.png.
All RGB values and errors are in [0,1]. Test rows form adjacent pairs.
The red/green mask channels describe sphere occlusion on slab/table and blue
describes visible sphere. A surface is eligible at 80 mask-pixels of mass.
Metrics are descriptive, with no acceptance thresholds. Centroids are omitted
when the native signal is weak or the candidate has insufficient localized
signal. The ball estimate is a template match and may be ambiguous.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

LUMA = np.array([0.2126, 0.7152, 0.0722])
METHODS = ("reference", "pred", "stale", "no_shadow")
SURFACES = ("slab", "table")


def read_rgb(path):
    with Image.open(path) as image:
        a = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    if a.shape != (192, 192, 3):
        raise ValueError(f"Expected 192x192 RGB: {path}")
    return a


def center(weights):
    mass = float(weights.sum())
    if mass <= 0:
        return None
    y, x = np.indices(weights.shape)
    return np.array([(weights * x).sum(), (weights * y).sum()]) / mass


def distance(a, b):
    return None if a is None or b is None else float(np.linalg.norm(a - b))


def dilate(mask):
    return np.asarray(Image.fromarray(np.uint8(mask) * 255).filter(
        ImageFilter.MaxFilter(7))) > 0


def ball_match(reference, candidate, ball):
    """Match the visible native ball core over the full frame, then refine."""
    core = ball > 0.95
    cy, cx = np.where(core)
    if len(cx) < 20:
        return None
    target = center(ball)
    ox, oy = np.rint(target).astype(int)
    take = ((cx - ox) % 4 == 0) & ((cy - oy) % 4 == 0)
    dx, dy = cx[take] - ox, cy[take] - oy
    template = reference[cy[take], cx[take]]
    if not len(dx):
        return None

    def evaluate(points):
        px, py = points[:, 0], points[:, 1]
        xx, yy = px[:, None] + dx, py[:, None] + dy
        valid = ((xx >= 0) & (xx < 192) & (yy >= 0) & (yy < 192)).all(axis=1)
        points, xx, yy = points[valid], xx[valid], yy[valid]
        if not len(points):
            return points, np.array([])
        errors = np.abs(candidate[yy, xx] - template).mean(axis=(1, 2))
        return points, errors

    grid = np.array([(x, y) for y in range(0, 192, 4) for x in range(0, 192, 4)])
    points, errors = evaluate(grid)
    best = points[np.argmin(errors)]
    near = np.array([(x, y) for y in range(best[1]-3, best[1]+4)
                     for x in range(best[0]-3, best[0]+4)])
    points, errors = evaluate(near)
    i = int(np.argmin(errors))
    best, error = points[i], float(errors[i])
    far = np.linalg.norm(grid - best, axis=1) >= 18
    _, far_errors = evaluate(grid[far])
    return {"center": best.tolist(), "reference_center": target.tolist(),
            "center_error_px": distance(best, target), "template_rgb_mae": error,
            "alternative_margin": float(far_errors.min() - error) if len(far_errors) else None}


def surface_score(clear, reference, candidate, shadow, receiver, clear_zone):
    mask = shadow * receiver
    mass = float(mask.sum())
    result = {"mask_mass_px": mass, "eligible": mass >= 80,
              "clear_rgb_mae": float(np.abs(candidate - reference)[clear_zone].mean())
              if clear_zone.any() else None}
    ref_loss = (clear - reference) @ LUMA
    loss = (clear - candidate) @ LUMA
    # Fixed luma threshold is a descriptive incidence probe, including surfaces
    # where no shadow is expected. Compare against native codec artifacts.
    result.update(
        reference_incidence_fraction=float((ref_loss[receiver] > 0.04).mean())
        if receiver.any() else None,
        candidate_incidence_fraction=float((loss[receiver] > 0.04).mean())
        if receiver.any() else None,
        clear_extra_luma_loss=float((loss - ref_loss)[clear_zone].mean())
        if clear_zone.any() else None)
    if mass < 80:
        return result, None
    core = mask >= 0.65
    if not core.any():
        core = mask > 0
    peak = float(np.percentile(ref_loss[core], 95))
    ref_strength = float(ref_loss[core].mean())
    strength = float(loss[core].mean())
    result.update(reference_luma_loss=ref_strength, candidate_luma_loss=strength,
                  luma_loss_mae=float(np.abs(loss - ref_loss)[mask > 0].mean()))
    if peak <= 0 or ref_strength <= 0:
        result.update(usable_reference=False, soft_iou=None, center=None,
                      reference_center=None, center_error_px=None, strength_ratio=None)
        return result, None
    # Compare to the native reference footprint, retaining false positives
    # anywhere on this receiver. Native attenuation calibrates the scale.
    coverage = np.clip(loss / peak, 0, 1) * receiver
    union = float(np.maximum(coverage, mask).sum())
    iou = float(np.minimum(coverage, mask).sum() / union) if union else None
    weights = np.where(receiver & (loss > 0.15 * peak), loss, 0)
    ref_weights = np.where(receiver & (ref_loss > 0.15 * peak), ref_loss, 0)
    overlap = float(np.minimum(coverage, mask).sum() / max(float(coverage.sum()), 1e-12))
    reliable = (weights.sum() >= 0.25 * ref_weights.sum()
                and strength >= 0.4 * ref_strength and overlap >= 0.4)
    estimated = center(weights) if reliable else None
    target = center(mask)
    result.update(usable_reference=True, soft_iou=iou, strength_ratio=strength / ref_strength,
                  footprint_precision=overlap, reliable_center=bool(reliable),
                  center=estimated.tolist() if estimated is not None else None,
                  reference_center=target.tolist(), center_error_px=distance(estimated, target))
    return result, estimated


def score_pose(clear, reference, candidate, mask):
    y, x = np.indices(mask.shape[:2])
    slab = (x >= 85) & (x < 166) & (y >= 28) & (y < 158)
    # Avoid native codec ringing at the visible ball boundary.
    visible = ~dilate(mask[..., 2] > 0.01)
    receivers = (slab & visible, ~slab & visible)
    surfaces, centers = {}, {}
    for i, name in enumerate(SURFACES):
        receiver = receivers[i]
        clear_zone = receiver & (mask[..., i] <= 0.01)
        surfaces[name], centers[name] = surface_score(
            clear, reference, candidate, mask[..., i], receiver, clear_zone)
    return {"frame_rgb_mae": float(np.abs(candidate - reference).mean()),
            "ball": ball_match(reference, candidate, mask[..., 2]),
            "surfaces": surfaces}, centers


def average(values):
    values = [v for v in values if v is not None]
    return {"n": len(values), "mean": float(np.mean(values)) if values else None}


def run(root, codec):
    rows = json.loads((root / "rows.json").read_text())
    rows = [r for r in rows if r["split"] == "test"]
    if not rows or len(rows) % 2:
        raise ValueError("Expected complete adjacent test pairs")
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate test keys")
    png = root / "png" / codec
    poses, pairs = {}, []
    for a, b in zip(rows[::2], rows[1::2]):
        keys = (a["key"], b["key"])
        refs = [read_rgb(png / f"{k}.png") for k in keys]
        pair = {"keys": list(keys), "methods": {}}
        for j, k in enumerate(keys):
            clear = read_rgb(png / f"{k}_clear.png")
            pred = read_rgb(png / f"{k}_pred.png")
            mask = read_rgb(root / "masks" / f"{k}.png")
            poses[k] = {}
            for method, candidate in zip(METHODS, (refs[j], pred, refs[1-j], clear)):
                score, centers = score_pose(clear, refs[j], candidate, mask)
                poses[k][method] = score
                pair["methods"].setdefault(method, []).append(centers)
        for method, centers in pair["methods"].items():
            displacement = {}
            for surface in SURFACES:
                a_score = poses[keys[0]][method]["surfaces"][surface]
                b_score = poses[keys[1]][method]["surfaces"][surface]
                ca, cb = centers[0][surface], centers[1][surface]
                ra, rb = a_score.get("reference_center"), b_score.get("reference_center")
                target = np.array(rb) - ra if ra is not None and rb is not None else None
                observed = cb - ca if ca is not None and cb is not None else None
                displacement[surface] = {"reference_px": target.tolist() if target is not None else None,
                    "observed_px": observed.tolist() if observed is not None else None,
                    "error_px": distance(observed, target)}
            pair["methods"][method] = displacement
        pairs.append(pair)
    pooled = {}
    for method in METHODS:
        scores = [p[method] for p in poses.values()]
        surfaces = {}
        for name in SURFACES:
            all_s = [p["surfaces"][name] for p in scores]
            eligible = [s for s in all_s if s["eligible"]]
            surfaces[name] = {"eligible": len(eligible), "absent_or_small": len(all_s)-len(eligible),
                **{k: average(s.get(k) for s in eligible) for k in
                   ("reference_luma_loss", "candidate_luma_loss", "luma_loss_mae",
                    "strength_ratio", "soft_iou", "center_error_px")},
                **{k: average(s[k] for s in all_s) for k in
                   ("clear_rgb_mae", "clear_extra_luma_loss", "reference_incidence_fraction",
                    "candidate_incidence_fraction")},
                "pair_displacement_error_px": average(p["methods"][method][name]["error_px"] for p in pairs)}
        pooled[method] = {"frame_rgb_mae": average(p["frame_rgb_mae"] for p in scores),
                          "ball_center_error_px": average(p["ball"]["center_error_px"]
                              if p["ball"] else None for p in scores), "surfaces": surfaces}
    return {"codec": codec, "split": "test", "aggregation": "descriptive per-pose and per-pair; frames are correlated",
            "pooled": pooled, "pairs": pairs, "poses": poses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=("qwen", "ideogram"))
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.codec), allow_nan=False))


if __name__ == "__main__":
    main()
