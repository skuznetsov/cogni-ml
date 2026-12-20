"""Score source-relative wrist rotation proxies on saved 192px scene frames.

These are image measurements, not anatomical judgments. The distal support is
inferred from the supplied hand mask and pivot-to-palm direction.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from qwen_image21_scene_draft_preview import methods

METHODS = ("target", "coarse", "calibrated", *(name for name, _ in methods()))
ANGLES = np.arange(-64, 65, 2)


def gradients(image):
    gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.65)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(dx, dy)


def rotate_points(x, y, pivot, angle):
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    u, v = x - pivot[0], y - pivot[1]
    return pivot[0] + c * u + s * v, pivot[1] - s * u + c * v


def sample(image, x, y):
    return cv2.remap(
        image,
        x.astype(np.float32).reshape(-1, 1),
        y.astype(np.float32).reshape(-1, 1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    ).ravel()


def corr(a, b):
    a, b = a.astype(float) - np.mean(a), b.astype(float) - np.mean(b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 1e-8 else 0.0


def distal_support(mask, pivot, palm):
    yy, xx = np.indices(mask.shape)
    direction = np.asarray(palm, float) - pivot
    length = np.linalg.norm(direction)
    if length < 2:
        raise ValueError("Palm must be at least 2 pixels from pivot")
    projection = (
        (xx - pivot[0]) * direction[0] + (yy - pivot[1]) * direction[1]
    ) / length
    distal = mask & (projection >= 0.4 * length)
    # Include the silhouette and nearby background; exclude the wrist.
    roi = cv2.dilate(distal.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    roi &= projection >= 0.25 * length
    if roi.sum() < 8 or distal.sum() < 3:
        raise ValueError("Insufficient distal support")
    return roi


def free_angle(src_grad, dst_grad, roi, pivot):
    """Independent orientation check. Each angle can slide by up to 8 px.

    The requested angle and the rendered target are deliberately absent.
    Correlations use only source support, including the silhouette.
    """
    r = 8
    y, x = np.where(roi)
    rng = np.hypot(x - pivot[0], y - pivot[1])
    radius = int(np.ceil(rng.max())) + 1
    size = radius * 2 + 1
    yy, xx = np.indices((size, size), dtype=np.float32)
    xx += pivot[0] - radius
    yy += pivot[1] - radius
    patch = cv2.getRectSubPix(
        cv2.copyMakeBorder(dst_grad, 80, 80, 80, 80, cv2.BORDER_CONSTANT),
        (size + 2 * r, size + 2 * r),
        tuple(int(v + 80) for v in pivot),
    )
    roi = roi.astype(np.float32)
    results = []
    for angle in ANGLES:
        u, v = rotate_points(xx, yy, pivot, -angle)
        u, v = u.astype(np.float32), v.astype(np.float32)
        mask = cv2.remap(roi, u, v, cv2.INTER_NEAREST)
        template = cv2.remap(src_grad, u, v, cv2.INTER_LINEAR)
        count = mask.sum()
        centered = (template - (template * mask).sum() / count) * mask
        total = cv2.matchTemplate(patch, mask, cv2.TM_CCORR)
        squares = cv2.matchTemplate(patch * patch, mask, cv2.TM_CCORR)
        variance = np.maximum(squares - total**2 / count, 0)
        cross = cv2.matchTemplate(patch, centered, cv2.TM_CCORR)
        den = np.sqrt(variance * (centered**2).sum())
        scores = np.divide(cross, den, out=np.zeros_like(den), where=den > 1)
        _, value, _, (dx, dy) = cv2.minMaxLoc(scores)
        results.append((value, int(angle), [dx - r, dy - r]))
    value, best, shift = max(results, key=lambda v: v[0])
    margin = value - max(v for v, a, _ in results if abs(a - best) >= 12)
    valid = value >= 0.45 and margin >= 0.025 and abs(best) != 64
    return dict(
        free_angle_deg=best if valid else None,
        free_shift=shift,
        free_correlation=value,
        free_margin=margin,
    )


def fit_angle(src_grad, dst_grad, roi, pivot):
    y, x = np.where(roi)
    ref = src_grad[y, x]
    scores = []
    for angle in ANGLES:
        xx, yy = rotate_points(x, y, pivot, angle)
        # Small translations accommodate rasterization; report the chosen shift.
        candidates = [
            (corr(ref, sample(dst_grad, xx + dx, yy + dy)), dx, dy)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ]
        quality, dx, dy = max(candidates, key=lambda z: (z[0], -abs(z[1]) - abs(z[2])))
        scores.append((quality, int(angle), dx, dy))
    best = max(scores, key=lambda z: z[0])
    rival = max(z[0] for z in scores if abs(z[1] - best[1]) >= 12)
    margin = best[0] - rival
    reasons = []
    if best[0] < 0.45:
        reasons.append("weak gradient match")
    if margin < 0.025:
        reasons.append("ambiguous angle")
    if abs(best[1]) == 64:
        reasons.append("angle at search boundary")
    return dict(
        angle_deg=None if reasons else best[1],
        candidate_deg=best[1],
        correlation=best[0],
        peak_margin=margin,
        shift_px=[best[2], best[3]],
        rejection_reasons=reasons,
    )


def detail_metrics(src_grad, dst_grad, roi, mask, pivot, angle):
    y, x = np.where(roi)
    xx, yy = rotate_points(x, y, pivot, angle)
    ref, out = src_grad[y, x], sample(dst_grad, xx, yy)
    # Restrict the contour proxy to the supplied mask boundary. This does not
    # identify individual fingers or certify the mask's anatomical accuracy.
    band = (
        cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
        )
        > 0
    )
    boundary = band[y, x]
    if boundary.any():
        threshold = max(float(np.percentile(ref[boundary], 75)), 1.0)
        a, b = ref[boundary] >= threshold, out[boundary] >= threshold
        f1 = 2 * int((a & b).sum()) / max(int(a.sum() + b.sum()), 1)
    else:
        f1 = None
    sim = 1 - float(np.abs(ref - out).sum() / max(float((ref + out).sum()), 1e-8))
    return dict(
        contour_f1=f1,
        gradient_similarity=sim,
        gradient_energy_ratio=float(out.sum() / max(float(ref.sum()), 1e-8)),
        distal_pixels=int(roi.sum()),
    )


def target_edges(target, result, x, y):
    """Compare at the requested location, then allow integer translations only.

    Rotating, resizing or deforming the result here would conceal shape errors.
    The registered score is diagnostic. Never use it to score placement.
    """
    a = sample(gradients(target), x, y)
    edge = gradients(result)
    shifts = np.indices((17, 17)).reshape(2, -1).T - 8
    xx = (x[None, :] + shifts[:, 0, None]).astype(np.float32)
    yy = (y[None, :] + shifts[:, 1, None]).astype(np.float32)
    b = cv2.remap(edge, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    err = np.abs(b - a).sum(1) / np.maximum(1e-8, b.sum(1) + a.sum())
    best = int(np.argmin(err))
    return dict(
        placed_edges=1 - float(err[len(err) // 2]),
        registered_edges=1 - float(err[best]),
        translation=shifts[best].tolist(),
    )


def region_mae(src, dst, point, radius=3):
    x, y = point
    yy, xx = np.indices(src.shape[:2])
    region = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    return (
        float(np.abs(src.astype(float) - dst.astype(float))[region].mean())
        if region.any()
        else None
    )


def score(src, dst, mask, pose):
    pivot, palm, angle = pose["pivot"], pose["palm"], pose["angle"]
    roi = distal_support(mask, np.asarray(pivot), palm)
    sg, dg = gradients(src), gradients(dst)
    result = fit_angle(sg, dg, roi, pivot)
    result.update(free_angle(sg, dg, roi, pivot))
    free = result["free_angle_deg"]
    result["free_error_deg"] = abs(free - angle) if free is not None else None
    result.update(detail_metrics(sg, dg, roi, mask, pivot, angle))
    result["angle_error_deg"] = (
        abs(result["angle_deg"] - angle) if result["angle_deg"] is not None else None
    )
    result["shoulder_mae"] = region_mae(src, dst, pose["shoulder"])
    result["body_mae"] = region_mae(src, dst, pose["body"])
    # Exclude both original and requested hand support, with a margin.
    y, x = np.where(mask)
    xx, yy = rotate_points(x, y, pivot, angle)
    moved = np.zeros(mask.shape, np.uint8)
    ix, iy = np.rint(xx).astype(int), np.rint(yy).astype(int)
    valid = (ix >= 0) & (iy >= 0) & (ix < 192) & (iy < 192)
    moved[iy[valid], ix[valid]] = 1
    support = (
        cv2.dilate((mask | (moved > 0)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    )
    result["outside_mae"] = float(
        np.abs(src.astype(float) - dst.astype(float))[~support].mean()
    )
    return result


def read_image(path):
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != (192, 192):
            raise ValueError(f"Expected 192px PNG: {path}")
        return np.array(image.convert("RGB"))


def safe_name(value):
    if (
        not isinstance(value, str)
        or not value
        or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for c in value
        )
    ):
        raise ValueError("Invalid asset key")
    return value


def evaluate(root):
    root = Path(root)
    poses = json.loads((root / "poses.json").read_text())
    rows = {}
    controls = {}
    by_id_angle = {}
    for pose in poses:
        if pose["split"] != "test":
            continue
        key, ident = safe_name(pose["key"]), safe_name(pose["id"])
        if key in rows:
            raise ValueError("Duplicate pose key")
        mask = np.fromfile(root / "hand" / (ident + ".u8"), dtype=np.uint8)
        if mask.size != 192 * 192:
            raise ValueError("Invalid hand mask size")
        mask = mask.reshape(192, 192) > 0
        src = read_image(root / "source" / (key + ".png"))
        images = {m: read_image(root / m / (key + ".png")) for m in METHODS}
        rows[key] = {m: score(src, im, mask, pose) for m, im in images.items()}
        target = images["target"]
        # Deliberately corrupted controls test whether a gross angle alone can
        # conceal missing detail. Inpainting is only a synthetic ablation.
        roi = distal_support(mask, np.asarray(pose["pivot"]), pose["palm"])
        y, x = np.where(roi)
        xx, yy = rotate_points(x, y, pose["pivot"], pose["angle"])
        for m, im in images.items():
            rows[key][m].update(target_edges(target, im, xx, yy))
        erased = np.zeros(mask.shape, np.uint8)
        ix, iy = np.rint(xx).astype(int), np.rint(yy).astype(int)
        valid = (ix >= 0) & (iy >= 0) & (ix < 192) & (iy < 192)
        erased[iy[valid], ix[valid]] = 255
        erased = cv2.dilate(erased, np.ones((3, 3), np.uint8))
        corruptions = {
            "null": src,
            "blur": cv2.GaussianBlur(target, (9, 9), 2),
            "missing": cv2.inpaint(target, erased, 3, cv2.INPAINT_TELEA),
        }
        controls[key] = {
            name: score(src, image, mask, pose) for name, image in corruptions.items()
        }
        for name, im in corruptions.items():
            controls[key][name].update(target_edges(target, im, xx, yy))
        by_id_angle[(ident, pose["angle"])] = key
    if not rows:
        raise ValueError("No test poses")
    summary = {}
    for m in METHODS:
        values = [r[m] for r in rows.values()]
        errors = [
            v["angle_error_deg"] for v in values if v["angle_error_deg"] is not None
        ]
        summary[m] = dict(
            count=len(values),
            accepted=len(errors),
            angle_mae_deg=float(np.mean(errors)) if errors else None,
            within_5deg=sum(e <= 5 for e in errors),
        )
        free = [v["free_error_deg"] for v in values if v["free_error_deg"] is not None]
        summary[m].update(
            free_accepted=len(free),
            free_within_5deg=sum(e <= 5 for e in free),
            free_mae_deg=float(np.mean(free)) if free else None,
        )
        for field in (
            "placed_edges",
            "registered_edges",
            "contour_f1",
            "gradient_similarity",
            "gradient_energy_ratio",
            "shoulder_mae",
            "body_mae",
            "outside_mae",
        ):
            summary[m][field] = float(np.mean([v[field] for v in values]))
    target = summary["target"]
    validation = dict(
        count=target["count"],
        accepted=target["accepted"],
        angle_mae_deg=target["angle_mae_deg"],
        within_5deg=sum(
            r["target"]["angle_error_deg"] is not None
            and r["target"]["angle_error_deg"] <= 5
            for r in rows.values()
        ),
    )
    control_summary = {}
    for name in ("null", "blur", "missing"):
        vals = [controls[k][name] for k in rows]
        control_summary[name] = dict(
            accepted=sum(v["angle_deg"] is not None for v in vals),
            within_requested_5deg=sum(
                v["angle_error_deg"] is not None and v["angle_error_deg"] <= 5
                for v in vals
            ),
            free_within_5deg=sum(
                v["free_error_deg"] is not None and v["free_error_deg"] <= 5
                for v in vals
            ),
            mean_placed_edges=float(np.mean([v["placed_edges"] for v in vals])),
            mean_registered_edges=float(np.mean([v["registered_edges"] for v in vals])),
            lower_gradient_than_target=sum(
                controls[k][name]["gradient_similarity"]
                < rows[k]["target"]["gradient_similarity"]
                for k in rows
            ),
            lower_contour_than_target=sum(
                controls[k][name]["contour_f1"] < rows[k]["target"]["contour_f1"]
                for k in rows
            ),
        )
    opposite = []
    for pose in poses:
        if pose["split"] != "test" or not pose["angle"]:
            continue
        key = by_id_angle.get((pose["id"], -pose["angle"]))
        if key is not None:
            angle = rows[key]["target"]["angle_deg"]
            opposite.append(angle is not None and abs(angle - pose["angle"]) <= 5)
    control_summary["opposite_target"] = dict(
        count=len(opposite), within_requested_5deg=sum(opposite)
    )
    validation["controls"] = control_summary
    return dict(rows=rows, summary=summary, target_validation=validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = evaluate(args.root)
    (args.root / "score.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
