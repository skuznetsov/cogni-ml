"""Compare decoded box interventions to matched recipient and donor videos on CPU.

Measurements use compressed previews and color segmentation. Aligned crops remove
translation only. Background excludes padded cube bounds, including likely shadows.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from hy_box_film_motion import components, observation

FRAMES = 120
MIN_COVERAGE = 0.8
MARGIN = 20
CROP = 160
FPS = 24
VELOCITY_LAG = 12


def single_cube(candidates):
    """Reject a second substantial red component rather than switch identities."""
    return bool(candidates) and (
        len(candidates) < 2
        or candidates[1]["area"] < max(100, 0.25 * candidates[0]["area"])
    )


def load_clip(folder):
    rows = json.loads((folder / "motion.json").read_text())["frames"]
    if len(rows) != FRAMES:
        raise ValueError(f"Expected {FRAMES} motion rows in {folder}")
    cap = cv2.VideoCapture(str(folder / "preview.mp4"))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) != FRAMES or any(f.shape != frames[0].shape for f in frames):
        raise ValueError(f"Invalid preview frame count or dimensions in {folder}")
    masks, centers, positions, bounds = [], [], [], []
    reference_area = None
    rejected_multiple = 0
    for frame, row in zip(frames, rows, strict=True):
        mask, found = components(frame)
        obj = observation(found["red"])
        if not single_cube(found["red"]) and obj["x"] is not None:
            rejected_multiple += 1
        valid = (
            single_cube(found["red"])
            and row["registration"]["valid"]
            and row["table_center"] is not None
            and not row["rejected_size"]
            and obj["x"] is not None
            and not obj["ambiguous"]
        )
        if valid and reference_area is not None:
            valid = 0.65 <= obj["area"] / reference_area <= 1.5
        if valid and reference_area is None:
            reference_area = obj["area"]
        if valid:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask["red"])
            label = obj["label"]
            if not 0 < label < n:
                raise ValueError("Invalid component label")
            x, y, w, h, _ = stats[label]
            if w >= CROP - 8 or h >= CROP - 8:
                raise ValueError("Cube exceeds aligned crop")
            masks.append((labels == label).astype(np.uint8))
            centers.append([obj["x"], obj["y"]])
            positions.append(row["table_center"])
            bounds.append([int(x), int(y), int(w), int(h)])
        else:
            masks.append(None)
            centers.append(None)
            positions.append(None)
            bounds.append(None)
    return dict(
        frames=frames,
        masks=masks,
        centers=centers,
        positions=positions,
        bounds=bounds,
        rejected_multiple=rejected_multiple,
    )


def valid_indices(a, b):
    valid = np.array(
        [
            x is not None and y is not None
            for x, y in zip(a["positions"], b["positions"], strict=True)
        ]
    )
    if valid.mean() < MIN_COVERAGE or not valid[:4].any() or not valid[-4:].any():
        raise ValueError(
            f"Insufficient paired tracking coverage: {valid.sum()}/{FRAMES}"
        )
    return valid


def horizontal_metrics(a, b, valid):
    """Match the documented 120-frame displacement and signed half-second velocity."""
    if valid[:8].sum() < 4:
        raise ValueError("Insufficient initial frames")
    x, y = (
        np.array([p[0] if p is not None else np.nan for p in clip["positions"]])
        for clip in (a, b)
    )
    x = x - np.median(x[:8][valid[:8]])
    y = y - np.median(y[:8][valid[:8]])
    error = x - y
    lag = VELOCITY_LAG
    pairs = valid[lag:] & valid[:-lag]
    if pairs.mean() < MIN_COVERAGE:
        raise ValueError("Insufficient lagged velocity coverage")
    velocity_error = (error[lag:] - error[:-lag])[pairs] * FPS / lag
    return dict(
        position_samples=int(valid.sum()),
        velocity_samples=int(pairs.sum()),
        horizontal_displacement_rmse_px=float(np.sqrt(np.mean(error[valid] ** 2))),
        signed_velocity_rmse_px_s=float(np.sqrt(np.mean(velocity_error**2))),
    )


def motion_metrics(a, b, valid):
    # Use matched four-frame bins to reduce segmentation jitter. Position is
    # relative to the first bin in each clip, in reference-table pixels.
    bins = []
    for start in range(0, FRAMES, 4):
        ids = [i for i in range(start, start + 4) if valid[i]]
        bins.append(
            np.median([a["positions"][i] for i in ids], axis=0)
            - np.median([b["positions"][i] for i in ids], axis=0)
            if len(ids) >= 3
            else [np.nan, np.nan]
        )
    delta = np.asarray(bins)
    if not np.isfinite(delta[[0, -1]]).all():
        raise ValueError("Missing endpoint bins")
    relative = delta - delta[0]
    usable = np.isfinite(relative).all(axis=1)
    adjacent = usable[:-1] & usable[1:]
    if usable.mean() < MIN_COVERAGE or not adjacent.any():
        raise ValueError("Insufficient trajectory bins")
    velocity = np.diff(relative, axis=0)[adjacent] / 4
    return dict(
        bins=int(usable.sum()),
        initial_delta_xy_px=delta[0].tolist(),
        absolute_position_rmse_px=float(
            np.sqrt(np.mean(np.sum(delta[usable] ** 2, axis=1)))
        ),
        position_rmse_px=float(np.sqrt(np.mean(np.sum(relative[usable] ** 2, axis=1)))),
        velocity_rmse_px_frame=float(np.sqrt(np.mean(np.sum(velocity**2, axis=1)))),
        endpoint_error_px=float(np.linalg.norm(relative[-1])),
        endpoint_delta_xy_px=relative[-1].tolist(),
    )


def aligned(frame, mask, center):
    center = tuple(map(float, center))
    image = cv2.getRectSubPix(frame, (CROP, CROP), center)
    shape = cv2.getRectSubPix(mask, (CROP, CROP), center) > 0
    return image, shape


def background_mask(shape, *bounds, border=0):
    keep = np.ones(shape, dtype=bool)
    h, w = shape
    if border:
        keep[:border] = keep[-border:] = False
        keep[:, :border] = keep[:, -border:] = False
    for x, y, bw, bh in bounds:
        keep[
            max(0, y - MARGIN) : min(h, y + bh + MARGIN),
            max(0, x - MARGIN) : min(w, x + bw + MARGIN),
        ] = False
    return keep


def table_frame(a, b, bounds_a, bounds_b, ha, hb):
    """Register b into a. Compare both errors on exactly the same valid pixels."""
    h, w = a.shape[:2]
    ma, mb = (background_mask((h, w), box, border=3) for box in (bounds_a, bounds_b))
    transform = ha @ np.linalg.inv(hb)
    valid = cv2.warpPerspective(mb.astype(np.uint8) * 255, transform, (w, h))
    keep = ma & mb & (valid == 255)
    if keep.mean() < 0.25:
        raise ValueError("Insufficient common tabletop support")
    registered = cv2.warpPerspective(b, transform, (w, h))
    error = cv2.absdiff(a, registered)[keep]
    grid = np.float32(
        [
            [[x, y]]
            for y in np.linspace(20, h - 20, 5)
            for x in np.linspace(20, w - 20, 9)
        ]
    )
    shift = cv2.perspectiveTransform(grid, ha) - cv2.perspectiveTransform(grid, hb)
    return dict(
        screen_mae=float(cv2.absdiff(a, b)[keep].mean()),
        registered_mae=float(error.mean()),
        registered_fraction_over_10=float((error.mean(axis=1) > 10).mean()),
        grid_shift_px=float(np.linalg.norm(shift, axis=-1).mean()),
        support=float(keep.mean()),
    )


def table_check(baseline, case):
    """A separate diagnostic. Keep the primary screen-coordinate metric intact."""
    from hy_box_i2v_motion import TableRegistration

    info = json.loads((case / "case.json").read_text())
    recipient = load_clip(baseline / f"seed{info['seed']}" / info["arm"])
    edited = load_clip(case / "decoded")
    registration = TableRegistration(
        cv2.imread(str(baseline / "cube.png")), roi=(0, 0, 1, 1)
    )
    rows = []
    for i in np.flatnonzero(valid_indices(recipient, edited)):
        a, b = recipient["frames"][i], edited["frames"][i]
        ha, ra = registration.register(a)
        hb, rb = registration.register(b)
        if not ra["valid"] or not rb["valid"]:
            raise ValueError(f"Unregistered table at frame {i}")
        row = table_frame(a, b, recipient["bounds"][i], edited["bounds"][i], ha, hb)
        row["reprojection_px"] = (ra["reprojection_px"] + rb["reprojection_px"]) / 2
        rows.append(dict(frame=int(i), **row))
    return dict(
        case=info,
        paired_frames=len(rows),
        means={key: float(np.mean([r[key] for r in rows])) for key in row},
        frames=rows,
    )


def pair_metrics(a, b):
    if a["frames"][0].shape != b["frames"][0].shape:
        raise ValueError("Video dimensions differ")
    valid = valid_indices(a, b)
    appearance, background, changed = [], [], []
    for i in np.flatnonzero(valid):
        ia, ma = aligned(a["frames"][i], a["masks"][i], a["centers"][i])
        ib, mb = aligned(b["frames"][i], b["masks"][i], b["centers"][i])
        union = ma | mb
        common = cv2.erode(
            (ma & mb).astype(np.uint8), np.ones((5, 5), np.uint8)
        ).astype(bool)
        if not union.any() or not common.any():
            raise ValueError("Empty aligned cube crop")
        color = float(np.abs(ia.astype(float) - ib)[common].mean())
        ga, gb = (
            cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in (ia, ib)
        )
        ta, tb = (g - cv2.GaussianBlur(g, (5, 5), 1) for g in (ga, gb))
        texture = float(np.abs(ta - tb)[common].mean())
        appearance.append(
            [
                float((ma & mb).sum() / union.sum()),
                color,
                texture,
                float(a["masks"][i].sum() / b["masks"][i].sum()),
            ]
        )
        keep = background_mask(a["frames"][i].shape[:2], a["bounds"][i], b["bounds"][i])
        if keep.mean() < 0.25:
            raise ValueError("Insufficient background area")
        differences = cv2.absdiff(a["frames"][i], b["frames"][i])[keep]
        background.append(float(differences.mean()))
        changed.append(float((differences.mean(axis=1) > 10).mean()))
    av = np.mean(appearance, axis=0)
    return dict(
        paired_frames=int(valid.sum()),
        coverage=float(valid.mean()),
        motion=motion_metrics(a, b, valid),
        horizontal=horizontal_metrics(a, b, valid),
        rejected_multiple_frames=[
            a.get("rejected_multiple", 0),
            b.get("rejected_multiple", 0),
        ],
        appearance=dict(
            aligned_mask_iou=float(av[0]),
            color_mae=float(av[1]),
            highpass_mae=float(av[2]),
            mean_area_ratio=float(av[3]),
        ),
        background_mae=float(np.mean(background)),
        background_fraction_over_10=float(np.mean(changed)),
        worst_frame_background_mae=float(np.max(background)),
    )


def evaluate(baseline, case):
    info = json.loads((case / "case.json").read_text())
    seed, arm, donor = info["seed"], info["arm"], info["expected_direction"]
    if arm not in ("left", "right") or donor not in ("left", "right") or arm == donor:
        raise ValueError("Expected opposite recipient and donor directions")
    root = baseline / f"seed{seed}"
    recipient_clip = load_clip(root / arm)
    donor_root = baseline / f"seed{info.get('donor_seed', seed)}"
    donor_clip = load_clip(donor_root / donor)
    intervention = load_clip(case / "decoded")
    return dict(
        case=info,
        method=dict(
            frames=FRAMES,
            fps=FPS,
            velocity_lag_frames=VELOCITY_LAG,
            minimum_coverage=MIN_COVERAGE,
            background_margin_px=MARGIN,
            crop_px=CROP,
            limitations="Compressed previews; red segmentation and table-plane proxies. Translation-only crop alignment; background uses screen coordinates and padded bounds. Pixel metrics do not establish semantic identity. Multiple substantial red components and large area changes are rejected; merged cubes may evade segmentation.",
        ),
        intervention_vs_recipient=pair_metrics(intervention, recipient_clip),
        intervention_vs_donor=pair_metrics(intervention, donor_clip),
        recipient_vs_donor=pair_metrics(recipient_clip, donor_clip),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument(
        "--check-table",
        action="store_true",
        help="Write separate registered background diagnostics",
    )
    args = parser.parse_args()
    measure, filename = (
        (table_check, "table.json")
        if args.check_table
        else (evaluate, "appearance.json")
    )
    for case in args.cases:
        result = measure(args.baseline, case)
        (case / filename).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
