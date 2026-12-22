"""Score decoded marked box cases on CPU. Each requested seed must contain every selected arm."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from hy_box_marked_measure import (
    _candidate,
    _color,
    _iou,
    _mask_box,
    compare_clips,
    enclosed_prints,
    measure_clip,
    print_regions,
)

OPS = ("donor", "recipient", "full39", "delta", "projected")
EXTENDED = (*OPS, "contrastive")
REPLACEMENT = (
    "donor",
    "recipient",
    "projected",
    "replace",
    "contrastive",
    "replace_contrast",
)
COLORS = {
    "donor": "blue",
    **{op: "red" for op in (*EXTENDED, *REPLACEMENT) if op != "donor"},
}
FRAMES = 120


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(array):
    h = hashlib.sha256()
    for frame in array:
        h.update(np.ascontiguousarray(frame).tobytes())
    return h.hexdigest()


def read_sources(root):
    sources, records = {}, {}
    for color in ("red", "blue"):
        folder = root / color
        record = json.loads((folder / "reference.json").read_text())
        if file_hash(folder / "cube.png") != record["image_sha256"]:
            raise ValueError(f"Source image hash mismatch: {folder}")
        with Image.open(folder / "cube.png") as im:
            sources[color] = np.asarray(im.convert("RGB"))
        reference = np.load(folder / "reference.npy", mmap_mode="r", allow_pickle=False)
        if (
            reference.shape != (30, 9, 16, 32)
            or reference.dtype != np.float32
            or array_hash(reference) != record["reference_sha256"]
        ):
            raise ValueError(f"Reference latent mismatch: {folder}")
        if sources[color].shape != (288, 512, 3):
            raise ValueError(f"Invalid source dimensions: {folder}")
        records[color] = record
    return sources, records


def read_case(folder, color, records):
    case = json.loads((folder / "case.json").read_text())
    receipt = json.loads((folder / "decoded" / "hashes.json").read_text())
    seed = int(folder.parent.name.removeprefix("seed"))
    if (
        case != receipt["case"]
        or case["seed"] != seed
        or case["op"] != folder.name
        or case["reference"] != color
        or case["source"] != records[color]["reference_sha256"]
        or case["command"] not in ("left", "right")
    ):
        raise ValueError(f"Case provenance mismatch: {folder}")
    path = folder / "decoded" / "rgb.npy"
    hashes = receipt["hashes"]
    if file_hash(path) != hashes["rgb_npy"]:
        raise ValueError(f"RGB file hash mismatch: {path}")
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    if frames.shape != (FRAMES, 288, 512, 3) or frames.dtype != np.uint8:
        raise ValueError(f"Invalid decoded dimensions or type: {path}")
    if array_hash(frames) != hashes["rgb_raw"]:
        raise ValueError(f"RGB raw hash mismatch: {path}")
    sample = np.load(folder / "sample.npy", mmap_mode="r", allow_pickle=False)
    if (
        sample.shape != (30, 9, 16, 32)
        or sample.dtype != np.float32
        or not np.isfinite(sample).all()
        or array_hash(sample) != case["sha256"]
    ):
        raise ValueError(f"Sample hash mismatch: {folder}")
    return case, frames


def measure_with_leakage(sources, frames, color):
    """Keep expected paint diagnostics separate from color independent geometry."""
    other = "blue" if color == "red" else "red"
    marks = {"red": "plus", "blue": "ring"}
    measured = measure_clip(sources[color], frames, color, marks[color], sources[other])
    rows = measured["frames"]
    alternate = [
        i for i, frame in enumerate(frames) if _candidate(frame, other)[0] is not None
    ]
    alt_rows = {}
    if alternate:
        alt = measure_clip(
            sources[other],
            [frames[i] for i in alternate],
            other,
            marks[other],
            sources[color],
        )
        alt_rows = dict(zip(alternate, alt["frames"], strict=True))
    geometry = []
    for i, row in enumerate(rows):
        alt = alt_rows.get(i)
        expected_present = row["box"] is not None
        alt_present = alt is not None and alt["box"] is not None
        leak = bool(alt_present and not expected_present)
        mixed = bool(alt_present and expected_present)
        if mixed:
            chosen = None
        elif row["valid"]:
            chosen = row
        elif leak and alt["valid"]:
            chosen = alt
        else:
            chosen = None
        row["opposite_paint"] = leak
        row["mixed_paint"] = mixed
        row["geometry"] = (
            None
            if chosen is None
            else {
                k: chosen[k]
                for k in ("box", "table_xy", "table_matrix", "table_width_px")
            }
        )
        if leak:
            row["opposite_mark_status"] = alt["mark_status"]
        geometry.append(row["geometry"])
    return measured, geometry


def silhouette(sources, frames, color):
    """Repeat registration with a single saturation mask for all paint hues."""
    other, mark = ("blue", "plus") if color == "red" else ("red", "ring")
    data = measure_clip(sources[color], frames, "saturated", mark, sources[other])
    for row, frame in zip(data["frames"], frames, strict=True):
        row["prints_xy"] = enclosed_prints(frame)
    data["summary"]["multiple_prints"] = [
        r["frame"] for r in data["frames"] if len(r["prints_xy"]) > 1
    ]
    return data, [r if r["valid"] else None for r in data["frames"]]


def trajectory(geometry):
    x = np.full(len(geometry), np.nan)
    for i, g in enumerate(geometry):
        if g is not None:
            x[i] = g["table_xy"][0]
    first = x[:8][np.isfinite(x[:8])]
    if len(first) < 4:
        return np.full_like(x, np.nan)
    return x - np.median(first)


def motion_compare(a, b):
    """Compare individually centered trajectories on common frames and lag-12 pairs."""
    x, y = trajectory(a), trajectory(b)
    common = np.isfinite(x) & np.isfinite(y)
    err = x - y
    lag = 12
    pairs = common[lag:] & common[:-lag]
    end = err[-8:][common[-8:]]
    velocity = (err[lag:] - err[:-lag])[pairs] * (24 / lag)
    return dict(
        common_frames=int(common.sum()),
        velocity_pairs=int(pairs.sum()),
        rmse_px=float(np.sqrt(np.mean(err[common] ** 2))) if common.any() else None,
        max_deviation_px=float(np.max(np.abs(err[common]))) if common.any() else None,
        end_delta_px=float(np.median(end)) if len(end) >= 4 else None,
        velocity_rmse_px_s=float(np.sqrt(np.mean(velocity**2)))
        if len(velocity)
        else None,
    )


def trajectory_summary(geometry):
    x = trajectory(geometry)
    first, last = x[:8][np.isfinite(x[:8])], x[-8:][np.isfinite(x[-8:])]
    return dict(
        first_eight_samples=len(first),
        last_eight_samples=len(last),
        end_x_px=float(np.median(last)) if len(last) >= 4 else None,
        x_relative=[[int(i), float(x[i])] for i in np.flatnonzero(np.isfinite(x))],
    )


def paint_area(frames):
    """Flag a possible second footprint even without a second legible print.

    A close-up or a large rotation can also increase the saturated area.
    This is a prompt for inspection on the fixed table, not a box count.
    """
    area = np.array([int(_color(frame, "saturated").sum()) for frame in frames])
    if np.count_nonzero(area[:8]) < 4:
        return None
    reference = float(np.median(area[:8]))
    if reference <= 0:
        return None
    relative = area / reference
    return dict(
        initial_area_px=reference,
        relative=relative.tolist(),
        large_frames=np.flatnonzero(relative > 1.5).tolist(),
    )


def print_shapes(sources, frames):
    """Secondary check for recognizable prints on split or rotated objects.

    Normalize each white component to its own bounding box. This loses
    aspect ratio and placement, so retain the stricter silhouette metrics.
    """

    def normalized(mask):
        return cv2.resize(
            mask.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    ((_, red, _),) = print_regions(sources["red"])
    ((_, blue, _),) = print_regions(sources["blue"])
    plus, ring = normalized(red), normalized(blue)
    rows = []
    for frame in frames:
        marks = []
        for xy, mask, border in print_regions(frame):
            region = normalized(mask)
            a, b = _iou(region, plus), _iou(region, ring)
            shape = "unknown"
            if max(a, b) >= 0.55 and abs(a - b) >= 0.10:
                shape = "plus" if a > b else "ring"
            rb = border[:, 0].astype(np.int16) - border[:, 2]
            marks.append(
                dict(
                    xy=xy,
                    shape=shape,
                    plus_iou=a,
                    ring_iou=b,
                    red_minus_blue=float(np.median(rb)),
                )
            )
        rows.append(marks)
    return rows


def paired_prints(donor, recipient, edited):
    """Best possible per-frame assignment to both controls along the table x axis.

    Sort the two displacements in each frame. This permits free identity
    swaps, so a large error rules out even the optimistic two-path fit.
    """

    def registered(row):
        if row["table_matrix"] is None or not row["prints_xy"]:
            return np.empty(0)
        inv = cv2.invertAffineTransform(np.asarray(row["table_matrix"], dtype=float))
        return np.asarray(row["prints_xy"]) @ inv[0, :2] + inv[0, 2]

    points = [[registered(row) for row in rows] for rows in (donor, recipient, edited)]
    initial, double = [], []
    for f, (a, b, c) in enumerate(zip(*points, strict=True)):
        if len(a) == len(b) == 1:
            if len(c) == 1 and f < 8:
                initial.append([a[0], b[0], c[0]])
            if len(c) == 2:
                double.append(f)
    if len(initial) < 4 or not double:
        return None
    origin = np.median(initial, axis=0)
    controls = np.sort(
        np.array([[points[0][f][0], points[1][f][0]] for f in double]) - origin[:2],
        axis=1,
    )
    copies = np.sort([points[2][f] - origin[2] for f in double], axis=1)
    return dict(
        frames=double,
        pair_rmse_px=float(np.sqrt(np.mean((copies - controls) ** 2))),
        separation_px=(copies[:, 1] - copies[:, 0]).tolist(),
        control_separation_px=(controls[:, 1] - controls[:, 0]).tolist(),
    )


def matched_motion(donor, additive, replacement):
    """Compare both edits to the donor on the same hue-independent observations."""
    if not (len(donor) == len(additive) == len(replacement)):
        raise ValueError("Matched tracks must have equal lengths")
    tracks = []
    for geometry in (donor, additive, replacement):
        tracks.append(
            np.array([np.nan if g is None else g["table_xy"][0] for g in geometry])
        )
    values = np.array(tracks)
    common = np.isfinite(values).all(axis=0)
    initial = common.copy()
    initial[8:] = False
    result = dict(
        common_frames=int(common.sum()),
        initial_common_frames=int(initial.sum()),
        additive_vs_donor_rmse_px=None,
        replacement_vs_donor_rmse_px=None,
    )
    if initial.sum() < 4:
        return result
    centered = values[:, common] - np.median(values[:, initial], axis=1)[:, None]
    for index, key in ((1, "additive"), (2, "replacement")):
        result[f"{key}_vs_donor_rmse_px"] = float(
            np.sqrt(np.mean((centered[index] - centered[0]) ** 2))
        )
    return result


def appearance_pairs(source, recipient_frames, frames, recipient, measured, geometry):
    # Background and drift remain measurable when the paint changes.
    merged = {
        "frames": [
            dict(row, valid=g is not None, **(g or {}))
            for row, g in zip(measured["frames"], geometry, strict=True)
        ]
    }
    pairs = compare_clips(source, recipient_frames, frames, recipient, merged)
    for i, row in enumerate(pairs["frames"]):
        if not row["paired"]:
            continue
        a, b = recipient["frames"][i], merged["frames"][i]
        if (
            measured["frames"][i]["opposite_paint"]
            or measured["frames"][i]["mixed_paint"]
        ):
            row["paint_rgb_mae"] = None
            row["light_delta"] = dict(
                front=None,
                top=None,
                near_background=row["light_delta"]["near_background"],
            )
        mask = (_mask_box(a["box"]) != 0) & (_mask_box(b["box"]) != 0)
        if mask.mean() >= 0.25:
            diff = np.abs(
                recipient_frames[i][mask].astype(float) - frames[i][mask].astype(float)
            )
            row["table_screen_mae"] = float(diff.mean())
        else:
            row["table_screen_mae"] = None
        ma, mb = np.array(a["table_matrix"]), np.array(b["table_matrix"])
        grid = np.array(
            [[x, y, 1] for y in (30, 100, 190, 260) for x in (30, 150, 260, 380, 480)]
        )
        row["table_drift_px"] = float(np.linalg.norm(grid @ (mb - ma).T, axis=1).mean())
    return pairs


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def outer_table(recipient, edited):
    """Fixed strips of this table, including frames with no track or two boxes."""
    rgb, exposure = [], []
    weights = np.array([0.299, 0.587, 0.114])
    rows = np.r_[4:48, 266:284]
    for a, b in zip(recipient, edited, strict=True):
        delta = b[rows].astype(np.int16) - a[rows]
        rgb.append(float(np.abs(delta).mean()))
        exposure.append(abs(float(delta.mean(axis=(0, 1)) @ weights)))
    return dict(frames=len(rgb), rgb_mae=mean(rgb), mean_luma_mae=mean(exposure))


def compact(measured, pairs, geometry):
    rows = measured["frames"]
    p = [r for r in pairs["frames"] if r["paired"]]
    prints = [
        r["centered_mark"]
        for r in rows
        if r["centered_mark"] is not None and not r["mixed_paint"]
    ]
    return dict(
        frames=len(rows),
        geometry_frames=sum(g is not None for g in geometry),
        geometry_coverage=sum(g is not None for g in geometry) / len(rows),
        expected_paint_frames=sum(r["valid"] for r in rows),
        opposite_paint_frames=sum(r["opposite_paint"] for r in rows),
        mixed_paint_frames=sum(r["mixed_paint"] for r in rows),
        mark_iou=mean(r["mark_iou"] for r in rows),
        centered_mark_frames=len(prints),
        centered_mark_matches=sum(r["match"] for r in prints),
        centered_mark_iou=mean(r["iou"] for r in prints),
        centered_mark_offset_px=mean(np.linalg.norm(r["offset_xy"]) for r in prints),
        mark_counts=measured["summary"]["mark_counts"],
        paired_table_frames=len(p),
        paired_appearance_frames=sum(r["paint_rgb_mae"] is not None for r in p),
        light_delta={
            k: mean(r["light_delta"][k] for r in p)
            for k in ("front", "top", "near_background")
        },
        light_mae={
            k: mean(
                abs(r["light_delta"][k]) for r in p if r["light_delta"][k] is not None
            )
            for k in ("front", "top", "near_background")
        },
        table_screen_mae=mean(r["table_screen_mae"] for r in p),
        table_registered_mae=mean(r["table_mae"] for r in p),
        table_drift_px=mean(r["table_drift_px"] for r in p),
        paint_rgb_mae=mean(r["paint_rgb_mae"] for r in p),
    )


def check_pairing(seed, cases, decoder_inputs):
    if len(set(decoder_inputs.values())) != 1:
        raise ValueError(f"Seed {seed} has inconsistent decoder inputs")
    if cases["donor"]["command"] == cases["recipient"]["command"]:
        raise ValueError("Expected opposite commands")
    if cases["donor"]["history"] == cases["recipient"]["history"]:
        raise ValueError("Expected distinct photo histories")
    if len({c["noise"] for c in cases.values()}) != 1:
        raise ValueError(f"Seed {seed} has inconsistent noise")
    for color in ("red", "blue"):
        if (
            len(
                {
                    (c["history"], c["command"])
                    for op, c in cases.items()
                    if COLORS[op] == color
                }
            )
            != 1
        ):
            raise ValueError(f"Seed {seed} has inconsistent {color} history or command")


def measure_cases(root, seed, sources, records, colors, validate):
    """Use one measurement path, with a pairing check specific to the experiment."""
    ops = tuple(colors)
    cases, frames, decoder_inputs = {}, {}, {}
    for op in ops:
        folder = root / f"seed{seed}" / op
        cases[op], frames[op] = read_case(folder, colors[op], records)
        hashes = json.loads((folder / "decoded/hashes.json").read_text())["hashes"]
        decoder_inputs[op] = tuple(hashes[key] for key in ("noise", "cos", "sin"))
    validate(seed, cases, decoder_inputs)
    measured, geometry, neutral, tracks = {}, {}, {}, {}
    for op in ops:
        measured[op], geometry[op] = measure_with_leakage(
            sources, frames[op], colors[op]
        )
        neutral[op], tracks[op] = silhouette(sources, frames[op], colors[op])
    return cases, frames, measured, geometry, neutral, tracks


def score_seed(root, seed, sources, records, ops=OPS):
    colors = {op: COLORS[op] for op in ops}
    cases, frames, measured, geometry, neutral, tracks = measure_cases(
        root, seed, sources, records, colors, check_pairing
    )
    result = {}
    for op in ops:
        pairs = appearance_pairs(
            sources["red"],
            frames["recipient"],
            frames[op],
            measured["recipient"],
            measured[op],
            geometry[op],
        )
        summary = compact(measured[op], pairs, geometry[op])
        summary["outer_table"] = outer_table(frames["recipient"], frames[op])
        summary["motion_vs_donor"] = motion_compare(geometry[op], geometry["donor"])
        summary["motion_vs_recipient"] = motion_compare(
            geometry[op], geometry["recipient"]
        )
        summary["trajectory"] = trajectory_summary(geometry[op])
        alternate = neutral[op]["summary"]
        alternate.pop("x_relative")
        alternate["trajectory"] = trajectory_summary(tracks[op])
        alternate["motion_vs_donor"] = motion_compare(tracks[op], tracks["donor"])
        alternate["centered_mark_matches"] = sum(
            bool(r and r["centered_mark"] and r["centered_mark"]["match"])
            for r in tracks[op]
        )
        alternate["blue_dominant_frames"] = sum(
            bool(r and r.get("red_minus_blue", 0) < -80) for r in tracks[op]
        )
        result[op] = dict(
            case=cases[op],
            summary=summary,
            frames=measured[op]["frames"],
            paired_frames=pairs["frames"],
            silhouette=neutral[op],
        )
    report = dict(seed=seed, operations=result)
    if ops == REPLACEMENT:
        report["paint_area"] = {op: paint_area(frames[op]) for op in ops}
        report["print_shapes"] = {op: print_shapes(sources, frames[op]) for op in ops}
        report["paired_prints"] = {
            op: paired_prints(
                neutral["donor"]["frames"],
                neutral["recipient"]["frames"],
                neutral[op]["frames"],
            )
            for op in ops
            if op not in ("recipient", "donor")
        }
        report["matched_motion"] = {
            f"{additive}_vs_{replacement}": matched_motion(
                tracks["donor"], tracks[additive], tracks[replacement]
            )
            for additive, replacement in (
                ("projected", "replace"),
                ("contrastive", "replace_contrast"),
            )
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--contrastive",
        action="store_true",
        help="Include the sixth, appearance-penalized arm",
    )
    modes.add_argument(
        "--replacement",
        action="store_true",
        help="Score matched additive and replacement edits",
    )
    args = p.parse_args()
    ops = REPLACEMENT if args.replacement else EXTENDED if args.contrastive else OPS
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Duplicate seeds")
    sources, records = read_sources(args.root)
    for seed in args.seeds:
        result = score_seed(args.root, seed, sources, records, ops)
        path = args.root / f"seed{seed}" / "measurements.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            json.dumps(
                dict(
                    seed=seed,
                    summaries={op: result["operations"][op]["summary"] for op in ops},
                    **(
                        {"matched_motion": result["matched_motion"]}
                        if args.replacement
                        else {}
                    ),
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
