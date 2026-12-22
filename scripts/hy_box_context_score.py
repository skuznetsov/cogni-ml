"""CPU scoring for the shifted T0 context experiment.

Positions are registered to each source table. Missing, clipped and ambiguous
observations are censored. Component flags cannot exclude coincident copies.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import hy_box_marked_score as base
from hy_box_marked_measure import (
    TableTracker,
    _color,
    _iou,
    _mask_box,
    _registered,
    print_regions,
)
from hy_box_marked_trials_score import edge_observations, stop_exit

OPS = ("donor", "plain", "context")
SEEDS = (9017, 35161, 52489)


def components(frame):
    mask = _color(frame, "saturated")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    items = []
    for i in sorted(range(1, len(stats)), key=lambda j: -stats[j, cv2.CC_STAT_AREA]):
        x, y, w, h, area = map(int, stats[i])
        if area < 35:
            continue
        pix = frame[labels == i].astype(np.int16)
        items.append(
            dict(
                box=[x, y, w, h],
                area=area,
                clipped=x <= 1 or y <= 1 or x + w >= 511 or y + h >= 287,
                red_minus_blue=float(np.median(pix[:, 0] - pix[:, 2])),
            )
        )
    return items


def normalized(mask):
    return cv2.resize(
        mask.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST
    ).astype(bool)


def templates(sources):
    result = {}
    for color, source in sources.items():
        regions = print_regions(source)
        if len(regions) != 1:
            raise ValueError(f"Expected one source print: {color}")
        result[color] = normalized(regions[0][1])
    return result


def narrow_marks(frame, box):
    """Post-hoc side-face flags for this fixture, independent of motion tracking.

    The normal front-print search rejects features narrower than 24 px.
    Inspect smaller light islands inside the outer fifth of the silhouette.
    A bright reflection can trigger this check, so review flagged frames.
    """
    if box is None:
        return []
    x, y, w, h = box
    hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_RGB2HSV)
    light = (hsv[..., 1] < 85) & (hsv[..., 2] > 105)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(light.astype(np.uint8))
    hits = []
    for j in range(1, n):
        left, top, width, height, area = map(int, stats[j])
        cx, cy = centers[j]
        if not (
            3 <= width < 24
            and 16 <= height <= 78
            and area >= 40
            and min(cx, w - cx) <= 0.2 * w
            and 0.25 * h <= cy <= 0.85 * h
            and left > 0
            and left + width < w
        ):
            continue
        region = labels == j
        rim = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > region
        if (hsv[..., 1][rim] > 90).mean() >= 0.75:
            hits.append([x + left, y + top, width, height])
    return hits


def measure(source, frames, shapes, color):
    src = components(source)
    if not src or src[0]["clipped"]:
        raise ValueError("Invalid source silhouette")
    refbox = src[0]["box"]
    tracker = TableTracker(source, refbox)
    rows = []
    for index, frame in enumerate(frames):
        comps = components(frame)
        largest = comps[0] if comps else None
        second = comps[1]["area"] if len(comps) > 1 else 0
        duplicate = bool(largest and second >= max(100, 0.22 * largest["area"]))
        box = largest["box"] if largest else None
        mat = tracker.register(frame, box)
        reason = None
        if not largest:
            reason = "missing"
        elif duplicate:
            reason = "multiple_or_fragmented"
        elif largest["clipped"]:
            reason = "clipped"
        elif not (
            0.65 <= box[2] / refbox[2] <= 1.4 and 0.65 <= box[3] / refbox[3] <= 1.4
        ):
            reason = "size"
        elif mat is None:
            reason = "table_unregistered"
        xy = None
        if reason is None:
            x, y, w, h = box
            inv = cv2.invertAffineTransform(mat)
            xy = (inv @ [x + w / 2, y + h / 2, 1]).tolist()
        marks = []
        for center, mask, border in print_regions(frame):
            n = normalized(mask)
            scores = {c: _iou(n, template) for c, template in shapes.items()}
            best = max(scores, key=scores.get)
            other = "blue" if best == "red" else "red"
            shape = (
                ("plus" if best == "red" else "ring")
                if (scores[best] >= 0.55 and scores[best] >= scores[other] + 0.10)
                else "ambiguous"
            )
            pix = border.astype(np.int16)
            marks.append(
                dict(
                    xy=center,
                    shape=shape,
                    plus_iou=scores["red"],
                    ring_iou=scores["blue"],
                    red_minus_blue=float(np.median(pix[:, 0] - pix[:, 2])),
                )
            )
        if len(marks) > 1 and reason is None:
            xy, reason = None, "multiple_prints"
        rows.append(
            dict(
                frame=index,
                table_xy=xy,
                reason=reason,
                box=box,
                table_matrix=mat.tolist() if mat is not None else None,
                components=comps,
                largest_area=largest["area"] if largest else 0,
                second_area=second,
                duplicate_component=duplicate,
                multiple_prints=len(marks) > 1,
                narrow_marks=narrow_marks(frame, box),
                prints=marks,
                expected_color=bool(
                    largest
                    and (
                        largest["red_minus_blue"] > 40
                        if color == "red"
                        else largest["red_minus_blue"] < -40
                    )
                ),
            )
        )
    return rows, refbox


def track(rows):
    return [
        dict(table_xy=r["table_xy"]) if r["table_xy"] is not None else None
        for r in rows
    ]


def mark_track(rows, symbol):
    """Track a single recognized print as a check on silhouette width changes."""
    centers = []
    for r in rows:
        marks = r["prints"]
        xy = None
        if (
            r["table_xy"] is not None
            and len(marks) == 1
            and marks[0]["shape"] == symbol
        ):
            inv = cv2.invertAffineTransform(np.asarray(r["table_matrix"], np.float64))
            xy = (inv @ [*marks[0]["xy"], 1]).tolist()
        centers.append(dict(table_xy=xy))
    return centers


def matched_motion(rows_by_op, lag=12, ops=OPS):
    arrays = np.array(
        [
            [
                r["table_xy"][0] if r["table_xy"] is not None else np.nan
                for r in rows_by_op[op]
            ]
            for op in ops
        ]
    )
    common = np.isfinite(arrays).all(axis=0)
    initial = np.flatnonzero(common[:8])
    windows = [i for i in range(lag, arrays.shape[1]) if common[i - lag : i + 1].all()]
    out = dict(
        common_frames=np.flatnonzero(common).tolist(),
        initial_frames=initial.tolist(),
        velocity_end_frames=windows,
        lag_frames=lag,
        fps=24,
        operations={},
    )
    if len(initial) < 4:
        return out
    centered = arrays - np.median(arrays[:, initial], axis=1)[:, None]
    velocity = np.array(
        [(arrays[:, i] - arrays[:, i - lag]) * 24 / lag for i in windows]
    ).T
    for j, op in enumerate(ops):
        err = centered[j, common] - centered[0, common]
        ve = velocity[j] - velocity[0] if windows else np.array([])
        out["operations"][op] = dict(
            x_relative_px=[
                [int(i), float(centered[j, i])] for i in np.flatnonzero(common)
            ],
            signed_velocity_px_s=velocity[j].tolist() if windows else [],
            path_rmse_px=float(np.sqrt(np.mean(err**2))),
            velocity_rmse_px_s=float(np.sqrt(np.mean(ve**2))) if windows else None,
        )
    return out


def background(source, frames, rows, refbox):
    values = []
    for frame, row in zip(frames, rows, strict=True):
        # A second footprint may contaminate the registered table.
        if row["duplicate_component"] or row["multiple_prints"] or row["box"] is None:
            values.append(None)
            continue
        aligned, support = _registered(frame, row["box"], row["table_matrix"])
        if aligned is None:
            values.append(None)
            continue
        keep = support & _mask_box(refbox).astype(bool)
        if keep.mean() < 0.25:
            values.append(None)
            continue
        diff = np.abs(aligned.astype(np.float32) - source.astype(np.float32))[keep]
        values.append(
            dict(
                support=float(keep.mean()),
                mae=float(diff.mean()),
                fraction_over_10=float((diff.mean(axis=1) > 10).mean()),
            )
        )
    return values


def paired_background(frames, rows, refboxes, ops=OPS):
    """Compare all arms on the same registered background pixels per frame."""
    outside = np.logical_and.reduce([_mask_box(b).astype(bool) for b in refboxes])
    result = []
    for i in range(len(rows["donor"])):
        aligned, masks = {}, [outside]
        for op in ops:
            row = rows[op][i]
            if (
                row["duplicate_component"]
                or row["multiple_prints"]
                or row["box"] is None
            ):
                break
            image, support = _registered(frames[op][i], row["box"], row["table_matrix"])
            if image is None:
                break
            aligned[op] = image
            masks.append(support)
        keep = np.logical_and.reduce(masks)
        if len(aligned) != len(ops) or keep.mean() < 0.25:
            result.append(None)
            continue
        donor = aligned["donor"][keep].astype(np.float32)
        result.append(
            dict(
                support=float(keep.mean()),
                mae_vs_donor={
                    op: float(
                        np.abs(aligned[op][keep].astype(np.float32) - donor).mean()
                    )
                    for op in ops[1:]
                },
            )
        )
    return result


def check_pairing(seed, cases, decoder_inputs):
    if set(cases) != set(OPS) or set(decoder_inputs) != set(OPS):
        raise ValueError("Incomplete context experiment")
    if len(set(decoder_inputs.values())) != 1:
        raise ValueError("Inconsistent decoder inputs")
    donor, plain, context = (cases[op] for op in OPS)
    if (
        donor["command"] != ("right" if seed == 9017 else "left")
        or donor["command"] == plain["command"]
        or donor["history"] == plain["history"]
        or len({c["noise"] for c in cases.values()}) != 1
    ):
        raise ValueError("Invalid donor pairing")
    for op in ("plain", "context"):
        case = cases[op]
        if (
            case["history"] != plain["history"]
            or case["source"] != plain["source"]
            or case["command"] != plain["command"]
            or case.get("commands") != [plain["command"]] * 8
            or case.get("injections") != [1, 2, 3]
            or case.get("third_strength") != 0.875
        ):
            raise ValueError(f"Invalid red schedule: {op}")
    if "commands" in donor or "injections" in donor:
        raise ValueError("Unexpected donor schedule")


def audit_intervention(probe, blue, red, cases):
    """Tie the norm report to the decoded run, including the matched prefix."""
    if probe["seed"] != cases["plain"]["seed"]:
        raise ValueError("Mismatched probe")
    for op, case in cases.items():
        run = blue if op == "donor" else red
        arm = run["arms"][op]
        if (
            any(run[k] != case[k] for k in ("seed", "noise", "source", "history"))
            or len(arm["steps"]) != 8
            or arm["steps"][-1]["sha256"] != case["sha256"]
            or arm["sha256"] != case["sha256"]
        ):
            raise ValueError("Unmatched decoded trajectory")
    edits = probe["injections"]
    for step in (1, 2):
        if edits["plain"][str(step)] != edits["context"][str(step)] or any(
            red["arms"][op]["steps"][step - 1]["sha256"]
            != probe["euler_prefix"][str(step)]
            for op in ("plain", "context")
        ):
            raise ValueError("Different two-step prefixes")
    n = probe["norm_match"]
    if (
        not (0 < n["plain_norm"] < np.inf and 0 < n["context_norm"] < np.inf)
        or abs(n["context_norm"] / n["plain_norm"] - 1) > 1e-4
        or n["control_sha256"] != edits["plain"]["3"]["injected_sha256"]
        or edits["context"]["3"]["input_sha256"] != edits["plain"]["3"]["input_sha256"]
        or probe["x3"] != blue["arms"]["donor"]["steps"][1]["sha256"]
    ):
        raise ValueError("Unmatched third-step intervention")
    return n


def score_seed(root, seed, sources, records, shapes):
    cases, frames, decoder_inputs = {}, {}, {}
    for op in OPS:
        folder = root / f"seed{seed}" / op
        color = "blue" if op == "donor" else "red"
        cases[op], frames[op] = base.read_case(folder, color, records)
        receipt = json.loads((folder / "decoded" / "hashes.json").read_text())
        decoder_inputs[op] = tuple(
            receipt["hashes"][k] for k in ("noise", "cos", "sin")
        )
    check_pairing(seed, cases, decoder_inputs)
    folder = root / "red" / f"seed{seed}"
    probe = json.loads((folder / "probe.json").read_text())
    norm = audit_intervention(
        probe,
        json.loads((root / "blue" / f"seed{seed}" / "run.json").read_text()),
        json.loads((folder / "run.json").read_text()),
        cases,
    )
    return dict(
        seed=seed,
        norm_match=norm,
        state_diagnostics=probe["shifted"],
        **compare(cases, frames, sources, shapes),
    )


def compare(cases, frames, sources, shapes, ops=OPS):
    """Use the same detectors and common time windows for every arm."""
    operations, all_rows, centers, refboxes = {}, {}, {}, []
    for op in ops:
        color = "blue" if op == "donor" else "red"
        rows, refbox = measure(sources[color], frames[op], shapes, color)
        refboxes.append(refbox)
        edges = edge_observations(frames[op])
        endpoint = stop_exit(track(rows), edges)
        speed = endpoint["last_half_second_px_s"]
        endpoint["classification"] = (
            "possible_exit"
            if endpoint["possible_exits"]
            else (
                "censored"
                if speed is None
                else (
                    "still_moving"
                    if abs(speed) > 5
                    else (
                        "settled"
                        if endpoint["settled_from_frame"] is not None
                        else "unresolved"
                    )
                )
            )
        )
        bg = background(sources[color], frames[op], rows, refbox)
        valid_bg = [v["mae"] for v in bg if v is not None]
        marks = [m["shape"] for r in rows for m in r["prints"]]
        visible = [r for r in rows if r["table_xy"] is not None]
        first = [r["table_xy"][0] for r in visible if r["frame"] < 8]
        symbol = "ring" if color == "blue" else "plus"
        centers[op] = mark_track(rows, symbol)

        def intact(row):
            return len(row["prints"]) == 1 and row["prints"][0]["shape"] == symbol

        reasons = sorted({r["reason"] for r in rows if r["reason"]})
        summary = dict(
            reference_x_px=refbox[0] + refbox[2] / 2,
            initial_x_px=float(np.median(first)) if len(first) >= 4 else None,
            intact_on_valid=sum(intact(r) for r in visible),
            color_on_valid=sum(r["expected_color"] for r in visible),
            intact_frames=sum(intact(r) for r in rows),
            frames=len(rows),
            valid=sum(r["table_xy"] is not None for r in rows),
            censored_reasons={
                reason: sum(r["reason"] == reason for r in rows) for reason in reasons
            },
            duplicate_component_frames=[
                r["frame"] for r in rows if r["duplicate_component"]
            ],
            multiple_print_frames=[r["frame"] for r in rows if r["multiple_prints"]],
            narrow_mark_frames=[r["frame"] for r in rows if r["narrow_marks"]],
            expected_color_frames=sum(r["expected_color"] for r in rows),
            print_counts={s: marks.count(s) for s in ("plus", "ring", "ambiguous")},
            no_scored_print_frames=sum(not r["prints"] for r in rows),
            background_mae=float(np.mean(valid_bg)) if valid_bg else None,
            stop_exit=endpoint,
            print_stop_exit=stop_exit(track(centers[op]), edges),
        )
        all_rows[op] = rows
        operations[op] = dict(
            case=cases[op],
            summary=summary,
            frames=rows,
            edge_observations=edges,
            background=bg,
        )
    return dict(
        operations=operations,
        matched_motion=matched_motion(all_rows, ops=ops),
        matched_print_motion=matched_motion(centers, ops=ops),
        paired_background=paired_background(frames, all_rows, refboxes, ops=ops),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(SEEDS):
        parser.error("Expected distinct supported seeds")
    sources, records = base.read_sources(args.root)
    shapes = templates(sources)
    for seed in args.seeds:
        report = score_seed(args.root, seed, sources, records, shapes)
        (args.root / f"seed{seed}" / "context_measurements.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            json.dumps(
                dict(
                    seed=seed,
                    summaries={op: report["operations"][op]["summary"] for op in OPS},
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
