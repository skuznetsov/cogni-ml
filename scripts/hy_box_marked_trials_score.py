"""CPU scoring for the block-39 red motion and caption trials."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hy_box_marked_score as base
from hy_box_marked_measure import _color

OPS = (
    "recipient",
    "donor",
    "replace",
    "same_red",
    "aligned",
    "repeat3",
    "caption_only",
    "red_target",
)
NEW = OPS[3:]


def schedules(recipient):
    if recipient not in ("left", "right"):
        raise ValueError("Invalid recipient command")
    opposite = "left" if recipient == "right" else "right"
    original = [recipient] * 8
    switched = [recipient] + [opposite] * 7
    return {
        "same_red": (original, [1]),
        "aligned": (switched, [1]),
        "repeat3": (original, [1, 2, 3]),
        "caption_only": (switched, []),
        "red_target": ([opposite] * 8, []),
    }


def check_pairing(seed, cases, decoder_inputs):
    if set(cases) != set(OPS) or set(decoder_inputs) != set(OPS):
        raise ValueError("Incomplete trial set")
    if len(set(decoder_inputs.values())) != 1:
        raise ValueError("Inconsistent decoder inputs")
    recipient, donor = cases["recipient"], cases["donor"]
    if recipient["command"] != {9017: "left", 35161: "right", 52489: "right"}.get(seed):
        raise ValueError("Unexpected command for this seed")
    expected = schedules(recipient["command"])
    opposite = expected["red_target"][0][0]
    if donor["command"] != opposite or donor["history"] == recipient["history"]:
        raise ValueError("Invalid donor pairing")
    if len({c["noise"] for c in cases.values()}) != 1:
        raise ValueError("Inconsistent noise")
    for op in OPS:
        c = cases[op]
        reference = donor if op == "donor" else recipient
        if (
            c["seed"] != seed
            or c["op"] != op
            or c["reference"] != ("blue" if op == "donor" else "red")
            or c["history"] != reference["history"]
            or c["source"] != reference["source"]
        ):
            raise ValueError(f"Invalid history or source: {op}")
        if op in expected:
            commands, injections = expected[op]
            if (
                c.get("commands") != commands
                or c.get("injections") != injections
                or c["command"] != commands[0]
            ):
                raise ValueError(f"Invalid schedule: {op}")
        elif c["command"] != reference["command"]:
            raise ValueError(f"Invalid command: {op}")


def edge_observations(frames):
    """Record saturated edge contact even when the full silhouette is clipped."""
    result = []
    for frame in frames:
        mask = _color(frame, "saturated")
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        counts = {
            "largest_area": int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
        }
        nb, _, blue, _ = cv2.connectedComponentsWithStats(_color(frame, "blue"))
        counts["blue_area"] = int(blue[1:, cv2.CC_STAT_AREA].max()) if nb > 1 else 0
        for side, strip in (("left", labels[:, :3]), ("right", labels[:, -3:])):
            ids, hits = np.unique(strip, return_counts=True)
            counts[side] = int(
                sum(
                    int(k)
                    for i, k in zip(ids, hits)
                    if i and stats[i, cv2.CC_STAT_AREA] >= 35
                )
            )
        result.append(counts)
    return result


def stop_exit(track, edges):
    """Describe supported endpoints and edge events without filling missing tracks.

    Edge contact followed by no visible track or edge contact is only a possible
    exit. A later track or opposite contact rules out a sustained exit.
    """
    if len(track) != len(edges):
        raise ValueError("Track and edge lengths differ")
    x = np.array([np.nan if g is None else g["table_xy"][0] for g in track])
    relative = base.trajectory(track)
    end = relative[-8:][np.isfinite(relative[-8:])]
    prev = relative[-16:-8][np.isfinite(relative[-16:-8])]
    events = {
        side: [i for i, e in enumerate(edges) if e[side] > 15]
        for side in ("left", "right")
    }
    exits = []
    for side, indices in events.items():
        for i in indices:
            if not np.isfinite(x[i + 1 :]).any() and not any(
                edges[j]["right" if side == "left" else "left"] > 15
                for j in range(i + 1, len(edges))
            ):
                exits.append(dict(side=side, frame=i))
                break
    # A terminal location need not be a stop. Require an unbroken plateau.
    settled = None
    if len(end) == 8:
        outside = ~np.isfinite(relative) | (np.abs(relative - np.median(end)) > 5)
        start = int(np.flatnonzero(outside)[-1]) + 1 if outside.any() else 0
        if len(track) - start >= 8:
            settled = start
    return dict(
        settled_from_frame=settled,
        # At 24 fps a drifting object can still stay within the final band.
        last_half_second_px_s=(
            float((relative[-1] - relative[-13]) * 2)
            if len(relative) >= 13 and np.isfinite(relative[-13:]).all()
            else None
        ),
        last_valid_frame=(
            int(np.flatnonzero(np.isfinite(x))[-1]) if np.isfinite(x).any() else None
        ),
        final_samples=len(end),
        end_x_px=float(np.median(end)) if len(end) >= 4 else None,
        final_step_px=(
            float(np.median(end) - np.median(prev))
            if len(end) >= 4 and len(prev) >= 4
            else None
        ),
        edge_frames=events,
        possible_exits=exits,
    )


def neutral_symbol(frame, matrix, saturation):
    """Post-hoc check for a faded box. Never fill gaps in the silhouette track."""
    if matrix is None:
        return None
    _, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV))
    mask = ((s < saturation) & (v > 105)).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    # Same symbol size bounds as print_regions, without the saturated border.
    candidates = [
        i
        for i, (_, _, w, h, area) in enumerate(stats)
        if i and 24 <= w <= 88 and 28 <= h <= 78 and 395 <= area <= 3350
    ]
    if len(candidates) != 1:
        return None
    i = candidates[0]
    region = (labels == i).astype(np.uint8)
    rim = cv2.dilate(region, np.ones((11, 11), np.uint8)) > region
    inv = cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))
    return dict(
        table_xy=(inv @ np.append(centers[i], 1)).tolist(),
        rim_rgb=np.median(frame[rim], axis=0).tolist(),
    )


def fade_diagnostic(frames, operations, edit="repeat3"):
    """Compare symbol centers only, independently of the main endpoint test."""
    results = {}
    for threshold in (35, 40, 45):
        tracks, summaries = {}, {}
        for op in ("donor", edit):
            rows = operations[op]["silhouette"]["frames"]
            track = [
                neutral_symbol(frame, row["table_matrix"], threshold)
                for frame, row in zip(frames[op], rows, strict=True)
            ]
            tracks[op] = track
            summaries[op] = dict(
                symbols=track,
                trajectory=base.trajectory_summary(track),
                stop_exit=stop_exit(track, operations[op]["edge_observations"]),
            )
        results[threshold] = dict(
            operations=summaries,
            motion=base.motion_compare(tracks[edit], tracks["donor"]),
        )
    return results


def score_seed(root, seed, sources, records):
    colors = {op: "blue" if op == "donor" else "red" for op in OPS}
    cases, frames, measured, geometry, neutral, tracks = base.measure_cases(
        root, seed, sources, records, colors, check_pairing
    )
    result = {}
    for op in OPS:
        pairs = base.appearance_pairs(
            sources["red"],
            frames["recipient"],
            frames[op],
            measured["recipient"],
            measured[op],
            geometry[op],
        )
        summary = base.compact(measured[op], pairs, geometry[op])
        summary["outer_table"] = base.outer_table(frames["recipient"], frames[op])
        summary["trajectory"] = base.trajectory_summary(tracks[op])
        for ref in ("recipient", "donor", "red_target"):
            summary[f"motion_vs_{ref}"] = base.motion_compare(tracks[op], tracks[ref])
        edges = edge_observations(frames[op])
        summary["stop_exit"] = stop_exit(tracks[op], edges)
        summary["multiple_print_frames"] = neutral[op]["summary"]["multiple_prints"]
        result[op] = dict(
            case=cases[op],
            summary=summary,
            frames=measured[op]["frames"],
            silhouette=neutral[op],
            paired_frames=pairs["frames"],
            edge_observations=edges,
        )
    comparisons = {}
    for left, right in [("replace", op) for op in NEW] + [("caption_only", "aligned")]:
        matched = base.matched_motion(tracks["donor"], tracks[left], tracks[right])
        comparisons[f"{left}_vs_{right}"] = dict(
            common_frames=matched["common_frames"],
            initial_common_frames=matched["initial_common_frames"],
            rmse_vs_donor_px={
                left: matched["additive_vs_donor_rmse_px"],
                right: matched["replacement_vs_donor_rmse_px"],
            },
        )
    report = dict(
        seed=seed,
        operations=result,
        matched_motion=comparisons,
        paint_area={op: base.paint_area(frames[op]) for op in OPS},
        print_shapes={op: base.print_shapes(sources, frames[op]) for op in OPS},
        paired_prints={
            op: base.paired_prints(
                neutral["donor"]["frames"],
                neutral["recipient"]["frames"],
                neutral[op]["frames"],
            )
            for op in OPS
            if op not in ("donor", "recipient")
        },
    )
    if seed == 9017:
        report["fade_diagnostic"] = fade_diagnostic(frames, result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    sources, records = base.read_sources(args.root)
    for seed in args.seeds:
        report = score_seed(args.root, seed, sources, records)
        path = args.root / f"seed{seed}" / "trial_measurements.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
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
