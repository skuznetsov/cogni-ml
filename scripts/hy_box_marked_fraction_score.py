"""CPU scoring for the fractional third-step motion intervention."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hy_box_marked_score as base
import hy_box_marked_timing_score as timing
from hy_box_marked_doses import FRACTIONS, UPPER_FRACTIONS


def dose_layout(upper=False):
    """Return the selected fractions and operation lists without changing globals."""
    fractions = (
        {"frac75": FRACTIONS["frac75"], **UPPER_FRACTIONS} if upper else dict(FRACTIONS)
    )
    ops = ("donor", "recipient", "replace", "step12", "repeat3", *fractions)
    edits = ("replace", "step12", "repeat3", *fractions)
    dose = ("step12", *fractions, "repeat3")
    return fractions, ops, edits, dose


_, OPS, EDITS, DOSE = dose_layout()


def check_pairing(seed, cases, decoder_inputs, fractions=FRACTIONS):
    schedules = {"step12": [1, 2], "repeat3": [1, 2, 3]}
    schedules.update({op: [1, 2, 3] for op in fractions})
    timing.check_schedules(seed, cases, decoder_inputs, schedules)
    for op, case in cases.items():
        if case.get("third_strength") != fractions.get(op):
            raise ValueError(f"Invalid third strength: {op}")


def check_trial_receipts(root, seed, fractions=FRACTIONS):
    """Check the producer's per-step receipts before interpreting fractions."""

    def receipt(op):
        # Reused arms may point to a previous experiment. Read their own receipts.
        path = (root / f"seed{seed}" / op).resolve(strict=True).parent.parent
        return json.loads((path / "trials" / f"seed{seed}" / f"{op}.json").read_text())

    full, zero = receipt("repeat3"), receipt("step12")
    if full["basis"] != zero["basis"]:
        raise ValueError("Inconsistent control basis")
    for name, record, steps in (
        ("repeat3", full, {"1", "2", "3"}),
        ("step12", zero, {"1", "2"}),
    ):
        if set(record["injections"]) != steps or any(
            entry.get("donor") != "donor" for entry in record["injections"].values()
        ):
            raise ValueError(f"Invalid control schedule: {name}")
    third_input = None
    swaps = set()
    for op, strength in fractions.items():
        record = receipt(op)
        injections = record["injections"]
        if record["basis"] != full["basis"] or set(injections) != {"1", "2", "3"}:
            raise ValueError(f"Invalid receipt schedule: {op}")
        for step, expected in (("1", 1.0), ("2", 1.0), ("3", strength)):
            entry = injections[step]
            if entry.get("strength") != expected or entry.get("donor") != "donor":
                raise ValueError(f"Invalid receipt strength or donor: {op} step {step}")
            error = entry.get("relative_coordinate_error")
            if not isinstance(error, (int, float)) or not 0 <= error <= 0.05:
                raise ValueError(f"Invalid coordinate error: {op} step {step}")
        for step in ("1", "2"):
            digest = injections[step]["injected_sha256"]
            if (
                digest != full["injections"][step]["injected_sha256"]
                or digest != zero["injections"][step]["injected_sha256"]
            ):
                raise ValueError(f"Unmatched control injection: {op} step {step}")
        third = injections["3"]
        if third["full_sha256"] != full["injections"]["3"]["injected_sha256"]:
            raise ValueError(f"Unmatched full third injection: {op}")
        if third_input is not None and third["input_sha256"] != third_input:
            raise ValueError(f"Unmatched third input: {op}")
        third_input = third["input_sha256"]
        swaps.add(third["injected_sha256"])
    if (
        len(swaps | {third_input, full["injections"]["3"]["injected_sha256"]})
        != len(fractions) + 2
    ):
        raise ValueError("Third-step interventions are not distinct")


def common_motion(tracks, silhouettes, edits=DOSE):
    """Compare path and lag-12 velocity on identical, unambiguous observations."""
    names = ("donor", *edits)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate track")
    if (
        len({len(tracks[op]) for op in names} | {len(silhouettes[op]) for op in names})
        != 1
    ):
        raise ValueError("Tracks must have equal lengths")
    values = np.array(
        [
            [
                np.nan if g is None or len(s["prints_xy"]) > 1 else g["table_xy"][0]
                for g, s in zip(tracks[op], silhouettes[op], strict=True)
            ]
            for op in names
        ]
    )
    common = np.isfinite(values).all(axis=0)
    initial = common.copy()
    initial[8:] = False
    lag = 12
    # Do not bridge a split, a missed observation or clipping at either edge.
    pairs = np.array(
        [common[i : i + lag + 1].all() for i in range(len(common) - lag)], dtype=bool
    )
    result = dict(
        common_frames=int(common.sum()),
        initial_common_frames=int(initial.sum()),
        frame_indices=np.flatnonzero(common).tolist(),
        velocity_start_indices=np.flatnonzero(pairs).tolist(),
        rmse_vs_donor_px=dict.fromkeys(edits),
        velocity_rmse_vs_donor_px_s=dict.fromkeys(edits),
    )
    if initial.sum() < 4:
        return result
    centered = values - np.median(values[:, initial], axis=1)[:, None]
    errors = centered[1:] - centered[0]
    for op, error in zip(edits, errors, strict=True):
        result["rmse_vs_donor_px"][op] = float(np.sqrt(np.mean(error[common] ** 2)))
        if pairs.any():
            velocity = (error[lag:] - error[:-lag])[pairs] * (24 / lag)
            result["velocity_rmse_vs_donor_px_s"][op] = float(
                np.sqrt(np.mean(velocity**2))
            )
    return result


def extra_patches(frames):
    """Flag small enclosed holes in the paint for review, not object counts.

    The known 35161 side badge can be smaller and dimmer than a full print.
    Discard regions open to the table and check sensitivity to saturation.
    """
    flagged = {s: [] for s in (75, 85, 95)}
    for i, frame in enumerate(frames):
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        height, width = frame.shape[:2]
        for threshold, indices in flagged.items():
            unpainted = (hsv[..., 1] < threshold) | (hsv[..., 2] < 45)
            _, _, stats, _ = cv2.connectedComponentsWithStats(
                unpainted.astype(np.uint8)
            )
            enclosed = sum(
                1
                for x, y, w, h, area in stats[1:]
                if min(x, y, width - x - w, height - y - h) > 1
                and min(w, h) >= 8
                and area >= 100
            )
            if enclosed > 1:
                indices.append(i)
    return dict(
        frames_by_threshold=flagged,
        all_thresholds=sorted(set.intersection(*(set(v) for v in flagged.values()))),
    )


def print_holes(frames):
    """Largest hole inside a single white print, in native pixels per frame."""
    areas = []
    for frame in frames:
        marks = base.print_regions(frame)
        if len(marks) != 1:
            areas.append(None)
            continue
        _, mask, _ = marks[0]
        # Fill from outside the bounding box so open grooves do not count.
        holes = np.pad((~mask).astype(np.uint8), 1, constant_values=1)
        cv2.floodFill(holes, None, (0, 0), 0, flags=4)
        _, _, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
        areas.append(int(max(stats[1:, cv2.CC_STAT_AREA], default=0)))
    return areas


def latent_response(samples, fractions=FRACTIONS):
    """Measure distance from linear interpolation of the final Euler latents."""
    dose = ("step12", *fractions, "repeat3")
    arrays = {op: np.asarray(samples[op], dtype=np.float64) for op in dose}
    if len({x.shape for x in arrays.values()}) != 1:
        raise ValueError("Mismatched final latent shapes")
    start = arrays["step12"]
    delta = arrays["repeat3"] - start
    energy = np.sum(delta**2)
    if not energy > 0:
        raise ValueError("Degenerate latent controls")
    result = {}
    for op, strength in fractions.items():
        observed = arrays[op] - start
        result[op] = dict(
            projection=float(np.sum(observed * delta) / energy),
            interpolation_error=float(
                np.linalg.norm(observed - strength * delta) / np.sqrt(energy)
            ),
        )
    return result


def score_seed(root, seed, sources, records, *, upper=False):
    fractions, ops, edits, dose = dose_layout(upper)
    check_trial_receipts(root, seed, fractions)

    def validate(seed, cases, inputs):
        check_pairing(seed, cases, inputs, fractions)

    report, tracks, frames = timing.measure_schedules(
        root, seed, sources, records, ops, edits, validate, dose
    )
    silhouettes = {
        op: data["silhouette"]["frames"] for op, data in report["operations"].items()
    }
    comparisons = {"all_doses": common_motion(tracks, silhouettes, dose)}
    comparisons.update(
        {
            f"step12_vs_{op}": common_motion(tracks, silhouettes, ("step12", op))
            for op in (*fractions, "repeat3")
        }
    )
    if upper:
        report["print_hole_px"] = {op: print_holes(frames[op]) for op in ops}
        comparisons.update(
            {
                f"frac75_vs_{op}": common_motion(tracks, silhouettes, ("frac75", op))
                for op in UPPER_FRACTIONS
            }
        )
        # The 100% control may lose its silhouette. Keep the candidate comparison
        # on shared frames that do not depend on that control.
        comparisons["candidates_vs_frac75_and_step12"] = common_motion(
            tracks, silhouettes, ("step12", *fractions)
        )
    report["matched_motion"] = comparisons
    report["latent_response"] = latent_response(
        {
            op: np.load(root / f"seed{seed}" / op / "sample.npy", allow_pickle=False)
            for op in dose
        },
        fractions,
    )
    report["extra_patches"] = {op: extra_patches(frames[op]) for op in ops}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument(
        "--upper", action="store_true", help="Score the upper-range experiment"
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(
        timing.SEEDS
    ):
        parser.error("Expected distinct supported seeds")
    sources, records = base.read_sources(args.root)
    _, ops, _, _ = dose_layout(args.upper)
    for seed in args.seeds:
        report = score_seed(args.root, seed, sources, records, upper=args.upper)
        path = args.root / f"seed{seed}" / "fraction_measurements.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            json.dumps(
                dict(
                    seed=seed,
                    summaries={op: report["operations"][op]["summary"] for op in ops},
                    matched_motion=report["matched_motion"],
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
