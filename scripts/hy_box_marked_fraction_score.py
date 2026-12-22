"""CPU scoring for the fractional third-step motion intervention."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hy_box_marked_score as base
import hy_box_marked_timing_score as timing

FRACTIONS = {"frac25": 0.25, "frac50": 0.5, "frac75": 0.75}
OPS = ("donor", "recipient", "replace", "step12", "repeat3", *FRACTIONS)
EDITS = ("replace", "step12", "repeat3", *FRACTIONS)
DOSE = ("step12", *FRACTIONS, "repeat3")


def check_pairing(seed, cases, decoder_inputs):
    schedules = {"step12": [1, 2], "repeat3": [1, 2, 3]}
    schedules.update({op: [1, 2, 3] for op in FRACTIONS})
    timing.check_schedules(seed, cases, decoder_inputs, schedules)
    for op, case in cases.items():
        if case.get("third_strength") != FRACTIONS.get(op):
            raise ValueError(f"Invalid third strength: {op}")


def check_trial_receipts(root, seed):
    """Check the producer's per-step receipts before interpreting fractions."""

    def control(op):
        path = (root / f"seed{seed}" / op).resolve(strict=True).parent.parent
        return json.loads((path / "trials" / f"seed{seed}" / f"{op}.json").read_text())

    full, zero = control("repeat3"), control("step12")
    if full["basis"] != zero["basis"]:
        raise ValueError("Inconsistent control basis")
    third_input = None
    swaps = set()
    for op, strength in FRACTIONS.items():
        record = json.loads(
            (root / "trials" / f"seed{seed}" / f"{op}.json").read_text()
        )
        injections = record["injections"]
        if record["basis"] != full["basis"] or set(injections) != {"1", "2", "3"}:
            raise ValueError(f"Invalid receipt schedule: {op}")
        for step, expected in (("1", 1.0), ("2", 1.0), ("3", strength)):
            entry = injections[step]
            if entry.get("strength") != expected or entry.get("donor") != "donor":
                raise ValueError(f"Invalid receipt strength or donor: {op} step {step}")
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
    if len(swaps | {third_input, full["injections"]["3"]["injected_sha256"]}) != 5:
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


def latent_response(samples):
    """Measure distance from linear interpolation of the final Euler latents."""
    arrays = {op: np.asarray(samples[op], dtype=np.float64) for op in DOSE}
    if len({x.shape for x in arrays.values()}) != 1:
        raise ValueError("Mismatched final latent shapes")
    start = arrays["step12"]
    delta = arrays["repeat3"] - start
    energy = np.sum(delta**2)
    if not energy > 0:
        raise ValueError("Degenerate latent controls")
    result = {}
    for op, strength in FRACTIONS.items():
        observed = arrays[op] - start
        result[op] = dict(
            projection=float(np.sum(observed * delta) / energy),
            interpolation_error=float(
                np.linalg.norm(observed - strength * delta) / np.sqrt(energy)
            ),
        )
    return result


def score_seed(root, seed, sources, records):
    check_trial_receipts(root, seed)
    report, tracks, frames = timing.measure_schedules(
        root, seed, sources, records, OPS, EDITS, check_pairing, DOSE
    )
    silhouettes = {
        op: data["silhouette"]["frames"] for op, data in report["operations"].items()
    }
    comparisons = {"all_doses": common_motion(tracks, silhouettes)}
    comparisons.update(
        {
            f"step12_vs_{op}": common_motion(tracks, silhouettes, ("step12", op))
            for op in (*FRACTIONS, "repeat3")
        }
    )
    report["matched_motion"] = comparisons
    report["latent_response"] = latent_response(
        {
            op: np.load(root / f"seed{seed}" / op / "sample.npy", allow_pickle=False)
            for op in DOSE
        }
    )
    report["extra_patches"] = {op: extra_patches(frames[op]) for op in OPS}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(
        timing.SEEDS
    ):
        parser.error("Expected distinct supported seeds")
    sources, records = base.read_sources(args.root)
    for seed in args.seeds:
        report = score_seed(args.root, seed, sources, records)
        path = args.root / f"seed{seed}" / "fraction_measurements.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            json.dumps(
                dict(
                    seed=seed,
                    summaries={op: report["operations"][op]["summary"] for op in OPS},
                    matched_motion=report["matched_motion"],
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
