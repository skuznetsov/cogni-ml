"""Score rejection against matched timing and fraction controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import hy_box_marked_fraction_score as fraction
import hy_box_marked_score as base
import hy_box_marked_timing_score as timing
import hy_box_marked_trials_score as trials

OPS = ("donor", "recipient", "replace", "step12", "frac8750", "reject")
EDITS = ("step12", "frac8750", "reject")


def check_pairing(seed, cases, inputs):
    timing.check_schedules(
        seed,
        cases,
        inputs,
        {
            "step12": [1, 2],
            "frac8750": [1, 2, 3],
            "reject": [1, 2, 3],
        },
    )
    if any(cases[op].get("third_strength") != 0.875 for op in ("frac8750", "reject")):
        raise ValueError("Invalid third strength")


def check_receipts(root, seed):
    def receipt(op):
        origin = (root / f"seed{seed}" / op).resolve(strict=True).parent.parent
        return json.loads(
            (origin / "trials" / f"seed{seed}" / f"{op}.json").read_text()
        )

    first_steps = None
    for op in EDITS:
        folder = (root / f"seed{seed}" / op).resolve(strict=True)
        run = json.loads(
            (folder.parent.parent / "trials" / f"seed{seed}" / "run.json").read_text()
        )
        case = json.loads((root / f"seed{seed}" / op / "case.json").read_text())
        arm = run["arms"][op]
        if (
            run["seed"] != seed
            or any(run[k] != case[k] for k in ("source", "history", "noise"))
            or arm["noise"] != run["noise"]
            or arm["commands"] != case["commands"]
            or len(arm["steps"]) != 8
            or arm["sha256"] != arm["steps"][-1]["sha256"]
            or arm["sha256"] != case["sha256"]
        ):
            raise ValueError(f"Run and case mismatch: {op}")
        prefix = [step["sha256"] for step in arm["steps"][:2]]
        if first_steps is not None and prefix != first_steps:
            raise ValueError(f"Unmatched Euler prefix: {op}")
        first_steps = prefix
    zero, frac, reject = (receipt(op) for op in EDITS)
    if not zero["basis"] == frac["basis"] == reject["basis"]:
        raise ValueError("Unmatched basis")
    for name, record, steps in (
        ("step12", zero, {"1", "2"}),
        ("frac8750", frac, {"1", "2", "3"}),
        ("reject", reject, {"1", "2", "3"}),
    ):
        inj = record["injections"]
        if set(inj) != steps or any(e.get("donor") != "donor" for e in inj.values()):
            raise ValueError(f"Invalid schedule: {name}")
        for step in ("1", "2"):
            if (
                inj[step]["injected_sha256"]
                != zero["injections"][step]["injected_sha256"]
            ):
                raise ValueError(f"Unmatched injection: {name} step {step}")
    f, r = frac["injections"]["3"], reject["injections"]["3"]
    if any(e.get("strength") != 0.875 for e in (f, r)):
        raise ValueError("Invalid strength")
    if f["input_sha256"] != r["input_sha256"] or f["full_sha256"] != r["full_sha256"]:
        raise ValueError("Unmatched third input or full donor")
    if r.get("unfiltered_sha256") != f["injected_sha256"]:
        raise ValueError("Unmatched unfiltered intervention")
    if r["injected_sha256"] in {
        f["injected_sha256"],
        r["input_sha256"],
        r["full_sha256"],
    }:
        raise ValueError("Rejection is not distinct")
    for entry in (f, r):
        err = entry.get("relative_coordinate_error")
        if not isinstance(err, (float, int)) or not 0 <= err <= 0.05:
            raise ValueError("Invalid coordinate error")
    meta = r["rejection"]
    axes = np.load(
        root / "trials" / f"seed{seed}" / "rejected_axes.npy", allow_pickle=False
    )
    if (
        meta["held_out"] != seed
        or set(meta["training"]) != {str(s) for s in timing.SEEDS if s != seed}
        or meta["rank"] != 8
        or axes.shape != (128, 8)
        or axes.dtype != np.float32
        or hashlib.sha256(axes.tobytes()).hexdigest() != meta["sha256"]
        or not np.allclose(axes.T @ axes, np.eye(8), atol=1e-5)
    ):
        raise ValueError("Invalid rejection basis or split")


def score_seed(root, seed, sources, records):
    check_receipts(root, seed)
    report, tracks, frames = timing.measure_schedules(
        root, seed, sources, records, OPS, EDITS, check_pairing, EDITS
    )
    silhouettes = {op: report["operations"][op]["silhouette"]["frames"] for op in OPS}
    report["matched_motion"] = fraction.common_motion(tracks, silhouettes, EDITS)
    if "fade_diagnostic" in report:
        report["mark_timing"] = report.pop("fade_diagnostic")
    else:
        report["mark_timing"] = {
            op: trials.fade_diagnostic(frames, report["operations"], op) for op in EDITS
        }
    report["matched_mark_motion"] = {}
    for threshold in (35, 40, 45):
        symbols = {}
        for op, diagnostics in report["mark_timing"].items():
            for key, track in diagnostics[threshold]["operations"].items():
                symbols[key] = track["symbols"]
        report["matched_mark_motion"][threshold] = fraction.common_motion(
            symbols, silhouettes, EDITS
        )
    report["print_hole_px"] = {op: fraction.print_holes(frames[op]) for op in OPS}
    report["extra_patches"] = {op: fraction.extra_patches(frames[op]) for op in OPS}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(
        timing.SEEDS
    ):
        parser.error("Expected distinct supported seeds")
    # Ensure the supplied reference is the actual reused fraction.
    for seed in args.seeds:
        if (args.root / f"seed{seed}" / "frac8750").resolve(strict=True) != (
            args.reference / f"seed{seed}" / "frac8750"
        ).resolve(strict=True):
            parser.error("Fraction does not resolve to reference")
    sources, records = base.read_sources(args.root)
    for seed in args.seeds:
        report = score_seed(args.root, seed, sources, records)
        path = args.root / f"seed{seed}" / "rejection_measurements.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            json.dumps({"seed": seed, "matched_motion": report["matched_motion"]}),
            flush=True,
        )


if __name__ == "__main__":
    main()
