"""CPU scoring for the block-39 timing comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

import hy_box_marked_score as base
import hy_box_marked_trials_score as trials

OPS = ("donor", "recipient", "replace", "repeat3", "step12", "step13")
EDITS = ("replace", "repeat3", "step12", "step13")
SEEDS = (52489, 35161, 9017)


def check_pairing(seed, cases, decoder_inputs):
    if set(cases) != set(OPS) or set(decoder_inputs) != set(OPS):
        raise ValueError("Incomplete timing set")
    if len(set(decoder_inputs.values())) != 1:
        raise ValueError("Inconsistent decoder inputs")
    recipient, donor = cases["recipient"], cases["donor"]
    command = {9017: "left", 35161: "right", 52489: "right"}.get(seed)
    if command is None or recipient["command"] != command:
        raise ValueError("Unexpected recipient command")
    opposite = "right" if command == "left" else "left"
    if donor["command"] != opposite or donor["history"] == recipient["history"]:
        raise ValueError("Invalid donor pairing")
    if len({c["noise"] for c in cases.values()}) != 1:
        raise ValueError("Inconsistent noise")
    schedules = {"repeat3": [1, 2, 3], "step12": [1, 2], "step13": [1, 3]}
    for op, case in cases.items():
        ref = donor if op == "donor" else recipient
        if (
            case["seed"] != seed
            or case["op"] != op
            or case["reference"] != ("blue" if op == "donor" else "red")
            or case["history"] != ref["history"]
            or case["source"] != ref["source"]
            or case["command"] != ref["command"]
        ):
            raise ValueError(f"Invalid provenance or command: {op}")
        if op in schedules:
            if (
                case.get("commands") != [command] * 8
                or case.get("injections") != schedules[op]
            ):
                raise ValueError(f"Invalid schedule: {op}")
        elif "commands" in case or "injections" in case:
            raise ValueError(f"Unexpected schedule: {op}")


def common_motion(tracks, edits=EDITS):
    """Compare selected arms against the donor on identical observed frames."""
    arrays = {
        op: np.array([np.nan if g is None else g["table_xy"][0] for g in tracks[op]])
        for op in ("donor", *edits)
    }
    if len({len(a) for a in arrays.values()}) != 1:
        raise ValueError("Tracks must have equal lengths")
    common = np.isfinite(np.stack(list(arrays.values()))).all(axis=0)
    initial = common.copy()
    initial[8:] = False
    errors = dict.fromkeys(edits)
    if initial.sum() >= 4:
        centered = {op: a[common] - np.median(a[initial]) for op, a in arrays.items()}
        errors = {
            op: float(np.sqrt(np.mean((centered[op] - centered["donor"]) ** 2)))
            for op in edits
        }
    return dict(
        common_frames=int(common.sum()),
        initial_common_frames=int(initial.sum()),
        frame_indices=np.flatnonzero(common).tolist(),
        rmse_vs_donor_px=errors,
    )


def latent_interaction(samples):
    """Test superposition of the two interventions in the final video latent."""
    a, b, c, d = (
        np.asarray(samples[op], dtype=np.float64)
        for op in ("replace", "step12", "step13", "repeat3")
    )
    if not a.shape == b.shape == c.shape == d.shape:
        raise ValueError("Mismatched final latent shapes")

    def cosine(x, y):
        scale = np.linalg.norm(x) * np.linalg.norm(y)
        return float(np.vdot(x, y) / scale) if scale else None

    norm = np.linalg.norm(d - a)
    return dict(
        relative_residual=float(np.linalg.norm(d - b - c + a) / norm) if norm else None,
        step2_cosine=cosine(b - a, d - c),
        step3_cosine=cosine(c - a, d - b),
    )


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
        for ref in ("recipient", "donor"):
            summary[f"motion_vs_{ref}"] = base.motion_compare(tracks[op], tracks[ref])
        edges = trials.edge_observations(frames[op])
        summary["stop_exit"] = trials.stop_exit(tracks[op], edges)
        summary["multiple_print_frames"] = neutral[op]["summary"]["multiple_prints"]
        result[op] = dict(
            case=cases[op],
            summary=summary,
            frames=measured[op]["frames"],
            silhouette=neutral[op],
            paired_frames=pairs["frames"],
            edge_observations=edges,
        )
    # The old single-swap control splits on 52489. Do not let that truncate
    # the direct timing comparison if both new clips retain one object.
    comparisons = {
        "step12_vs_step13": common_motion(tracks, ("step12", "step13")),
        "all_edits": common_motion(tracks),
    }
    report = dict(
        seed=seed,
        operations=result,
        matched_motion=comparisons,
        latent_interaction=latent_interaction(
            {
                op: np.load(
                    root / f"seed{seed}" / op / "sample.npy", allow_pickle=False
                )
                for op in EDITS
            }
        ),
        paint_area={op: base.paint_area(frames[op]) for op in OPS},
        print_shapes={op: base.print_shapes(sources, frames[op]) for op in OPS},
        paired_prints={
            op: base.paired_prints(
                neutral["donor"]["frames"],
                neutral["recipient"]["frames"],
                neutral[op]["frames"],
            )
            for op in EDITS
        },
    )
    if seed == 9017:
        report["fade_diagnostic"] = {
            op: trials.fade_diagnostic(frames, result, op)
            for op in ("step12", "step13")
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(SEEDS):
        parser.error("Expected distinct supported seeds")
    sources, records = base.read_sources(args.root)
    for seed in args.seeds:
        report = score_seed(args.root, seed, sources, records)
        path = args.root / f"seed{seed}" / "timing_measurements.json"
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
