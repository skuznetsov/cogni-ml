#!/usr/bin/env python3
"""Metal stage timings on the pinned resident 7ST6 Coulomb benchmark.

One pass per dispatch in the sampled executable, no shader changes. Compare
against the original encoding in the same process. The charge/velocity probes
are synthetic, not a ribosome force field.
"""
import argparse
import json
import subprocess

import numpy as np

from bench_physics_tree_dynamics import (
    ATOM_COUNT, DT_PS, MASS_DA, SHA256, SKIN_NM, STEPS, VELOCITY_SEED, WINDOWS,
    distribution, load_coordinates, synthetic_charges,
)

# Order of compiled dispatches within a frame, not CPU enqueue times.
LAYOUT = (
    ["tc_window_bounds", "tc_check_motion", "tc_save_build", "spatial_clear",
     "tc_histogram", "spatial_scan", "spatial_scan_blocks", "tc_scatter"]
    + ["tc_moments"] * 6 + ["tc_cell_fields"] * 4 + ["tc_mutual"] * 19
    + ["tc_window_advance"]
)


def summarize(rows, work):
    if len(rows) != WINDOWS or (STEPS, DT_PS, MASS_DA, SKIN_NM) != (3, 0.0001, 12, 0.005):
        raise ValueError("Unexpected window count or resident configuration")
    replayed = sum(level["occupied"] for level in work["levels"])
    for i, row in enumerate(rows):
        trace = row["sampled"]["trace"]
        if (row["pair"] != i or row["sampled_first"] != bool(i % 2)
                or row["plain"]["trace"] is not None or trace["names"] != LAYOUT * (STEPS + 1)
                or len(trace["ms"]) != len(trace["names"])
                or not all(row[mode]["replayed"] == [0] + [replayed] * STEPS
                           for mode in ("plain", "sampled"))):
            raise ValueError("Mismatch in schedule, counter layout or reuse")
        if (len(row["errors"]) != STEPS + 1 or any(
                set(d) != {"x", "v", "force", "energy"} or not all(0 <= v <= 1e-5 for v in d.values())
                for d in row["errors"])):
            raise ValueError("Missing or divergent frame comparison")

    plain, sampled = (np.array([r[mode]["gpu_ms"] for r in rows]) for mode in ("plain", "sampled"))
    times = np.array([r["sampled"]["trace"]["ms"] for r in rows]).reshape(WINDOWS, STEPS + 1, -1)
    for data in (plain, sampled, times):
        if not np.isfinite(data).all() or data.min() <= 0:
            raise ValueError("Invalid GPU interval")
    coverage = times.sum(axis=(1, 2)) / sampled
    if not np.all((coverage >= 0.95) & (coverage <= 1.001)):
        raise ValueError("Counters inconsistent with independent Metal command time")

    stages = {
        "bounds": times[:, :, 0],
        "motion_and_index": times[:, :, 1:8].sum(axis=2),
        "moments": times[:, :, 8:14].sum(axis=2),
        "cell_fields": times[:, :, 14:18].sum(axis=2),
        "mutual": times[:, :, 18:37].sum(axis=2),
        "advance": times[:, :, 37],
    }
    summary = {}
    for name, per_frame in stages.items():
        total = per_frame.sum(axis=1)
        summary[name] = {
            "window_ms": distribution(total),
            "fraction_of_sampled_gpu": float(np.median(total / sampled)),
            "build_frame_ms": float(np.median(per_frame[:, 0])),
            "hit_frame_ms": float(np.median(per_frame[:, 1:])),
        }
    # Exclude the short last batch from correlation: it has only 526 targets.
    batches = np.median(times[:, :, 18:37], axis=(0, 1))
    pairs = np.array(work["direct_pairs"], dtype=np.int64)
    if (pairs.shape != batches.shape or pairs.min() < 0
            or work["represented"] != ATOM_COUNT * (ATOM_COUNT - 1)):
        raise ValueError("Invalid per-batch work counters")
    fields = stages["cell_fields"]
    return {
        "plain_gpu_ms": distribution(plain), "sampled_gpu_ms": distribution(sampled),
        "paired_sampled_over_plain": distribution(sampled / plain),
        "sampled_coverage": distribution(coverage), "stages": summary,
        "field_build_minus_mean_hit_ms": distribution(fields[:, 0] - fields[:, 1:].mean(axis=1)),
        "field_level_2_to_5_build_ms": np.median(times[:, 0, 14:18], axis=0).tolist(),
        "field_level_2_to_5_hit_ms": np.median(times[:, 1:, 14:18], axis=(0, 1)).tolist(),
        "batch_median_ms": batches.tolist(),
        "full_batch_pair_time_pearson": float(np.corrcoef(pairs[:-1], batches[:-1])[0, 1]),
        "max_relative_error": {k: max(e[k] for row in rows for e in row["errors"])
                               for k in ("x", "v", "force", "energy")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", required=True, help="Compiled profile_physics_tree.cr")
    args = parser.parse_args()
    xyz = (load_coordinates(args.cif_gz) * np.float32(0.1)).astype("<f4")
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != ATOM_COUNT:
        raise ValueError("Invalid Float32 sites")
    rng = np.random.Generator(np.random.PCG64(VELOCITY_SEED))
    velocity = rng.uniform(-0.3, 0.3, size=xyz.shape).astype("<f4")
    data = synthetic_charges(ATOM_COUNT).tobytes() + xyz.tobytes() + velocity.tobytes()
    proc = subprocess.run([args.binary], input=data, stdout=subprocess.PIPE, check=True)
    *rows, work = [json.loads(line) for line in proc.stdout.splitlines()]
    summary = summarize(rows, work)
    for row in rows:
        del row["sampled"]["trace"]["names"]
    print(json.dumps({
        "sha256": SHA256, "sites": ATOM_COUNT, "steps": STEPS, "dt_ps": DT_PS,
        "mass_da": MASS_DA, "charge_seed": 20261205, "velocity_seed": VELOCITY_SEED,
        "depth": 5, "theta": 0.35, "skin_nm": SKIN_NM, "potential": "nonperiodic Coulomb",
        "layout_per_frame": LAYOUT, "work_last_frame": work, "summary": summary, "samples": rows,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
