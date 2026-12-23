#!/usr/bin/env python3
"""Metal stage timings on the pinned resident 7ST6 Coulomb benchmark.

One pass per dispatch in the sampled executable, no shader changes. Compare
against the original encoding in the same process. The charge/velocity probes
are synthetic, not a ribosome force field.
"""
import argparse
import hashlib
import json
import struct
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


def summarize(rows, work, layout=LAYOUT):
    if len(rows) != WINDOWS or (STEPS, DT_PS, MASS_DA, SKIN_NM) != (3, 0.0001, 12, 0.005):
        raise ValueError("Unexpected window count or resident configuration")
    replayed = sum(level["occupied"] for level in work["levels"])
    for i, row in enumerate(rows):
        trace = row["sampled"]["trace"]
        if (row["pair"] != i or row["sampled_first"] != bool(i % 2)
                or row["plain"]["trace"] is not None or trace["names"] != layout * (STEPS + 1)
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
    overlap = np.array([r["sampled"]["trace"]["overlap_ms"] for r in rows])
    if not np.all((overlap >= 0) & (overlap <= times[:, :, np.isin(layout, ["tc_symmetric_clear", "tc_hybrid_clear", "tc_queued_clear"])].sum(axis=(1, 2)))):
        raise ValueError("Invalid independent clear overlap")
    coverage = (times.sum(axis=(1, 2)) - overlap) / sampled
    if not np.all((coverage >= 0.95) & (coverage <= 1.001)):
        raise ValueError("Counters inconsistent with independent Metal command time")

    names = np.asarray(layout)
    fields_time = times[:, :, names == "tc_cell_fields"]
    near_time = times[:, :, np.isin(names, ["tc_mutual", "tc_mutual_packed", "tc_symmetric"])]
    hybrid = "tc_queued" if "tc_queued_direct" in layout else "tc_hybrid"
    dense = next((name for name in layout if name.startswith("tc_queued_simd") or name == "tc_queued_adaptive"), hybrid)
    if dense in layout:
        # Each rank batch issues both passes. Their counts are different;
        # combine elapsed times, not the numbers of pair evaluations.
        near_time = times[:, :, names == hybrid + "_direct"] + times[:, :, names == dense]
    stages = {
        "bounds": times[:, :, 0],
        "motion_and_index": times[:, :, np.isin(names, LAYOUT[1:8])].sum(axis=2),
        "moments": times[:, :, names == "tc_moments"].sum(axis=2),
        "cell_fields": fields_time.sum(axis=2),
        "mutual": near_time.sum(axis=2),
        "advance": times[:, :, -1],
    }
    for kernel in ("tc_pack", "tc_exception_index", "tc_symmetric_clear", "tc_symmetric_finish",
                   "tc_queue_build", hybrid + "_clear", hybrid + "_direct", dense):
        if kernel in layout:
            stages[kernel] = times[:, :, names == kernel].sum(axis=2)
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
    batches = np.median(near_time, axis=(0, 1))
    pairs = np.array(work["direct_pairs"], dtype=np.int64)
    if (pairs.shape != batches.shape or pairs.min() < 0
            or work["represented"] != ATOM_COUNT * (ATOM_COUNT - 1)):
        raise ValueError("Invalid per-batch work counters")
    fields = stages["cell_fields"]
    return {
        "plain_gpu_ms": distribution(plain), "sampled_gpu_ms": distribution(sampled),
        "paired_sampled_over_plain": distribution(sampled / plain),
        "sampled_coverage": distribution(coverage), "stages": summary,
        "clear_overlap_ms": distribution(overlap),
        "field_build_minus_mean_hit_ms": distribution(fields[:, 0] - fields[:, 1:].mean(axis=1)),
        "field_level_2_to_5_build_ms": np.median(fields_time[:, 0], axis=0).tolist(),
        "field_level_2_to_5_hit_ms": np.median(fields_time[:, 1:], axis=(0, 1)).tolist(),
        "batch_median_ms": batches.tolist(),
        # Endpoint counts are not owner work per dispatch in symmetric mode.
        "full_batch_pair_time_pearson": (None if "tc_symmetric" in layout or dense in layout else
                                         float(np.corrcoef(pairs[:-1], batches[:-1])[0, 1])),
        "max_relative_error": {k: max(e[k] for row in rows for e in row["errors"])
                               for k in ("x", "v", "force", "energy")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", required=True, help="Compiled profile_physics_tree.cr")
    parser.add_argument("--crosses", action="store_true", help="Profile fused2 cell-pair scans")
    parser.add_argument("--bonded", action="store_true", help="Include the pinned direct bonds")
    parser.add_argument("--index", action="store_true", help="Index rather than scan cell exceptions")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--symmetric", action="store_true", help="Compute each near pair once")
    policy.add_argument("--hybrid", action="store_true", help="Separate sparse and dense near passes")
    policy.add_argument("--queued", action="store_true", help="Reuse compact hybrid queues on skin hits")
    for key in ("queued-simd", "queued-simd2", "queued-simd4", "queued-simd8", "queued-simd16", "queued-adaptive"):
        policy.add_argument("--" + key, dest="directed", action="store_const", const=key,
                            help="Use target-owned dense SIMD queues with fixed or adaptive groups per leaf")
    args = parser.parse_args()
    queued = args.queued or args.directed is not None
    if (args.symmetric or args.hybrid or queued) and not args.index:
        parser.error("near-pair policies require --crosses --index")
    if (args.bonded or args.index) and not args.crosses:
        parser.error("--bonded and --index require --crosses")
    xyz = (load_coordinates(args.cif_gz) * np.float32(0.1)).astype("<f4")
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != ATOM_COUNT:
        raise ValueError("Invalid Float32 sites")
    rng = np.random.Generator(np.random.PCG64(VELOCITY_SEED))
    velocity = rng.uniform(-0.3, 0.3, size=xyz.shape).astype("<f4")
    data = synthetic_charges(ATOM_COUNT).tobytes() + xyz.tobytes() + velocity.tobytes()
    command, layout = [args.binary], LAYOUT.copy()
    exclusions = np.empty((0, 2), dtype="<u4")
    if args.crosses:
        command.append("--crosses")
        layout[8:8] = ["tc_pack"]
        layout = ["tc_mutual_packed" if name == "tc_mutual" else name for name in layout]
        if args.bonded:
            from physics_tree_bonds import bonded_pairs
            exclusions, metadata = bonded_pairs(args.cif_gz, xyz)
            if len(exclusions) != 160968 or metadata["covered_sites"] != ATOM_COUNT:
                raise ValueError("Unexpected 7ST6 direct-bond roster")
        if args.index:
            command.append("--index")
            if len(exclusions):
                layout.insert(layout.index("tc_cell_fields"), "tc_exception_index")
        if args.symmetric:
            command.append("--symmetric")
            layout.insert(1, "tc_symmetric_clear")
            layout.insert(-1, "tc_symmetric_finish")
            layout = ["tc_symmetric" if name == "tc_mutual_packed" else name for name in layout]
        if args.hybrid or queued:
            command.append("--" + args.directed if args.directed else ("--queued" if queued else "--hybrid"))
            prefix = "tc_queued" if queued else "tc_hybrid"
            dense = "tc_" + args.directed.replace("-", "_") if args.directed else prefix
            if queued:
                layout.insert(layout.index("tc_mutual_packed"), "tc_queue_build")
            layout.insert(-1, "tc_symmetric_finish")
            layout = [part for name in layout for part in
                      ([prefix + "_direct", dense] if name == "tc_mutual_packed" else [name])]
        data += struct.pack("<I", len(exclusions)) + exclusions.tobytes()
    proc = subprocess.run(command, input=data, stdout=subprocess.PIPE, check=True)
    *rows, work = [json.loads(line) for line in proc.stdout.splitlines()]
    if args.hybrid or queued:
        # The clear can share a wave with field/index construction.
        clear = rows[0]["sampled"]["trace"]["names"].index(prefix + "_clear")
        if not max(i for i, n in enumerate(layout) if n == "tc_moments") < clear <= layout.index("tc_queue_build" if queued else "tc_hybrid_direct"):
            raise ValueError("Hybrid clear outside its dependency window")
        layout.insert(clear, prefix + "_clear")
    summary = summarize(rows, work, layout)
    for row in rows:
        del row["sampled"]["trace"]["names"]
    print(json.dumps({
        "sha256": SHA256, "sites": ATOM_COUNT, "steps": STEPS, "dt_ps": DT_PS,
        "mass_da": MASS_DA, "charge_seed": 20261205, "velocity_seed": VELOCITY_SEED,
        "depth": 5, "theta": 0.35, "skin_nm": SKIN_NM, "potential": "nonperiodic Coulomb",
        "index_requested": args.index, "exclusions": len(exclusions), "exclusion_sha256": hashlib.sha256(exclusions.tobytes()).hexdigest(),
        "layout_per_frame": layout, "work_last_frame": work, "summary": summary, "samples": rows,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
