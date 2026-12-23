#!/usr/bin/env python3
"""Compare mutual near-field packing modes on pinned 7ST6 (synthetic dynamics).

The vs_baseline fields and ratios use grouped4 for --sweep and short2 for --fusion,
and fused2 for --index, or indexed2 for --symmetric, --hybrid, --queued,
--queued-simd, --queued-split and --queued-wide.
"""

import argparse
import hashlib
import itertools
import json
import struct
import subprocess

import numpy as np

from bench_physics_tree_coulomb import (
    ATOM_COUNT, SHA256, errors, force_balance, load_coordinates, oracle_rows, synthetic_charges,
)
from bench_physics_tree_dynamics import (
    DT_PS, MASS_DA, SKIN_NM, STEPS, VELOCITY_SEED, distribution, energy_error,
    momentum_drift, rms_difference,
)

MODES = ("baseline", "morton", "morton_grouped", "threadgroup")
ORDERS = tuple(itertools.permutations(MODES))
SWEEP_MODES = ("grouped2", "grouped4", "grouped8", "grouped16", "short2", "short4", "short8", "short16")
WILLIAMS = (0, 1, 7, 2, 6, 3, 5, 4)
SWEEP_ORDERS = tuple(tuple(SWEEP_MODES[(i + rotation) % 8] for i in WILLIAMS) for rotation in range(16))


FUSION_MODES = ("short2", "ranked2", "fused2")
FUSION_ORDERS = tuple(itertools.permutations(FUSION_MODES)) * 2


INDEX_MODES = ("fused2", "indexed2")
INDEX_ORDERS = tuple(itertools.permutations(INDEX_MODES)) * 6
SYMMETRIC_MODES = ("indexed2", "symmetric")
SYMMETRIC_ORDERS = tuple(itertools.permutations(SYMMETRIC_MODES)) * 6
HYBRID_MODES = ("indexed2", "symmetric", "hybrid")
HYBRID_ORDERS = tuple(itertools.permutations(HYBRID_MODES)) * 2
QUEUED_MODES = ("indexed2", "hybrid", "queued")
QUEUED_ORDERS = tuple(itertools.permutations(QUEUED_MODES)) * 2
SIMD_MODES = ("indexed2", "queued", "queued_simd")
SIMD_ORDERS = tuple(itertools.permutations(SIMD_MODES)) * 2
SPLIT_MODES = ("indexed2", "queued", "queued_simd", "queued_simd2", "queued_simd4")
SPLIT_ROTATIONS = tuple(tuple(SPLIT_MODES[(i + r) % 5] for i in (0, 1, 4, 2, 3)) for r in range(5))
SPLIT_ORDERS = SPLIT_ROTATIONS + tuple(order[::-1] for order in SPLIT_ROTATIONS)
WIDE_MODES = ("indexed2", "queued_simd4", "queued_simd8", "queued_simd16", "queued_adaptive")
WIDE_ROTATIONS = tuple(tuple(WIDE_MODES[(i + r) % 5] for i in (0, 1, 4, 2, 3)) for r in range(5))
WIDE_ORDERS = WIDE_ROTATIONS + tuple(order[::-1] for order in WIDE_ROTATIONS)
WIDE_DIRECTED = WIDE_MODES[1:]
DIRECTED_MODES = ("queued_simd", "queued_simd2", "queued_simd4")
QUEUE_MODES = ("queued",) + DIRECTED_MODES


def protocol(sweep, fusion, index=False, symmetric=False, hybrid=False, queued=False, queued_simd=False, queued_split=False, queued_wide=False):
    if queued_wide:
        return WIDE_MODES, WIDE_ORDERS, "indexed2"
    if queued_split:
        return SPLIT_MODES, SPLIT_ORDERS, "indexed2"
    if queued_simd:
        return SIMD_MODES, SIMD_ORDERS, "indexed2"
    if queued:
        return QUEUED_MODES, QUEUED_ORDERS, "indexed2"
    if hybrid:
        return HYBRID_MODES, HYBRID_ORDERS, "indexed2"
    if symmetric:
        return SYMMETRIC_MODES, SYMMETRIC_ORDERS, "indexed2"
    if index:
        return INDEX_MODES, INDEX_ORDERS, "fused2"
    if fusion:
        return FUSION_MODES, FUSION_ORDERS, "short2"
    return (SWEEP_MODES, SWEEP_ORDERS, "grouped4") if sweep else (MODES, ORDERS, "baseline")


def read_report(output, xyz, velocity, charges, sweep=False, fusion=False, exclusions=(), index=False, symmetric=False, hybrid=False, queued=False, queued_simd=False, queued_split=False, queued_wide=False):
    modes, orders, reference = protocol(sweep, fusion, index, symmetric, hybrid, queued, queued_simd, queued_split, queued_wide)
    packed_pairs = fusion or index or symmetric or hybrid or queued or queued_simd or queued_split or queued_wide
    offset = 0

    def line():
        nonlocal offset
        end = output.index(b"\n", offset)
        value = json.loads(output[offset:end])
        offset = end + 1
        return value

    def floats():
        nonlocal offset
        count = ATOM_COUNT * 3
        value = np.frombuffer(output, dtype="<f4", count=count, offset=offset).reshape(ATOM_COUNT, 3)
        offset += count * 4
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite frame data")
        return value

    if line() != {"steps": STEPS, "dt_ps": DT_PS, "mass_da": MASS_DA, "skin_nm": SKIN_NM,
                  "theta": 0.35, "depth": 5, "orders": len(orders), "reference_mode": reference, "exclusions": len(exclusions)}:
        raise ValueError("Crystal/Python packing settings disagree")
    samples = {mode: [] for mode in modes}
    for window, order in enumerate(orders):
        for mode in order:
            row = line()
            if (row["window"], row["mode"]) != (window, mode):
                raise ValueError("Unexpected balanced window order")
            s = row["sample"]
            if (not np.isfinite([s["wall_ms"], s["gpu_ms"]]).all()
                    or min(s["wall_ms"], s["gpu_ms"]) <= 0
                    or s["command_buffers"] != 1 or s["waits"] != 1
                    or s["builds"] != 1 or s["hits"] != STEPS
                    or s["replayed_cells"] < 1 or s["rewalked_cells"] != 0):
                raise ValueError(f"Invalid resident sample: {s}")
            if mode in QUEUE_MODES + WIDE_DIRECTED:
                validate_queue(s["queue"], builds=1, hits=STEPS)
            samples[mode].append(s)

    if queued_wide:
        for window in range(len(orders)):
            if any(samples[mode][window]["queue"] != samples[WIDE_DIRECTED[0]][window]["queue"]
                   for mode in WIDE_DIRECTED[1:]):
                raise ValueError("Wide timed queue coverage mismatch")
    if queued_split:
        for window in range(len(orders)):
            if any(samples[mode][window]["queue"] != samples["queued_simd"][window]["queue"]
                   for mode in DIRECTED_MODES[1:]):
                raise ValueError("Split/directed timed queue coverage mismatch")

    maxima = line()
    if set(maxima) != {"x", "v", "force", "energy"} or not all(0 <= v <= 1e-5 for v in maxima.values()):
        raise ValueError("Invalid all-window relative errors")
    coverage = {}
    launches = {}
    symmetry = {}
    mixed = {}
    queue = {}
    simd_queue = {}
    wide_queues = {}
    adaptive_groups = None
    represented = ATOM_COUNT * (ATOM_COUNT - 1)
    for mode in modes:
        row = line()
        work = row["work"]
        hits = STEPS * sum(level["occupied"] for level in work["levels"])
        if (row["coverage"] != mode or work["represented"] != represented
                or not 0 < sum(work["direct_pairs"]) < represented or work["weighted_cells"] <= 0
                or not 0 < work["eligible_source_slots"] <= work["source_slots"]
                or any(s["replayed_cells"] != hits for s in samples[mode])):
            raise ValueError(f"Resident work mismatch: {row}")
        if sweep or packed_pairs:
            width = 2 if packed_pairs else int(mode.removeprefix("grouped").removeprefix("short"))
            threads = width * work["lanes"]
            expected = {"threads": threads, "groups": 8192 // width, "scratch": 16 * threads,
                        "strategy": {"ranked2": 3, "fused2": 4, "indexed2": 4}.get(mode, 2 if mode.startswith("short") else 0)}
            if mode == "symmetric":
                expected = {"threads": work["lanes"], "groups": 8192, "scratch": 0, "strategy": 5}
            if mode in ("hybrid",) + QUEUE_MODES + WIDE_DIRECTED:
                groups = {"queued_simd": 1, "queued_simd2": 2, "queued_simd4": 4,
                          "queued_simd8": 8, "queued_simd16": 16, "queued_adaptive": 16}.get(mode, 0)
                expected = {"threads": 32 if groups else 128, "groups": 512 * (groups or 1),
                            "scratch": 0 if groups else 2048,
                            "strategy": {"hybrid": 6, "queued": 7, "queued_simd": 8, "queued_simd2": 9, "queued_simd4": 10,
                                         "queued_simd8": 11, "queued_simd16": 12, "queued_adaptive": 13}[mode],
                            "direct_threads": work["lanes"], "direct_groups": 8192, "direct_scratch": 0}
            if row["launch"] != expected:
                raise ValueError(f"Unexpected packed dispatch: {row['launch']}")
            launches[mode] = row["launch"]
        if mode == "symmetric":
            counts = row["symmetry"]
            pairs = sum(work["direct_pairs"])
            if (set(counts) != {"owned_pairs", "incoming_pairs"}
                    or counts["owned_pairs"] * 2 != pairs or counts["incoming_pairs"] * 2 != pairs):
                raise ValueError(f"Symmetric pair ownership mismatch: {counts}")
            symmetry[mode] = counts
        if mode in ("hybrid",) + QUEUE_MODES + WIDE_DIRECTED:
            counts = row["hybrid"]
            if set(counts) != {"dense_owned_pairs", "dense_incoming_pairs", "sparse_directed_pairs", "errors",
                               "expected_dense_directed_pairs", "expected_sparse_directed_pairs"}:
                raise ValueError(f"Unexpected hybrid counters: {counts}")
            dense, sparse = counts["expected_dense_directed_pairs"], counts["expected_sparse_directed_pairs"]
            if (dense <= 0 or sparse <= 0 or dense % 2 or dense + sparse != sum(work["direct_pairs"])
                    or counts["dense_owned_pairs"] * (1 if mode in DIRECTED_MODES + WIDE_DIRECTED else 2) != dense
                    or counts["dense_incoming_pairs"] * 2 != (0 if mode in DIRECTED_MODES + WIDE_DIRECTED else dense)
                    or counts["sparse_directed_pairs"] != sparse or counts["errors"] != 0):
                raise ValueError(f"Hybrid ownership mismatch: {counts}")
            mixed[mode] = counts
        if mode in QUEUE_MODES + WIDE_DIRECTED:
            current_queue = row["queue"]
            validate_queue(current_queue, builds=1 + len(samples[mode]), hits=STEPS * (1 + len(samples[mode])))
            if any(current_queue[k] != samples[mode][-1]["queue"][k] for k in current_queue if k not in ("builds", "hits")):
                raise ValueError("Final queue state differs from last timed window")
            if queued_wide:
                if wide_queues and (current_queue != wide_queues[WIDE_DIRECTED[0]] or mixed[mode] != mixed[WIDE_DIRECTED[0]]):
                    raise ValueError("Wide directed queue coverage mismatch")
                wide_queues[mode] = current_queue
                if mode == "queued_adaptive":
                    adaptive_groups = row["adaptive_groups"]
                    if (not isinstance(adaptive_groups, list) or len(adaptive_groups) != 16
                            or any(type(v) is not int or v < 0 for v in adaptive_groups)
                            or sum(adaptive_groups) != current_queue["queued_dense_leaves"]
                            or sum(v > 0 for v in adaptive_groups) < 2):
                        raise ValueError("Invalid adaptive width histogram")
            elif mode == "queued":
                queue = current_queue
            elif mode == "queued_simd":
                simd_queue = current_queue
            else:
                if current_queue != simd_queue or mixed[mode] != mixed["queued_simd"]:
                    raise ValueError("Split/directed queue coverage mismatch")
                if mode == "queued_simd2":
                    simd2_queue = current_queue
                else:
                    simd4_queue = current_queue
        coverage[mode] = work
    if any(work != coverage[reference] for work in coverage.values()):
        raise ValueError("Resident work differs from reference")
    if queued_simd or queued_split:
        if (any(queue[k] != simd_queue[k] for k in ("builds", "hits", "directed_spans", "queued_dense_leaves"))
                or simd_queue["dense_tiles"] != 2 * queue["dense_tiles"] - queue["queued_dense_leaves"]):
            raise ValueError("Directed/symmetric queue coverage mismatch")
        if any(mixed["queued"][k] != mixed["queued_simd"][k] for k in
               ("expected_dense_directed_pairs", "expected_sparse_directed_pairs", "sparse_directed_pairs")):
            raise ValueError("Directed/symmetric dense coverage mismatch")
    if packed_pairs:
        degree = np.bincount(np.asarray(exclusions, dtype=np.int64).ravel(), minlength=ATOM_COUNT)
        if (work["near_rewalk_sites"] or work["fusion_eligible_targets"] != np.count_nonzero(degree <= 4)
                or not work["source_slots"] <= work["fused_slots"] < sum(work["padded_slots"])):
            raise ValueError("Unexpected packing eligibility or padding")

    frames = []
    for i in range(STEPS + 1):
        states = {}
        for mode in modes:
            row = line()
            if ((row["frame"], row["mode"]) != (i, mode) or not np.isfinite(row["energy"])
                    or (i < STEPS and row["direct_energy"] is not None)
                    or (i == STEPS and (row["direct_energy"] is None or not np.isfinite(row["direct_energy"])))):
                raise ValueError("Invalid frame header")
            pos, vel, force = floats(), floats(), floats()
            if i == 0 and (not np.array_equal(pos, xyz) or not np.array_equal(vel, velocity)):
                raise ValueError(f"{mode} changed initial state")
            direct = floats() if i == STEPS else None
            states[mode] = (pos, vel, force, row["energy"], direct, row["direct_energy"])
        bp, bv, bf, be, _, _ = states[reference]
        report = {"frame": i, "modes": {}}
        for mode, (pos, vel, force, energy, direct, direct_energy) in states.items():
            item = {"vs_baseline": {"position_rms_nm": rms_difference(pos, bp),
                                    "velocity_rms_nm_ps": rms_difference(vel, bv),
                                    "force": errors(force, bf), "energy": energy_error(energy, be)},
                    "force_balance": force_balance(force), "momentum_drift": momentum_drift(vel, velocity)}
            if i == STEPS:
                targets = np.linspace(0, ATOM_COUNT - 1, 32, dtype=np.int64)
                oracle = oracle_rows(pos, charges, targets, exclusions)
                item["vs_direct"] = {"force": errors(force, direct), "energy": energy_error(energy, direct_energy),
                                     "direct_force_balance": force_balance(direct),
                                     "tree_vs_float64_32": errors(force[targets], oracle),
                                     "direct_vs_float64_32": errors(direct[targets], oracle)}
                if packed_pairs and item["vs_direct"]["direct_vs_float64_32"]["relative_l2"] > 2e-5:
                    raise ValueError("Direct calculation differs from independent excluded-pair sum")
            report["modes"][mode] = item
        frames.append(report)

    probe = line()
    split = (float(xyz[:, 0].min()) + float(xyz[:, 0].max())) / 2
    left = int(np.count_nonzero(xyz[:, 0].astype(np.float64) < split))
    if offset != len(output) or probe["probe_frame"] != 1 or probe["split_x_nm"] != split or not 0 < left < ATOM_COUNT:
        raise ValueError("Invalid partition probe or trailing output")
    cross = {}
    for mode in modes:
        actual = np.asarray(probe["cross"][mode], dtype=np.float64)
        direct = np.asarray(probe["direct_cross"][mode], dtype=np.float64)
        if any(a.shape != (2, 3) or not np.isfinite(a).all() or np.any(np.linalg.norm(a, axis=1) == 0)
               for a in (actual, direct)):
            raise ValueError(f"Invalid intergroup forces: {mode}")
        cross[mode] = {"forces": actual.tolist(), "balance": force_balance(actual),
                       "direct_balance": force_balance(direct), "vs_direct": errors(actual, direct),
                       "group_relative_l2": [errors(a, b)["relative_l2"] for a, b in zip(actual, direct)]}
    timing = {mode: {key: distribution([s[key] for s in samples[mode]]) for key in ("wall_ms", "gpu_ms")}
              for mode in modes}
    paired = {mode: {key: [b[key] / s[key] for b, s in zip(samples[reference], samples[mode])]
                     for key in ("wall_ms", "gpu_ms")} for mode in modes if mode != reference}
    return {"launches": launches, **({"symmetry": symmetry} if symmetric or hybrid else {}),
            **({"hybrid": mixed} if hybrid or queued or queued_simd or queued_split or queued_wide else {}),
            **({"wide_queue_lifetimes": wide_queues, "adaptive_groups": adaptive_groups} if queued_wide else {}),
            **({"queue_lifetime": queue} if queued or queued_simd or queued_split else {}),
            **({"simd_queue_lifetime": simd_queue} if queued_simd or queued_split else {}),
            **({"simd2_queue_lifetime": simd2_queue, "simd4_queue_lifetime": simd4_queue} if queued_split else {}),
            "timing_ms": timing, "samples": samples, "baseline_over_mode_ratios": paired,
            "matched_final_work": coverage[reference], "frames": frames, "max_relative_vs_baseline": maxima,
            "partition": {"frame": 1, "split_x_nm": split, "sites": [left, ATOM_COUNT - left], "cross": cross}}


def validate_queue(counts, *, builds, hits):
    keys = {"builds", "hits", "used_entries", "directed_spans", "dense_tiles",
            "fallback_dense_leaves", "queued_dense_leaves"}
    if (set(counts) != keys or any(type(v) is not int or v < 0 for v in counts.values())
            or counts["builds"] != builds or counts["hits"] != hits
            or counts["used_entries"] != counts["directed_spans"] + counts["dense_tiles"]
            or min(counts["directed_spans"], counts["dense_tiles"], counts["queued_dense_leaves"]) <= 0
            or counts["fallback_dense_leaves"] != 0):
        raise ValueError(f"Invalid queue construction or reuse: {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", help="Compiled Crystal benchmark; omit for input checks")
    parser.add_argument("--sweep", action="store_true", help="Sweep grouped/short target sizes; grouped4 is the reference")
    parser.add_argument("--fusion", action="store_true", help="Compare short2, ranked2 and fused2")
    parser.add_argument("--index", action="store_true", help="Compare fused2 with and without the exception index")
    parser.add_argument("--symmetric", action="store_true", help="Compare indexed2 with symmetric near-field evaluation")
    parser.add_argument("--hybrid", action="store_true", help="Compare indexed2, symmetric and hybrid near-field evaluation")
    parser.add_argument("--queued", action="store_true", help="Compare indexed2, hybrid and queued near-field evaluation")
    parser.add_argument("--queued-simd", action="store_true", help="Compare indexed2, queued and queued SIMD near-field evaluation")
    parser.add_argument("--queued-split", action="store_true", help="Compare one, two and four independent SIMD groups with indexed2 and queued")
    parser.add_argument("--queued-wide", action="store_true", help="Compare four, eight, sixteen and adaptive SIMD groups with indexed2")
    parser.add_argument("--bonded", action="store_true", help="Exclude direct bonded pairs for packing comparisons")
    args = parser.parse_args()
    if sum([args.sweep, args.fusion, args.index, args.symmetric, args.hybrid, args.queued, args.queued_simd, args.queued_split, args.queued_wide]) > 1 or (args.bonded and not (args.fusion or args.index or args.symmetric or args.hybrid or args.queued or args.queued_simd or args.queued_split or args.queued_wide)):
        parser.error("choose one benchmark; --bonded requires a packing comparison")
    _, orders, reference = protocol(args.sweep, args.fusion, args.index, args.symmetric, args.hybrid, args.queued, args.queued_simd, args.queued_split, args.queued_wide)
    xyz = (load_coordinates(args.cif_gz) * np.float32(0.1)).astype("<f4")
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != ATOM_COUNT:
        raise ValueError("Nonfinite or coincident Float32 sites")
    exclusions = np.empty((0, 2), dtype="<u4")
    metadata = {"pair_count": 0}
    if args.bonded:
        from physics_tree_bonds import bonded_pairs
        exclusions, metadata = bonded_pairs(args.cif_gz, xyz)
        if len(exclusions) != 160968 or metadata["covered_sites"] != ATOM_COUNT:
            raise ValueError("Unexpected 7ST6 direct-bond roster")
    charges = synthetic_charges(ATOM_COUNT)
    rng = np.random.Generator(np.random.PCG64(VELOCITY_SEED))
    velocity = rng.uniform(-0.3, 0.3, size=xyz.shape).astype("<f4")
    report = {"sha256": SHA256, "sites": ATOM_COUNT, "steps": STEPS, "dt_ps": DT_PS, "mass_da": MASS_DA,
              "charge_seed": 20261205, "velocity_seed": VELOCITY_SEED, "velocity_nm_ps": [-0.3, 0.3],
              "skin_nm": SKIN_NM, "theta": 0.35, "depth": 5, "orders": orders, "reference_mode": reference,
              "exclusions": metadata, "exclusion_sha256": hashlib.sha256(exclusions.tobytes()).hexdigest(),
              "potential": "unchanged nonperiodic Coulomb", "timing": "resident end-to-end incl packing; GPU elapsed"}
    if args.binary:
        command = [args.binary] + [f"--{key.replace('_', '-')}" for key in ("fusion", "sweep", "index", "symmetric", "hybrid", "queued", "queued_simd", "queued_split", "queued_wide") if getattr(args, key)]
        payload = struct.pack("<I", len(exclusions)) + exclusions.tobytes() if args.fusion or args.index or args.symmetric or args.hybrid or args.queued or args.queued_simd or args.queued_split or args.queued_wide else b""
        proc = subprocess.run(command, input=charges.tobytes() + xyz.tobytes() + velocity.tobytes() + payload,
                              stdout=subprocess.PIPE, check=True)
        report.update(read_report(proc.stdout, xyz, velocity, charges, args.sweep, args.fusion, exclusions, args.index, args.symmetric, args.hybrid, args.queued, args.queued_simd, args.queued_split, args.queued_wide))
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
