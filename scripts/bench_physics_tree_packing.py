#!/usr/bin/env python3
"""Compare mutual near-field packing modes on pinned 7ST6 (synthetic dynamics).

In sweep reports, baseline means grouped4 for all vs_baseline fields and ratios.
"""

import argparse
import itertools
import json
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


def read_report(output, xyz, velocity, charges, sweep=False):
    modes, orders, reference = (SWEEP_MODES, SWEEP_ORDERS, "grouped4") if sweep else (MODES, ORDERS, "baseline")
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
                  "theta": 0.35, "depth": 5, "orders": len(orders), "reference_mode": reference}:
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
            samples[mode].append(s)

    maxima = line()
    if set(maxima) != {"x", "v", "force", "energy"} or not all(0 <= v <= 1e-5 for v in maxima.values()):
        raise ValueError("Invalid all-window relative errors")
    coverage = {}
    launches = {}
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
        if sweep:
            width = int(mode.removeprefix("grouped").removeprefix("short"))
            threads = width * work["lanes"]
            expected = {"threads": threads, "groups": 8192 // width, "scratch": 16 * threads,
                        "strategy": 2 if mode.startswith("short") else 0}
            if row["launch"] != expected:
                raise ValueError(f"Unexpected packed dispatch: {row['launch']}")
            launches[mode] = row["launch"]
        coverage[mode] = work
    if any(work != coverage[reference] for work in coverage.values()):
        raise ValueError("Resident work differs from reference")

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
                oracle = oracle_rows(pos, charges, targets)
                item["vs_direct"] = {"force": errors(force, direct), "energy": energy_error(energy, direct_energy),
                                     "direct_force_balance": force_balance(direct),
                                     "tree_vs_float64_32": errors(force[targets], oracle),
                                     "direct_vs_float64_32": errors(direct[targets], oracle)}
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
    return {"launches": launches, "timing_ms": timing, "samples": samples, "baseline_over_mode_ratios": paired,
            "matched_final_work": coverage[reference], "frames": frames, "max_relative_vs_baseline": maxima,
            "partition": {"frame": 1, "split_x_nm": split, "sites": [left, ATOM_COUNT - left], "cross": cross}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", help="Compiled Crystal benchmark; omit for input checks")
    parser.add_argument("--sweep", action="store_true", help="Sweep grouped/short target sizes; grouped4 is the reference")
    args = parser.parse_args()
    orders, reference = (SWEEP_ORDERS, "grouped4") if args.sweep else (ORDERS, "baseline")
    xyz = (load_coordinates(args.cif_gz) * np.float32(0.1)).astype("<f4")
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != ATOM_COUNT:
        raise ValueError("Nonfinite or coincident Float32 sites")
    charges = synthetic_charges(ATOM_COUNT)
    rng = np.random.Generator(np.random.PCG64(VELOCITY_SEED))
    velocity = rng.uniform(-0.3, 0.3, size=xyz.shape).astype("<f4")
    report = {"sha256": SHA256, "sites": ATOM_COUNT, "steps": STEPS, "dt_ps": DT_PS, "mass_da": MASS_DA,
              "charge_seed": 20261205, "velocity_seed": VELOCITY_SEED, "velocity_nm_ps": [-0.3, 0.3],
              "skin_nm": SKIN_NM, "theta": 0.35, "depth": 5, "orders": orders, "reference_mode": reference,
              "potential": "unchanged nonperiodic Coulomb", "timing": "resident end-to-end incl packing; GPU elapsed"}
    if args.binary:
        command = [args.binary] + (["--sweep"] if args.sweep else [])
        proc = subprocess.run(command, input=charges.tobytes() + xyz.tobytes() + velocity.tobytes(),
                              stdout=subprocess.PIPE, check=True)
        report.update(read_report(proc.stdout, xyz, velocity, charges, args.sweep))
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
