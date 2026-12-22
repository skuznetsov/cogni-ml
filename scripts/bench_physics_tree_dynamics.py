#!/usr/bin/env python3
"""Compare resident and host-stepwise velocity Verlet on pinned 7ST6.

Synthetic charges and velocities are not a physical parameterization. The
direct GPU sum is evaluated at each path's actual positions, outside timing.
"""

import argparse
import json
import subprocess

import numpy as np

from bench_physics_tree_coulomb import (
    ATOM_COUNT, SHA256, errors, force_balance, load_coordinates, oracle_rows, synthetic_charges,
)

STEPS = 3
DT_PS = 0.0001
MASS_DA = 12.0
SKIN_NM = 0.005
VELOCITY_SEED = 20261207
WINDOWS = 6


def distribution(values):
    return dict(zip(("p10", "median", "p90"),
                    map(float, np.percentile(values, [10, 50, 90]))))


def rms_difference(a, b):
    delta = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(delta * delta)))


def energy_error(actual, reference):
    absolute = abs(actual - reference)
    return {"absolute": absolute, "relative": absolute / abs(reference) if reference else None}


def momentum_drift(velocity, initial):
    delta = MASS_DA * (velocity.astype(np.float64) - initial.astype(np.float64)).sum(axis=0)
    scale = MASS_DA * np.linalg.norm(initial.astype(np.float64), axis=1).sum()
    return {"norm": float(np.linalg.norm(delta)), "over_initial_sum_norms": float(np.linalg.norm(delta) / scale)}


def read_report(output, xyz, velocity):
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

    if line() != {"steps": STEPS, "dt_ps": DT_PS, "mass_da": MASS_DA,
                  "skin_nm": SKIN_NM, "paired_windows": WINDOWS}:
        raise ValueError("Crystal/Python dynamics settings disagree")
    samples = {"host": [], "resident": []}
    for window in range(WINDOWS):
        order = ("host", "resident") if window % 2 == 0 else ("resident", "host")
        for mode in order:
            row = line()
            if (row["window"], row["mode"]) != (window, mode):
                raise ValueError("Unexpected paired window")
            s = row["sample"]
            if (not np.isfinite([s["wall_ms"], s["gpu_ms"]]).all()
                    or min(s["wall_ms"], s["gpu_ms"]) <= 0
                    or min(s["command_buffers"], s["waits"], s["builds"], s["hits"]) < 1
                    or s["builds"] + s["hits"] != STEPS + 1
                    or s["waits"] != s["command_buffers"]
                    or (mode == "resident" and s["command_buffers"] != 1)):
                raise ValueError(f"Invalid {mode} sample: {s}")
            samples[mode].append(s)

    frames = []
    for i in range(STEPS + 1):
        header = line()
        if header["frame"] != i or not np.isfinite([header[k] for k in (
                "host_energy", "resident_energy", "host_direct_energy", "resident_direct_energy")]).all():
            raise ValueError("Invalid frame header")
        row = {"frame": i}
        states = {}
        for mode in samples:
            pos, vel, force, direct = (floats() for _ in range(4))
            states[mode] = (pos, vel, force)
            if i == 0 and (not np.array_equal(pos, xyz) or not np.array_equal(vel, velocity)):
                raise ValueError(f"{mode} changed initial state")
            row[mode] = {"force_vs_same_position_direct": errors(force, direct),
                         "energy_vs_same_position_direct": energy_error(
                             header[f"{mode}_energy"], header[f"{mode}_direct_energy"]),
                         "force_balance": force_balance(force),
                         "direct_force_balance": force_balance(direct),
                         "momentum_drift": momentum_drift(vel, velocity)}
            if i == STEPS:
                targets = np.linspace(0, ATOM_COUNT - 1, 32, dtype=np.int64)
                reference = oracle_rows(pos, synthetic_charges(ATOM_COUNT), targets)
                row[mode]["final_32_rows_vs_float64"] = {
                    "tree": errors(force[targets], reference),
                    "direct": errors(direct[targets], reference),
                }
        hp, hv, hf = states["host"]
        rp, rv, rf = states["resident"]
        row["resident_vs_host"] = {"position_rms_nm": rms_difference(rp, hp),
                                   "velocity_rms_nm_ps": rms_difference(rv, hv),
                                   "energy": energy_error(header["resident_energy"], header["host_energy"]),
                                   "force": errors(rf, hf)}
        frames.append(row)

    probe = line()
    if offset != len(output) or probe["probe_frame"] != 1:
        raise ValueError("Unexpected trailing data or probe frame")
    split = (float(xyz[:, 0].min()) + float(xyz[:, 0].max())) / 2
    left = int(np.count_nonzero(xyz[:, 0].astype(np.float64) < split))
    if probe["split_x_nm"] != split or not 0 < left < ATOM_COUNT:
        raise ValueError("Invalid fixed partition")
    cross = {}
    for mode in ("host", "resident", "host_direct", "resident_direct"):
        vectors = np.asarray(probe["cross"][mode], dtype=np.float64)
        if vectors.shape != (2, 3) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError(f"Invalid intergroup vectors: {mode}")
        cross[mode] = {"forces": vectors.tolist(), "balance": force_balance(vectors)}
    for mode in samples:
        actual = np.asarray(cross[mode]["forces"])
        reference = np.asarray(cross[f"{mode}_direct"]["forces"])
        cross[mode]["vs_direct"] = errors(actual, reference)
        cross[mode]["group_relative_l2"] = [errors(a, b)["relative_l2"] for a, b in zip(actual, reference)]
    timing = {mode: {key: distribution([s[key] for s in rows]) for key in ("wall_ms", "gpu_ms")}
              for mode, rows in samples.items()}
    ratios = [h["wall_ms"] / r["wall_ms"] for h, r in zip(samples["host"], samples["resident"])]
    return {"timing_ms": timing, "paired_wall_speedup_host_over_resident": distribution(ratios),
            "paired_wall_ratios": ratios, "samples": samples, "frames": frames,
            "partition": {"frame": 1, "split_x_nm": split, "sites": [left, ATOM_COUNT - left], "cross": cross}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", help="Compiled Crystal benchmark; omit for input checks")
    args = parser.parse_args()
    xyz = (load_coordinates(args.cif_gz) * np.float32(0.1)).astype("<f4")
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != ATOM_COUNT:
        raise ValueError("Nonfinite or coincident Float32 sites")
    charges = synthetic_charges(ATOM_COUNT)
    rng = np.random.Generator(np.random.PCG64(VELOCITY_SEED))
    velocity = rng.uniform(-0.3, 0.3, size=xyz.shape).astype("<f4")
    report = {"sha256": SHA256, "sites": ATOM_COUNT, "steps": STEPS, "dt_ps": DT_PS,
              "mass_da": MASS_DA, "charge_seed": 20261205, "velocity_seed": VELOCITY_SEED,
              "velocity_nm_ps": [-0.3, 0.3], "skin_nm": SKIN_NM, "theta": 0.35,
              "depth": 5, "paired_windows": WINDOWS, "potential": "unchanged nonperiodic Coulomb"}
    if args.binary:
        proc = subprocess.run([args.binary], input=charges.tobytes() + xyz.tobytes() + velocity.tobytes(),
                              stdout=subprocess.PIPE, check=True)
        report.update(read_report(proc.stdout, xyz, velocity))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
