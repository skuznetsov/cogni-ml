#!/usr/bin/env python3
"""Compare hierarchical and all-pairs GPU Coulomb on a pinned geometry.

Charges are synthetic, not a physical parameterization: NumPy PCG64 seed
20261205 selects uniformly from [-0.75, -0.5, -0.25, 0.25, 0.5, 0.75].
The independent Float64 oracle evaluates only 32 evenly spaced target rows.
"""

import argparse
import json
import statistics
import subprocess

import gemmi
import numpy as np

from bench_physics_spatial_index import ATOM_COUNT, SHA256, load_coordinates

COULOMB_K = 138.93545764438198


def synthetic_charges(n):
    values = np.array([-0.75, -0.5, -0.25, 0.25, 0.5, 0.75], dtype="<f4")
    rng = np.random.Generator(np.random.PCG64(20261205))
    return values[rng.integers(0, len(values), size=n)]


def oracle_rows(xyz, charges, targets, exclusions=()):
    """Unsoftened Coulomb force K sum_j qi*qj*(ri-rj)/|ri-rj|^3, j != i."""
    positions = xyz.astype(np.float64)
    q = charges.astype(np.float64)
    result = []
    for i in targets:
        delta = positions[i] - positions
        r2 = np.einsum("ij,ij->i", delta, delta)
        r2[i] = np.inf
        if len(exclusions):
            # Remove both orientations directly in the independent Float64 sum.
            r2[exclusions[exclusions[:, 0] == i, 1]] = np.inf
            r2[exclusions[exclusions[:, 1] == i, 0]] = np.inf
        if np.any(r2 == 0):
            raise ValueError("Coincident sites make unsoftened Coulomb singular")
        result.append(COULOMB_K * np.sum(delta * (q[i] * q / (r2 * np.sqrt(r2)))[:, None], axis=0))
    return np.asarray(result)


def errors(actual, reference):
    diff = actual.astype(np.float64) - reference.astype(np.float64)
    denom = np.linalg.norm(reference.astype(np.float64))
    return {"relative_l2": float(np.linalg.norm(diff) / denom) if denom else None,
            "max_abs_component": float(np.max(np.abs(diff)))}


def force_balance(forces):
    vectors = forces.astype(np.float64)
    net = np.linalg.norm(vectors.sum(axis=0))
    total = np.linalg.norm(vectors, axis=1).sum()
    return {"net_norm": float(net), "net_per_site": float(net / len(vectors)),
            "net_over_sum_of_norms": float(net / total) if total else None}


def timing_summary(samples, expected, represented):
    if len(samples) != expected:
        raise ValueError("Unexpected sample count")
    for s in samples:
        if (not all(np.isfinite(s[k]) for k in ("wall_ms", "gpu_ms", "energy"))
                or min(s["wall_ms"], s["gpu_ms"]) <= 0
                or s["represented_interactions"] != represented
                or min(s["direct_interactions"], s["accepted_cells"]) < 0):
            raise ValueError(f"Invalid sample: {s}")
    return {key: {"median": statistics.median(s[key] for s in samples),
                  "p10": float(np.percentile([s[key] for s in samples], 10)),
                  "p90": float(np.percentile([s[key] for s in samples], 90))}
            for key in ("wall_ms", "gpu_ms")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", help="Compiled Crystal benchmark; omit for input checks")
    parser.add_argument("--tree-iterations", type=int, default=10)
    parser.add_argument("--direct-iterations", type=int, default=2)
    parser.add_argument("--theta", type=float, default=0.35)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--mutual", action="store_true", help="also compare the mutual cell-pair tree")
    args = parser.parse_args()
    if (min(args.tree_iterations, args.direct_iterations, args.depth) < 1
            or not np.isfinite(args.theta) or args.theta <= 0):
        parser.error("iterations, depth and finite theta must be positive")

    # The shared loader verifies SHA256, first-model site count and finiteness.
    xyz = (load_coordinates(args.cif_gz) * np.float32(0.1)).astype("<f4")
    if len(np.unique(xyz, axis=0)) != ATOM_COUNT:
        raise ValueError("Coincident Float32 sites after conversion to nm")
    block = gemmi.cif.read(args.cif_gz).sole_block()
    formal = list(block.find_values("_atom_site.pdbx_formal_charge"))
    charges = synthetic_charges(ATOM_COUNT)
    print(json.dumps({"sha256": SHA256, "sites": ATOM_COUNT, "unique_xyz_nm": ATOM_COUNT,
                      "formal_charge_present": sum(v not in ("?", ".") for v in formal),
                      "formal_charge_rows": len(formal), "charge_seed": 20261205,
                      "input_units": "nm", "charge_model": "synthetic PCG64"}), flush=True)
    if not args.binary:
        return

    targets = np.linspace(0, ATOM_COUNT - 1, 32, dtype=np.int64)
    reference = oracle_rows(xyz, charges, targets)
    command = [args.binary, str(args.tree_iterations), str(args.direct_iterations),
               str(args.theta), str(args.depth)]
    if args.mutual:
        command.append("--mutual")
    proc = subprocess.run(command,
                          input=charges.tobytes() + xyz.tobytes(), stdout=subprocess.PIPE, check=True)
    header, sep, payload = proc.stdout.partition(b"\n")
    modes = ("tree", "direct", "mutual") if args.mutual else ("tree", "direct")
    if not sep or len(payload) != len(modes) * ATOM_COUNT * 3 * 4:
        raise ValueError("Malformed benchmark output")
    report = json.loads(header)
    if (report["atom_count"], report["theta"], report["depth"]) != (ATOM_COUNT, args.theta, args.depth):
        raise ValueError("Benchmark configuration mismatch")
    forces = np.frombuffer(payload, dtype="<f4").reshape(len(modes), ATOM_COUNT, 3)
    if not np.isfinite(forces).all():
        raise ValueError("Non-finite force output")
    represented = ATOM_COUNT * (ATOM_COUNT - 1)
    summary = {}
    for mode in modes:
        iterations = args.direct_iterations if mode == "direct" else args.tree_iterations
        summary[mode] = timing_summary(report[mode], iterations, represented)
        if mode != "direct" and args.theta == 0.35 and args.depth == 5 and any(
                s["accepted_cells"] <= 0 or s["direct_interactions"] >= represented for s in report[mode]):
            raise ValueError(f"Pinned {mode} run did not exercise the hierarchical traversal")
    tree_energy = report["tree"][-1]["energy"]
    direct_energy = report["direct"][-1]["energy"]
    energy_diff = abs(tree_energy - direct_energy)
    output = {
        "theta": args.theta, "depth": args.depth, "timings_ms": summary,
        "force_tree_vs_direct": errors(forces[0], forces[1]),
        "energy_abs_error": energy_diff,
        "energy_relative_error": energy_diff / abs(direct_energy) if direct_energy else None,
        "sampled_force_tree_vs_float64": errors(forces[0, targets], reference),
        "sampled_force_direct_vs_float64": errors(forces[1, targets], reference),
        "force_balance": {mode: force_balance(f) for mode, f in zip(modes, forces)},
        "raw_samples": {mode: report[mode] for mode in modes},
    }
    if args.mutual:
        split = (float(xyz[:, 0].min()) + float(xyz[:, 0].max())) / 2
        left = int(np.count_nonzero(xyz[:, 0].astype(np.float64) < split))
        if split != report["split_x_nm"] or not 0 < left < ATOM_COUNT:
            raise ValueError("Invalid partition for action/reaction probe")
        cross = {}
        for mode in modes:
            vectors = np.asarray(report["cross_forces"][mode], dtype=np.float64)
            if vectors.shape != (2, 3) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
                raise ValueError(f"Invalid intergroup forces for {mode}")
            cross[mode] = {"forces": vectors.tolist(), "balance": force_balance(vectors)}
        output["partition"] = {"split_x_nm": split, "sites": [left, ATOM_COUNT - left], "cross": cross}
        mutual_energy_diff = abs(report["mutual"][-1]["energy"] - direct_energy)
        output.update({"force_mutual_vs_direct": errors(forces[2], forces[1]),
                       "energy_mutual_abs_error": mutual_energy_diff,
                       "energy_mutual_relative_error": mutual_energy_diff / abs(direct_energy) if direct_energy else None,
                       "sampled_force_mutual_vs_float64": errors(forces[2, targets], reference)})
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
