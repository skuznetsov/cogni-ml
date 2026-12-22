#!/usr/bin/env python3
"""CPU oracle and driver for bench_physics_spatial_index.cr (no GPU fallback)."""

import argparse
import hashlib
import json
import statistics
import subprocess

import gemmi
import numpy as np
from scipy.spatial import cKDTree

SHA256 = "ad3850b98af15b7d5c95b92aa134e7044799b6bf448b3416a8fe69791c602d3b"
ATOM_COUNT = 147982


def load_coordinates(path):
    with open(path, "rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected input SHA256: {digest}")
    structure = gemmi.read_structure(path)
    xyz = np.asarray(
        [(atom.pos.x, atom.pos.y, atom.pos.z)
         for chain in structure[0] for residue in chain for atom in residue],
        dtype="<f4",
    )
    if xyz.shape != (ATOM_COUNT, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Unexpected coordinates: {xyz.shape}")
    return xyz


def oracle(xyz, radius):
    """Count i<j in bounded batches using the declared FP32 expression."""
    tree = cKDTree(xyz)
    n = len(xyz)
    nominal = np.zeros(n, dtype=np.int64)
    r2 = np.float32(radius * radius)
    search_radius = float(radius * (1 + 8 * np.finfo(np.float32).eps))
    for start in range(0, n, 512):
        rows = tree.query_ball_point(xyz[start:start + 512], search_radius)
        for offset, neighbors in enumerate(rows):
            i = start + offset
            js = np.asarray(neighbors, dtype=np.intp)
            js = js[js > i]
            d = xyz[js] - xyz[i]
            d2 = (d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]) + d[:, 2] * d[:, 2]
            nominal[i] = np.count_nonzero(d2 <= r2)
    return nominal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", help="Compiled Crystal benchmark; omit for CPU oracle only")
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    xyz = load_coordinates(args.cif_gz)
    active = oracle(xyz, 10)
    candidates = oracle(xyz, 12)
    # Synthetic displacements, not dynamics. Every shift stays below half-skin.
    moved = xyz.copy()
    moved[::2, 0] += 0.375
    moved[1::2, 1] -= 0.375
    moved_active = oracle(moved, 10)
    changed = np.count_nonzero(active != moved_active)
    if not changed:
        raise ValueError("Displacement witness did not change any row")
    print(f"CPU moved 10 A: pairs={moved_active.sum()} changed_rows={changed}")
    for radius, counts in ((10, active), (12, candidates)):
        print(f"CPU {radius} A: pairs={counts.sum()}", flush=True)
    if not args.binary:
        return
    result = subprocess.run(
        [args.binary, str(args.iterations)], input=xyz.tobytes() + moved.tobytes(), stdout=subprocess.PIPE,
        check=True,
    )
    report = json.loads(result.stdout)
    candidate_totals = sorted({s["candidate_count"] for s in report["samples"]})
    print(f"GPU 12 A: pair_totals={candidate_totals}", flush=True)
    for key, expected in (("active_counts", active), ("moved_counts", moved_active)):
        counts = np.asarray(report.pop(key), dtype=np.int64)
        print(f"GPU 10 A {key}: pairs={counts.sum()}", flush=True)
        if counts.shape != expected.shape:
            raise ValueError(f"Unexpected GPU count shape: {counts.shape}")
        mismatches = np.flatnonzero(counts != expected)
        if len(mismatches):
            examples = [(int(i), int(expected[i]), int(counts[i])) for i in mismatches[:10]]
            raise ValueError(f"GPU count mismatches: {len(mismatches)}; "
                             f"(row, CPU, GPU) examples={examples}")
    for sample in report["samples"]:
        if sample["candidate_count"] != candidates.sum():
            raise ValueError(f"GPU 12 A: pairs={sample['candidate_count']}, "
                             f"CPU={candidates.sum()}")
        expected = moved_active if sample["mode"] == "moving" else active
        if sample["pair_count"] != expected.sum():
            raise ValueError("GPU summary and per-row active counts disagree")
    samples = report.pop("samples")
    print(json.dumps(report, sort_keys=True))
    for mode in ("build", "reuse", "moving"):
        for key in ("ms", "gpu_ms"):
            times = [s[key] for s in samples if s["mode"] == mode]
            if len(times) != args.iterations or not np.isfinite(times).all() or min(times) <= 0:
                raise ValueError(f"Invalid {mode} {key} samples")
            p10, p90 = np.percentile(times, [10, 90])
            print(f"{mode} {key}: n={len(times)} median={statistics.median(times):.3f} "
                  f"p10={p10:.3f} p90={p90:.3f}")
    print("Exact CPU/GPU counts match")


if __name__ == "__main__":
    main()
