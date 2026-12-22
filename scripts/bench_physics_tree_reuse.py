#!/usr/bin/env python3
"""Compare mutual Coulomb rebuild/reuse on synthetic moving 7ST6 frames.

Motion is fixed per-site linear drift, not molecular dynamics. The exact GPU
sum is evaluated untimed on every frame. The intergroup probe uses frame 1.
"""

import argparse
import json
import subprocess

import numpy as np

from bench_physics_tree_coulomb import (
    ATOM_COUNT, SHA256, errors, force_balance, load_coordinates,
    synthetic_charges, timing_summary,
)

FRAMES = 12
SKIN_NM = 0.005
SPEED_NM = 0.0008
MOTION_SEED = 20261206
REBUILDS = [0, 7]


def moving_frames(xyz):
    rng = np.random.Generator(np.random.PCG64(MOTION_SEED))
    direction = rng.normal(size=xyz.shape)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    speed = rng.uniform(0.25, 1.0, size=len(xyz)) * SPEED_NM
    speed[0] = SPEED_NM
    velocity = direction * speed[:, None]
    initial = xyz.astype(np.float64)
    frames = [(initial + t * velocity).astype("<f4") for t in range(FRAMES)]
    for frame in frames:
        if not np.isfinite(frame).all() or len(np.unique(frame, axis=0)) != ATOM_COUNT:
            raise ValueError("Nonfinite or coincident Float32 sites")
    return frames


def energy_error(actual, reference):
    diff = abs(actual - reference)
    return {"absolute": diff, "relative": diff / abs(reference) if reference else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif_gz", help="Pinned deposited 7ST6.cif.gz")
    parser.add_argument("--binary", help="Compiled Crystal benchmark; omit for input checks")
    args = parser.parse_args()
    xyz = (load_coordinates(args.cif_gz) * np.float32(0.1)).astype("<f4")
    charges = synthetic_charges(ATOM_COUNT)
    frames = moving_frames(xyz)
    report = {"sha256": SHA256, "sites": ATOM_COUNT, "frames": FRAMES,
              "charge_seed": 20261205, "motion_seed": MOTION_SEED,
              "max_speed_nm_per_frame": SPEED_NM, "skin_nm": SKIN_NM,
              "motion": "synthetic linear drift, not MD", "theta": 0.35, "depth": 5}
    if not args.binary:
        print(json.dumps(report, indent=2))
        return

    data = b"".join([charges.tobytes()] + [frame.tobytes() for frame in frames])
    proc = subprocess.run([args.binary], input=data, stdout=subprocess.PIPE, check=True)
    output, offset = proc.stdout, 0
    rows = []
    samples = {"rebuild": [], "reuse": [], "padded": []}
    build_counts = None
    represented = ATOM_COUNT * (ATOM_COUNT - 1)
    force_bytes = ATOM_COUNT * 3 * 4
    for t in range(FRAMES):
        end = output.index(b"\n", offset)
        header = json.loads(output[offset:end])
        offset = end + 1
        if header["frame"] != t or header["skin_nm"] != SKIN_NM or not np.isfinite(header["direct_energy"]):
            raise ValueError("Invalid frame header")
        forces = []
        for _ in range(4):
            force = np.frombuffer(output, dtype="<f4", count=ATOM_COUNT * 3,
                                  offset=offset).reshape(ATOM_COUNT, 3)
            offset += force_bytes
            if not np.isfinite(force).all():
                raise ValueError("Nonfinite force")
            forces.append(force)
        full, cached, padded, direct = forces
        for mode in samples:
            s = header[mode]
            if (s["rebuilt"] != (mode != "reuse" or t in REBUILDS)
                    or min(s["direct_interactions"], s["accepted_cells"]) <= 0
                    or (s["rebuilt"] and (s["replayed_cells"] or s["rewalked_cells"]))
                    or (not s["rebuilt"] and s["replayed_cells"] <= 0)):
                raise ValueError(f"Invalid {mode} traversal at frame {t}: {s}")
            samples[mode].append(s)
        reuse = header["reuse"]
        if reuse["rebuilt"]:
            build_counts = header["padded"]
        if any(reuse[k] != build_counts[k] for k in ("accepted_cells", "direct_interactions")):
            raise ValueError(f"Changed interaction partition within build interval at frame {t}")
        rows.append({"frame": t, "rebuilt": reuse["rebuilt"], "replayed_cells": reuse["replayed_cells"],
                     "rewalked_cells": reuse["rewalked_cells"],
                     "force_reuse_vs_rebuild": errors(cached, full),
                     "force_reuse_vs_padded": errors(cached, padded),
                     "force_padded_vs_direct": errors(padded, direct),
                     "force_rebuild_vs_direct": errors(full, direct),
                     "force_reuse_vs_direct": errors(cached, direct),
                     "energy_reuse_vs_rebuild": energy_error(reuse["energy"], header["rebuild"]["energy"]),
                     "energy_reuse_vs_padded": energy_error(reuse["energy"], header["padded"]["energy"]),
                     "energy_padded_vs_direct": energy_error(header["padded"]["energy"], header["direct_energy"]),
                     "energy_rebuild_vs_direct": energy_error(header["rebuild"]["energy"], header["direct_energy"]),
                     "energy_reuse_vs_direct": energy_error(reuse["energy"], header["direct_energy"]),
                     "force_balance": {"rebuild": force_balance(full), "reuse": force_balance(cached),
                                       "padded": force_balance(padded), "direct": force_balance(direct)}})

    cross_header = json.loads(output[offset:])
    split = (float(xyz[:, 0].min()) + float(xyz[:, 0].max())) / 2
    left = int(np.count_nonzero(xyz[:, 0].astype(np.float64) < split))
    if cross_header["probe_frame"] != 1 or cross_header["split_x_nm"] != split or not 0 < left < ATOM_COUNT:
        raise ValueError("Invalid fixed partition")
    cross = {}
    for mode in ("rebuild", "reuse", "padded", "direct"):
        vectors = np.asarray(cross_header["cross"][mode], dtype=np.float64)
        if vectors.shape != (2, 3) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError(f"Invalid intergroup force for {mode}")
        cross[mode] = {"forces": vectors.tolist(), "balance": force_balance(vectors)}
    for mode in samples:
        cross[mode]["vs_direct"] = errors(np.asarray(cross[mode]["forces"]), np.asarray(cross["direct"]["forces"]))

    timings = {}
    for mode, values in samples.items():
        summary = timing_summary(values, FRAMES, represented)
        for key in ("wall_ms", "gpu_ms"):
            summary[key]["total"] = sum(s[key] for s in values)
        timings[mode] = summary
    report.update({"timings_ms": timings, "raw_samples": samples, "per_frame": rows,
                   "partition": {"frame": 1, "split_x_nm": split, "sites": [left, ATOM_COUNT - left],
                                 "cross": cross}})
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
