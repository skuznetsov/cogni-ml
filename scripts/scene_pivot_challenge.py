"""Check template sensitivity and separate cause-aligned effects from signal size."""

import argparse
from pathlib import Path

import numpy as np

from scene_pivot_intervention import (
    contrast,
    endpoints,
    fields,
    key_for,
    load_field,
    unit,
)
from scene_pivot_layers import (
    ARMS,
    LAYERS,
    PAIRS,
    SPLIT,
    SUPPORTS,
    digest,
    profile,
    projected_response,
    read,
    response,
    save,
    swap_metrics,
)


def fixed_effect(delta, axis, near_recipient, reference_norm):
    """Use the same original final norm at all depths, with no cosine renormalization."""
    if not np.isfinite(reference_norm) or reference_norm <= 0:
        raise ValueError("Invalid reference response")
    change = delta.reshape(len(delta), -1) / reference_norm
    signed = change @ axis.ravel() * (-1 if near_recipient else 1)
    return np.column_stack((signed, np.linalg.norm(change, axis=1)))


def challenge(root, base, previous, rank, kind):
    work = root / kind
    prev = previous / kind
    stamps = read(prev / "fields.json")
    targets = endpoints(base, rank, kind)
    selected = read(work / "profiles.json")
    swaps = read(work / "swaps.json")
    if selected["sites"] != swaps["sites"]:
        raise ValueError("Inconsistent interventions")
    controls = read(work / "encode/fields.json")
    report = {"sites": selected["sites"], "arms": {}}
    baseline = {}
    for arm in ARMS:
        result = report["arms"][arm] = {}
        for branch, layer in selected["sites"].items():
            slot = 2 * layer + 1 + int(branch == "ffn")
            records = swaps["arms"][arm][branch]
            early, final, changes = [], [], []
            for j, i in enumerate(PAIRS):
                sources, _, _, t4, _, mask, _ = fields(base, prev, kind, i, stamps)
                alt = {
                    m: np.mean(
                        [
                            targets[i, v, m].astype(float) - z
                            for v, z in zip(SUPPORTS, sources)
                        ],
                        axis=0,
                    )
                    for m in SUPPORTS
                }
                if arm == "decoy":
                    sources = []
                    for v in SUPPORTS:
                        key = key_for(i, v)
                        path = work / "encode" / (key + ".f32")
                        if controls[key][1] != digest(path):
                            raise ValueError("Changed control")
                        sources.append(load_field(path, kind))
                baseline[arm, i] = np.linalg.norm(
                    (sources[0].astype(float) - sources[1])[mask]
                )
                axis = unit(t4["near"][mask]) - unit(t4["far"][mask])
                signal, clean = [], []
                for folder, prefix in (("trace", ""), ("patch", branch + "-")):
                    clean.append(
                        [
                            response(work / folder, kind, arm, i, v, prefix)
                            for v in SUPPORTS
                        ]
                    )
                    signal.append(
                        [
                            projected_response(
                                work / folder, kind, arm, i, v, mask, prefix
                            )
                            for v in SUPPORTS
                        ]
                    )
                pair = []
                for side, (before, after) in enumerate(zip(*signal)):
                    norm = np.linalg.norm(clean[0][side][mask])
                    if not np.array_equal(before[:slot], after[:slot]):
                        raise ValueError(
                            "Response changed upstream of the intervention"
                        )
                    # Reproduce the primary readout before challenging it.
                    for a, reference, expected in (
                        (before, None, selected["arms"][arm][j]["views"][side]["gaps"]),
                        (after, norm, records["trajectories"][j][side]),
                    ):
                        np.testing.assert_allclose(
                            profile(a, t4, mask, reference)[0],
                            expected,
                            atol=1e-10,
                            rtol=0,
                        )
                    pair.append(
                        [
                            profile(before, alt, mask)[0][slot],
                            profile(after, alt, mask, norm)[0][slot],
                        ]
                    )
                    changes.append(fixed_effect(after - before, axis, side == 0, norm))
                early.append(pair)
                final.append([contrast(c, alt, mask) for c in clean])
            by_depth = np.array(changes)
            result[branch] = {
                "alternate_immediate": swap_metrics(*np.moveaxis(early, 2, 0)),
                "alternate_final": swap_metrics(*np.moveaxis(final, 1, 0)),
                "held_fixed_signed_and_l2": by_depth[2 * SPLIT :].mean(axis=0).tolist(),
            }
    report["median_control_ratio"] = float(
        np.median([baseline["decoy", i] / baseline["real", i] for i in PAIRS])
    )
    save(work / "challenge.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=LAYERS)
    for arg in ("base", "previous", "rank", "root"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    challenge(a.root, a.base, a.previous, a.rank, a.kind)
