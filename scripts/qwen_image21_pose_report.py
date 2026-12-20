"""Summarize a held-out pose run and localize twin signal loss before decode."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_student import digest
from qwen_image21_pose_audit import carrier, coordinates, read
from qwen_image21_pose_student import checked_rows, patch


def response(predicted, target):
    """Projection onto the target difference, including its sign."""
    reference = np.asarray(target).ravel().astype(np.complex128)
    received = np.asarray(predicted).ravel().astype(np.complex128)
    power = np.vdot(reference, reference).real
    if power < 1e-12 or not np.isfinite(power):
        raise ValueError("No reference contrast")
    return float(np.vdot(reference, received).real / power)


def summarize(cases):
    return dict(
        n=len(cases),
        all_marks=sum(c["mark_hits"] == 3 and not c["mark_extras"] for c in cases),
        **{
            k: sum(c[k] for c in cases)
            for k in ("detail_pass", "engraving_pass", "joint_pass", "opaque")
        },
        **{
            k: float(np.mean([c[k] for c in cases]))
            for k in (
                "object_mae_native",
                "object_mae_raw",
                "marks_mae_native",
                "engraving_mae_native",
                "engraving_mae_raw",
                "engraving_gain",
                "hole_iou",
                "background_mae",
                "halo_mae",
            )
        },
    )


def percentiles(values):
    times = np.asarray(values)
    if not np.isfinite(times).all() or times.min() <= 0:
        raise ValueError("Invalid timing")
    return dict(zip(("p50", "p95"), np.percentile(times, [50, 95]).tolist()))


def report(root, run, codec):
    rows = {r["key"]: r for r in checked_rows(root, True)}
    scores = json.loads((run / "score.json").read_text())
    cases = scores["cases"]
    records = list(map(json.loads, (run / "z/timing.jsonl").read_text().splitlines()))
    timings = {x["key"]: x for x in records}
    if (
        set(rows) != set(cases)
        or rows.keys() != timings.keys()
        or len(records) != len(rows)
    ):
        raise ValueError("Schedule and replay differ")
    for k, row in rows.items():
        t = timings[k]
        if t["source_sha256"] != digest(
            root / "z" / codec / (row["source"] + "_a.f32")
        ):
            raise ValueError("Source changed")
        if set(cases[k]) != set(t["ms"]) | {"raw_b", "decoded_b"}:
            raise ValueError("Missing or unexpected arm")
        for arm in t["ms"]:
            if t["sha256"][arm] != digest(run / "z" / f"{k}_{arm}.f32"):
                raise ValueError("Prediction changed")
    groups = dict(
        all=list(rows),
        diagonal=[k for k, r in rows.items() if not r["rotation"]],
        turn=[k for k, r in rows.items() if r["rotation"] and not (r["dx"] or r["dy"])],
        turn_diagonal=[
            k for k, r in rows.items() if r["rotation"] and (r["dx"] or r["dy"])
        ],
        without_twins=[k for k, r in rows.items() if r["twin_of"] is None],
    )
    result = {}
    for label, keys in groups.items():
        if not keys:
            continue
        group = result[label] = {}
        for arm in scores["arms"]:
            if not all(arm in cases[k] for k in keys):
                continue
            record = group[arm] = summarize([cases[k][arm] for k in keys])
            if arm in timings[keys[0]]["ms"]:
                samples = [timings[k]["ms"][arm] for k in keys]
                record["pose_medians_ms"] = percentiles([np.median(t) for t in samples])
                record["calls_ms"] = percentiles(
                    [t for sample in samples for t in sample]
                )
    times = re.findall(
        r"^decode (\w+) (\w+)_direct ms=([\d.]+)$",
        (run / "decode.log").read_text(),
        re.M,
    )
    if len(times) != len(rows) or {(m, k) for m, k, _ in times} != {
        (codec, k) for k in rows
    }:
        raise ValueError("Missing or duplicate native timings")
    result["native_decode_ms"] = percentiles([float(t) for _, _, t in times])
    with np.load(run / "tuned/norm.npz", allow_pickle=False) as norm:
        stats = tuple(norm[k] for k in ("mean", "std", "affine"))

    def latent(k, arm):
        f = run / ("target" if arm == "b" else "z") / f"{k}_{arm}.f32"
        return patch(read_z(f, CHANNELS[codec]), rows[k]["b"], stats)

    def stripe(k, folder):
        r = rows[k]
        src = read(folder / (r["source"] + "_a.png"))[0]
        return carrier(src[coordinates(dict(r, b=r["a"], rotation=0))])

    twins = result["twins"] = {}
    if len(scores["twins"]) != 8:
        raise ValueError("Expected two engraving pairs at four poses")
    for key, pair in scores["twins"].items():
        a, b = key.split("__")
        if (
            any(rows[a][k] != rows[b][k] for k in ("a", "b", "rotation"))
            or rows[b]["twin_of"] != rows[a]["identity"]
        ):
            raise ValueError("Mismatched twin pose")

        def delta(folder):
            return stripe(a, folder) - stripe(b, folder)

        target = latent(a, "b") - latent(b, "b")
        twins[key] = dict(
            decoded_source_vs_raw=response(delta(run / "png"), delta(root / "frames")),
            decoded_target_vs_raw=pair["decoded_b"]["response_gain_raw"],
            predicted_vs_raw=pair["direct"]["response_gain_raw"],
            latent_vs_target={
                arm: response(latent(a, arm) - latent(b, arm), target)
                for arm in ("base", "direct")
            },
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("codec", choices=CHANNELS)
    args = cli.parse_args()
    print(
        json.dumps(report(args.root, args.run, args.codec), indent=2, allow_nan=False)
    )
