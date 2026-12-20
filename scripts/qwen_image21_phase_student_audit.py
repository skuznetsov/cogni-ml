#!/usr/bin/env python3
"""Audit one-pass phase corrections without model execution.

Static, carry and fold methods check the recorded parent support and bypass only.
Guided metrics compare against the original 32-step refined Teacher for
reference only, since the guided objective differs.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

CHANNELS = {"qwen": 64, "ideogram": 128}
SUPPORT_ONLY = (
    "static_luma",
    "static_rgb",
    "carry_luma",
    "carry_rgb",
    "deep_rgb",
    "fold_rgb",
    "fold_features",
    "ch12",
    "ch32",
    "ch64",
    "chfull",
    "feature8",
    "feature32",
    "rgb48",
    "hybrid40",
    "hybrid48",
)
METHODS = (
    "student",
    "visual",
    "multi",
    "regional",
    "continued",
    "spectral",
    "guided",
    *SUPPORT_ONLY,
)
STRIDES = {"qwen": 16, "ideogram": 8}
SWEEP_KEYS = {f"p{i:02d}{axis}" for i in range(1, 16) for axis in ("x", "y")}
CONTROL_KEYS = {
    "zero",
    "whole_x",
    "whole_y",
    "old_00",
    "old_12",
    "swap_x",
    "swap_y",
    "minus_x",
    "minus_y",
}


def unique_records(records):
    result = {}
    for record in records:
        key = record["key"]
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z0-9_]+", key)
            or key in result
        ):
            raise ValueError(f"Invalid or duplicate key {key!r}")
        result[key] = record
    if not result:
        raise ValueError("Empty records")
    return result


def latent(path, channels):
    data = path.read_bytes()
    if len(data) != 12 * 12 * channels * 4:
        raise ValueError(f"Invalid latent size: {path}")
    array = np.frombuffer(data, dtype="<f4").reshape(12, 12, channels)
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite latent: {path}")
    return array


def sums(gated, refined, student):
    """Accumulate in float64 so pooling weights each scalar equally."""
    teacher = refined.astype(np.float64) - gated
    predicted = student.astype(np.float64) - gated
    return dict(
        error=float(np.square(predicted - teacher).sum()),
        teacher=float(np.square(teacher).sum()),
        student=float(np.square(predicted).sum()),
        dot=float((teacher * predicted).sum()),
    )


def energy(items):
    totals = {
        k: sum(item[k] for item in items)
        for k in ("error", "teacher", "student", "dot")
    }
    denominator = (totals["teacher"] * totals["student"]) ** 0.5
    return dict(
        n=len(items),
        normalized_squared_error=totals["error"] / totals["teacher"]
        if totals["teacher"]
        else None,
        gated_normalized_squared_error=1.0 if totals["teacher"] else None,
        cosine=totals["dot"] / denominator if denominator else None,
        sums=totals,
    )


def summarize(items):
    return dict(
        **energy([i["sums"] for i in items]),
        outside_support_student_tokens=sum(
            i["outside_support_student_tokens"] for i in items
        ),
        outside_support_teacher_tokens=sum(
            i["outside_support_teacher_tokens"] for i in items
        ),
    )


def split_cells(selected, stationary):
    """Use both silhouettes only for post-hoc scoring of frozen predictions."""
    occupied = (~stationary).reshape(12, 16, 12, 16).any(axis=(1, 3))
    return {"object": selected & occupied, "ring": selected & ~occupied}


def run(root, codec, method="student", localize=False):
    if method not in METHODS:
        raise ValueError("Unknown student method")
    if method == "guided" and codec != "qwen":
        raise ValueError("Guided Teacher is Qwen only")
    if method in SUPPORT_ONLY and localize:
        raise ValueError("Localization requires a matching Teacher objective")
    rows = unique_records(json.loads((root / "rows.json").read_text()))
    logs = unique_records(
        json.loads(line)
        for line in (root / f"refine-{codec}.log").read_text().splitlines()
        if line.strip()
    )
    if set(rows) != SWEEP_KEYS | CONTROL_KEYS:
        raise ValueError("Expected all 30 sweep moves and 9 controls")
    if rows.keys() != logs.keys():
        raise ValueError("Refine log keys differ from row keys")
    parts = {}
    if localize:
        from qwen_image21_phase_background import read_rgb, regions

        parts = {"object": [], "ring": []}
    cases = {}
    groups = {"x": [], "y": [], "pooled": []}
    for key, row in rows.items():
        dx, dy = row["dx"], row["dy"]
        if type(dx) is not int or type(dy) is not int or (dx and dy):
            raise ValueError(f"Invalid axis move: {key}")
        src = latent(root / "z" / codec / f"{key}_a.f32", CHANNELS[codec])
        out = root / "out" / codec
        gated, refined, student = [
            latent(out / f"{key}_{name}.f32", CHANNELS[codec])
            for name in ("gated", "refined", method)
        ]
        selected = (gated != src).any(axis=-1)
        bypass = (dx or dy) % STRIDES[codec] == 0
        log = logs[key]
        if bypass:
            if log.get("bypass") is not True or "tokens" in log:
                raise ValueError(f"Invalid bypass log: {key}")
        elif (
            log.get("bypass")
            or type(log.get("tokens")) is not int
            or log["tokens"] != int(selected.sum())
        ):
            raise ValueError(f"Selected token count differs from refine log: {key}")
        png = root / "png" / codec
        png_bytes = [
            (png / f"{key}_{name}.png").read_bytes()
            for name in ("gated", "refined", method)
        ]
        if bypass:
            if (
                refined.tobytes() != gated.tobytes()
                or student.tobytes() != gated.tobytes()
            ):
                raise ValueError(f"Stride bypass latent differs: {key}")
            if not (png_bytes[0] == png_bytes[1] == png_bytes[2]):
                raise ValueError(f"Stride bypass PNG differs: {key}")
        if dx == dy == 0 and student.tobytes() != src.tobytes():
            raise ValueError(f"Zero move differs from source: {key}")
        item = dict(
            selected_tokens=int(selected.sum()),
            bypass=bypass,
            outside_support_student_tokens=int(
                (
                    (student.view("<u4") != gated.view("<u4")).any(axis=-1) & ~selected
                ).sum()
            ),
            outside_support_teacher_tokens=int(
                (
                    (refined.view("<u4") != gated.view("<u4")).any(axis=-1) & ~selected
                ).sum()
            ),
            **(
                {}
                if method in SUPPORT_ONLY
                else dict(sums=sums(gated, refined, student))
            ),
        )
        if method in SUPPORT_ONLY and (
            item["outside_support_student_tokens"]
            or item["outside_support_teacher_tokens"]
        ):
            raise ValueError(f"Correction outside parent support: {key}")
        cases[key] = item
        # Calibration controls can also be fractional. Only the named sweep is pooled.
        match = re.fullmatch(r"p(\d{2})([xy])", key)
        if match and 1 <= int(match[1]) <= 15:
            axis = match[2]
            if (dx, dy) != ((int(match[1]), 0) if axis == "x" else (0, int(match[1]))):
                raise ValueError(f"Sweep key and displacement disagree: {key}")
            if not bypass:
                groups[axis].append(item)
                groups["pooled"].append(item)
                if localize:
                    mask = read_rgb(root / "masks" / f"{key}_b.png")
                    stationary = regions(mask, dx, dy)["stationary"]
                    for name, cells in split_cells(selected, stationary).items():
                        parts[name].append(
                            sums(gated[cells], refined[cells], student[cells])
                        )
    if not groups["pooled"]:
        raise ValueError("No fractional sweep moves")
    return dict(
        codec=codec,
        method=method,
        **(
            {
                "reference_note": "Original 32-step refined Teacher, comparison only; guided uses a different objective."
            }
            if method == "guided"
            else {}
        ),
        groups={
            k: (
                dict(
                    n=len(v),
                    outside_support_student_tokens=sum(
                        i["outside_support_student_tokens"] for i in v
                    ),
                    outside_support_teacher_tokens=sum(
                        i["outside_support_teacher_tokens"] for i in v
                    ),
                )
                if method in SUPPORT_ONLY
                else summarize(v)
            )
            for k, v in groups.items()
        },
        cases=cases,
        regions={name: energy(values) for name, values in parts.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("--method", choices=METHODS, default="student")
    parser.add_argument(
        "--localize",
        action="store_true",
        help="Use scoring masks for a post-hoc breakdown",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.root, args.codec, args.method, args.localize), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
