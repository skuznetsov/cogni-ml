"""Paired bend study. Read the deployed projection, never an RGB surrogate."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from qwen_image21_scene_bend_depth import (
    ANGLES,
    GRID,
    MODELS,
    anchor_stats,
    check_fields,
    norm,
    radians,
    read_image,
    rigs,
    sample,
)
from qwen_image21_scene_bend_folds import fold_candidates, sleeve_detail
from qwen_image21_scene_bend_ghost import ghost
from qwen_image21_scene_connectivity_verify import motion

STAGES = ("baseline", "donor", "corrected")
STRESS = "ninja22_072"


def check_delta(path, width, ref, edited, rig, d):
    idx = np.fromfile(path.with_suffix(".idx"), "<i4")
    if len(idx) and (
        idx[0] < 0 or idx[-1] >= 192**2 or (idx[1:] <= idx[:-1]).any() or not d
    ):
        raise ValueError(f"invalid sparse rows {path}")
    if path.with_suffix(".f32").stat().st_size != len(idx) * 4 * width:
        raise ValueError(f"invalid residual size {path}")
    region = np.zeros(192**2, bool)
    region[idx] = True
    bounds = (norm(GRID - rig["elbow"]) <= 17) | (norm(GRID - rig["palm"]) <= 30)
    if (region.reshape(192, 192) & ~bounds).any():
        raise ValueError(f"nonlocal sparse rows {path}")
    allowed = ndi.binary_dilation(region.reshape(192, 192), structure=np.ones((3, 3)))
    changed = np.any(edited != ref, axis=-1)
    if (changed & ~allowed).any():
        raise ValueError(f"nonlocal residual {path}")
    if (changed & (norm(GRID - rig["targets"][str(d)]) <= 8)).any():
        raise ValueError(f"target patch changed {path}")
    return int(changed.sum())


def evaluate(out, base, model, key, rig, rest, mask, d, field):
    name = f"{key}-{d}"
    reference = base / model / "final" / (name + ".png")
    before = read_image(reference)
    sleeve = (norm(GRID - rig["elbow"]) <= 17) & (
        sample(mask[..., None], field)[..., 0] > 0.98
    )
    x, y = rig["elbow"]
    left, top = max(0, x - 24), max(0, y - 24)
    box = np.s_[top : y + 25, left : x + 25]
    valid = sleeve[box]
    moved = norm(field[box] - GRID[box]) >= 2
    result = {}
    for stage in STAGES:
        path = (
            reference if stage == "baseline" else out / stage / model / (name + ".png")
        )
        bent = read_image(path)
        if (
            not d
            and path.read_bytes()
            != (base / model / "direct" / (key + ".png")).read_bytes()
        ):
            raise ValueError(f"identity mismatch {path}")
        changed = 0
        if stage != "baseline":
            changed = check_delta(
                out / (stage + "-deltas") / model / name,
                144 if model == "qwen" else 128,
                before,
                bent,
                rig,
                d,
            )
        anchor = anchor_stats(rest, bent, rig)
        if anchor["shoulder"] or anchor["body"]:
            raise ValueError(f"anchor drift {path}")
        track = motion(rest, bent, dict(rig, angle=radians(rig, d)))
        traces = ghost(rest, bent, rig, d, field, mask)

        def lines(faint):
            f = fold_candidates(
                before[box][..., :3], bent[box][..., :3], valid, faint=faint
            )
            for c in f["candidates"]:
                c["x"] += left
                c["y"] += top
            return f["candidates"]

        soft, strict = lines(True), lines(False)
        result[stage] = dict(
            **anchor,
            tracked=track["ok"],
            tracker=track,
            changed=changed,
            soft=soft,
            strict=strict,
            folds=len(soft),
            ghost=traces["distal_dark_retention"],
            traces=traces,
            detail=sleeve_detail(before[box], bent[box], valid, moved),
            alpha_changes=int(np.count_nonzero(bent[..., 3] != before[..., 3])),
        )
    return result


def aggregate(records, stage):
    rows = [r[stage] for r in records]

    def median(values):
        good = [v for v in values if v is not None]
        return float(np.median(good)) if good else None

    def trace(key):
        return median(r["traces"][key] for r in rows)

    return dict(
        n=len(rows),
        tracked=sum(r["tracked"] for r in rows),
        fixed=sum(not (r["shoulder"] or r["body"]) for r in rows),
        soft=sum(bool(r["soft"]) for r in rows),
        strong=sum(bool(r["strict"]) for r in rows),
        detail=median(r["detail"] for r in rows),
        ghost_valid=sum(r["ghost"] is not None for r in rows),
        ghost=trace("distal_dark_retention"),
        core=trace("dark_retention"),
        ghost_high=sum(r["ghost"] is not None and r["ghost"] >= 0.10 for r in rows),
        ghost_max=max(
            (r["ghost"] for r in rows if r["ghost"] is not None), default=None
        ),
        ghost_detail=trace("distal_detail_retention"),
        halo=trace("distal_rgb_smear"),
        tip_pixels=sum(r["traces"]["distal_retained_pixels"] for r in rows),
        wide_frames=sum(r["traces"]["wide_largest"] >= 4 for r in rows),
        wide_pixels=sum(r["traces"]["wide_dark"] for r in rows),
        changed=median(r["changed"] for r in rows),
        alpha_changes=sum(r["alpha_changes"] for r in rows),
    )


def score(cache, base, out):
    registered = rigs()
    results = {}
    for key, rig in registered.items():
        mask, fields = check_fields(base, key, rig, cache)
        results[key] = {}
        for m in MODELS:
            rest = read_image(base / m / "direct" / (key + ".png"))
            if not np.array_equal(
                rest, read_image(cache / "control" / m / (key + ".png"))
            ):
                raise ValueError(f"control mismatch {key}/{m}")
            results[key][m] = {
                str(d): evaluate(out, base, m, key, rig, rest, mask, d, fields[d])
                for d in ANGLES
            }
    scores = {}
    for group, keys in [
        ("primary", [k for k in registered if k != STRESS]),
        ("stress", [STRESS]),
    ]:
        scores[group] = {}
        for model in MODELS:
            scores[group][model] = {}
            for angle in (*ANGLES[1:], "all"):
                records = [
                    results[k][model][str(d)]
                    for k in keys
                    for d in ANGLES[1:]
                    if angle in (d, "all")
                ]
                scores[group][model][str(angle)] = {
                    s: aggregate(records, s) for s in STAGES
                }
            print(group, model, scores[group][model]["all"])
    report = dict(ids=list(registered), rigs=registered, results=results)
    for name, data in [("assessment", report), ("score", scores)]:
        (out / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    gallery = (
        Path(__file__)
        .with_name("qwen_image21_scene_bend_residual_gallery.html")
        .read_text()
    )
    payload = json.dumps(report, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (out / "comparison.html").write_text(gallery.replace("/*REPORT*/null", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "base", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.cache, args.base, args.out)
