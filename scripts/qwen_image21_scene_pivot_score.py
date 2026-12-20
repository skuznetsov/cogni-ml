"""Score localization once per source and placed angles once per command."""

import argparse
import json
from pathlib import Path

import numpy as np

from qwen_image21_scene_draft import poses
from qwen_image21_scene_pivot_direction import alignment
from qwen_image21_scene_draft_score import (
    score,
    read_image,
    rotate_points,
    distal_support,
    target_edges,
    region_mae,
)
from qwen_image21_scene_pivot_preview import COPIED, RENDERED, TIMED, QUERIES, split


def measure(prior, root, r, point):
    ident, key = r["id"], r["key"]
    folder = split(prior, ident)
    mask = (
        np.fromfile(folder / "hand" / (ident + ".u8"), np.uint8).reshape(192, 192) > 0
    )
    images = {m: read_image(root / m / (key + ".png")) for m in (*COPIED, *RENDERED)}
    src, target = images["source"], images["target"]
    roi = distal_support(mask, np.asarray(r["pivot"]), r["palm"])
    y, x = np.where(roi)
    xx, yy = rotate_points(x, y, r["pivot"], r["angle"])
    methods = {}
    for name, image in images.items():
        if name == "source":
            continue
        m = score(src, image, mask, r)
        m.update(target_edges(target, image, xx, yy))
        m["wrist_mae"] = region_mae(target, image, r["pivot"], 9)
        m["transition_mae"] = region_mae(images["pivot"], image, point, 9)
        methods[name] = m
    if (
        methods["target"]["angle_error_deg"] is None
        or methods["target"]["angle_error_deg"] > 5
    ):
        raise ValueError("failed positive control")
    return dict(
        id=ident, key=key, angle=r["angle"], center=r["center"], methods=methods
    )


def stats(v):
    return dict(
        mean=float(np.mean(v)),
        median=float(np.median(v)),
        p95=float(np.percentile(v, 95)),
    )


def localization(rows, q, heat):
    report = {}
    for name in ("coarse", "pivot", *QUERIES):
        errors = []
        drift = []
        for i, r in rows.items():
            if name == "coarse":
                pt = r["guess"]
            elif name == "pivot":
                pt = heat[i]["pivot"]
            else:
                pt = q[i][name]
                drift.append(
                    float(np.linalg.norm(np.subtract(pt, q[i + "_shift"][name])))
                )
            errors.append(float(np.linalg.norm(np.subtract(pt, r["pivot"]))))
        report[name] = dict(
            error_px=stats(errors),
            within4=sum(v <= 4 for v in errors),
            drift_px=stats(drift) if drift else None,
            per_view=dict(zip(rows, errors)),
        )
    return report


def summarize(rows):
    report = {}
    for name in rows[0]["methods"]:
        values = [r["methods"][name] for r in rows]
        m = {
            field: float(np.mean([v[field] for v in values]))
            for field in (
                "placed_edges",
                "registered_edges",
                "wrist_mae",
                "transition_mae",
                "outside_mae",
            )
        }
        for field in ("angle_error_deg", "free_error_deg"):
            m[field + "_within5"] = sum(
                v[field] is not None and v[field] <= 5 for v in values
            )
        for field in ("shoulder_mae", "body_mae"):
            m[field + "_max"] = max(v[field] for v in values)
        report[name] = m
    return report


def contrast(views, q, decoy):
    # Both fits see rightward training examples only. Never flip this control.
    values = {}
    for ident, r in views.items():
        values[ident] = dict(
            **alignment(r, q[ident]["learned_q"], decoy[ident]),
            decoy_error_px=float(np.linalg.norm(np.subtract(decoy[ident], r["pivot"]))),
        )
    return values


def run(prior, root):
    def load(path):
        return json.loads(path.read_text())

    q = load(root / "query_points.json")
    heat = load(root / "heatmaps.json")
    decoy = load(root / "decoy.json")
    records = []
    summary = {}
    for near in (False, True):
        folder = prior / "near" if near else prior
        raw = [r for r in load(folder / "poses.json") if r["split"] == "test"]
        current = [r for r in poses(near) if r["split"] == "test"]
        if [{k: r[k] for k in current[0]} for r in raw] != current:
            raise ValueError("prior split or reference has changed")
        views = {r["id"]: r for r in raw}
        location = localization(views, q, heat)
        rows = [measure(prior, root, r, heat[r["id"]]["pivot"]) for r in raw]
        for row in rows:
            i = row["id"]
            row["points"] = dict(
                q[i],
                pivot=heat[i]["pivot"],
                coarse=views[i]["guess"],
                target=views[i]["pivot"],
                decoy=decoy[i],
            )
        records.extend(rows)
        clip = "6321" if near else "6322"
        summary[clip] = dict(
            views=len(views),
            turns=len(rows),
            points=location,
            rotation=summarize(rows),
            contrast=contrast(views, q, decoy),
        )
        print(clip, "measured", len(rows), flush=True)
    timed = load(root / "timing.json")
    timing = {
        name: stats([r["wall_ms"] for r in timed if r["method"] == name])
        for name in TIMED
    }
    timing["heatmap"] = stats([r["ms"] for r in heat.values()])
    taps = [
        json.loads(s)
        for s in (root / "qk.log").read_text().splitlines()
        if s.startswith("{")
    ]
    if [r["id"] for r in taps] != [
        r["id"] for r in load(root / "queries.json")
    ] or not taps[0]["duplicate_checked"]:
        raise ValueError("missing capture or control")
    timing["tap"] = stats([r["ms"] for r in taps])
    result = dict(summary=summary, timing_ms=timing, rows=records)
    (root / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
