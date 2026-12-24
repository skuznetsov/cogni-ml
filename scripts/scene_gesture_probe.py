"""Replay the same real gestures with explicit contact and wrist kinematics."""

import argparse
import hashlib
from itertools import product
from pathlib import Path
import shutil

import numpy as np

from scene_bodice_probe import load_fields
from scene_gesture_gallery import write
from scene_gesture_motion import (
    arc_probe,
    contact,
    launch,
    replay,
    split_contact,
    trace,
)
from scene_photo_probe import flow, reach
from scene_pivot_trace import digest, read, save
from scene_vector_field import image_descriptors, response
from scene_vector_probe import cases, diagnostic
from scene_vector_sources import MANIFEST

TRACKS = Path(__file__).with_name("scene_gesture_tracks.json")
KINDS = {"Qwen": "qwen", "Ideogram": "ideo", "Geometry": "geometry"}
# Pin the source encodings and fitted matrices from the preceding experiment.
FIELDS = {
    "qwen": "9019f563c07e03e80c3a78fe1d545166fab6670ce677336d045c991c460ba71b",
    "ideo": "e09fda9f2182e4ac9cfb90a1667e9d5bdf031082d143493c0de04e3a67ad33c8",
}
WEIGHTS = {
    "qwen": "396cd7c695777e049ccbd26befcf520a290b9761c774e13fbfa8fdd232fb5364",
    "ideo": "5bbada0bb7a30826986fcb7baa3afb86a11456db6de5a886aff222dc07c7d6d1",
    "geometry": "6a5e97b92088dc458294d243896ef2cd0a3b15df0daa57163df27ddaadfd4661",
}


def inputs(previous, data):
    design = read(previous / "design.json")
    if design["images"] != {
        row["before"]: data["frames"][row["before"]] for row in data["trials"]
    }:
        raise ValueError("Wrong source set")
    for key, stamp in data["frames"].items():
        if digest(previous / "frames" / (key + ".png")) != stamp:
            raise ValueError("Mismatched photograph")
    for kind, stamp in FIELDS.items():
        if digest(previous / kind / "encode/hashes.json") != stamp:
            raise ValueError("Changed VAE cache")
    fields = {k: load_fields(previous, k, design) for k in FIELDS}
    with np.load(previous / "weights.npz", allow_pickle=False) as stored:
        models = dict(stored)
    if {
        k: hashlib.sha256(w.tobytes()).hexdigest() for k, w in models.items()
    } != WEIGHTS:
        raise ValueError("Changed vector head")
    return fields, models


def check_tracks(data, tracks):
    for series, video in (("arm", "arm.mp4"), ("skip", "skip.webm")):
        tr = tracks[series]
        if tr["source_sha256"] != data["originals"][video]["sha256"]:
            raise ValueError("Track from a different recording")
        rows = trace(tr["samples"])
        if not ((0 <= rows[:, 1:]) & (rows[:, 1:] < 512)).all():
            raise ValueError("Wrist outside source image")
        if series == "skip":
            lo, hi = tr["window"]
            if not lo <= tr["release"] <= hi or not set(range(lo, hi + 1)) <= set(
                rows[:, 0]
            ):
                raise ValueError("Missing or inconsistent release samples")
        elif tr["window"] is not None or tr["release"] is not None:
            raise ValueError("The curl stays in contact")


def gesture(c, tracks):
    """Only the wrist defines the gesture. Stills have no measured duration."""
    if c["series"] in ("lift", "atlas"):
        s = trace([[0, *c["grip"]], [1, *np.add(c["grip"], c["drag"])]])
        return s, None, "untimed"
    track = tracks[c["series"]]
    rows = np.array(track["samples"], float)
    fps = float(track["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid playback rate")
    if c["series"] == "skip":
        lo, hi = [
            int(Path(c[key]).stem.removeprefix("skip")) for key in ("source", "after")
        ]
    else:
        lo, hi = rows[0, 0], rows[-1, 0]
    s = rows[(rows[:, 0] >= lo) & (rows[:, 0] <= hi)].copy()
    if not len(s) or s[0, 0] != lo or s[-1, 0] != hi:
        raise ValueError("Missing wrist endpoint")
    s[:, 0] = (s[:, 0] - lo) / fps
    s = trace(s)
    if not np.array_equal(s[0, 1:], c["grip"]) or not np.array_equal(
        s[-1, 1:] - s[0, 1:], c["drag"]
    ):
        raise ValueError("Gesture differs from original drag")
    event = track["release"]
    if event is not None and lo <= event <= hi:
        return s, (event - lo) / fps, "release"
    return s, None, "cold" if event is not None and event < lo else "held"


def head(z, w, grip):
    old = response(image_descriptors(z), grip, w).astype(float).round(6)
    affinity = reach(z, grip)
    raw = contact(old, affinity, grip)
    field, axis = split_contact(raw, affinity, grip)
    return old, raw, field, axis


def at(grid, xy):
    x, y = np.asarray(xy, int) // 16
    return grid[y, x]


def evaluate(c, grid):
    if grid.shape != (32, 32, 2) or not np.isfinite(grid).all():
        raise ValueError("Invalid token motion")
    rows = {}
    err = {"mobile": [], "fixed": []}
    for p in c["points"]:
        d = at(grid, p["xy"])
        gap = float(np.linalg.norm(p["xy"] + d - p["end"]))
        err[p["role"]].append(gap)
        rows[p["name"]] = dict(predicted=d.tolist(), error=gap)
    grip = at(grid, c["grip"])
    np.testing.assert_allclose(grip, c["drag"], atol=1e-8)
    score = dict(
        points=rows,
        grip_motion=grip.tolist(),
        **{k: float(np.mean(v)) for k, v in err.items()},
    )
    return dict(**score, event=diagnostic(c, score))


def reversed_timing(s, event):
    """Reverse pre-release increments, preserving grip, launch position and duration."""
    t = s.copy()
    if event is not None:
        p = s[s[:, 0] <= event, 1:]
        t[: len(p), 1:] = p[0] + (p[-1] - p[::-1])
    return t


def forecasts(s, event, old, raw, field):
    t = s[-1, 0]
    return dict(
        vector=flow(old, s[-1, 1:] - s[0, 1:]),
        held=replay(field, s, t),
        velocity=replay(field, s, t, event, acceleration=False),
        dynamic=replay(field, s, t, event),
        regression=replay(field, s, t, event, acceleration=False, smooth=True),
        unsplit=replay(raw, s, t, event),
        unsplit_velocity=replay(raw, s, t, event, acceleration=False),
        reversed_velocity=replay(
            field, reversed_timing(s, event), t, event, acceleration=False
        ),
        reversed=replay(field, reversed_timing(s, event), t, event),
    )


def viewer(c, s, event):
    v, a = launch(s[s[:, 0] <= event] if event is not None else s)
    return dict(
        id=c["id"],
        source=c["source"],
        after=c["after"],
        grip=c["grip"],
        samples=s.tolist(),
        release=event,
        velocity=v.tolist(),
        acceleration=a.tolist(),
        target="Elbow" if c["series"] == "arm" else "Stone",
        points={
            p["name"]: dict(xy=p["xy"], end=p["end"], models={})
            for p in c["points"]
            if p["name"] in ("Elbow", "Shoulder", "Stone")
        },
    )


def onset(c, s, raw, field, track):
    """Same source and speed rule, every frame in the annotated uncertainty window."""
    rows = []
    for i in range(track["window"][0], track["window"][1] + 1):
        t = (i - int(Path(c["source"]).stem.removeprefix("skip"))) / track["fps"]
        if t <= 0 or t > s[-1, 0]:
            raise ValueError("Release window outside the throw")
        v, a = launch(s[s[:, 0] <= t])
        row = dict(frame=i, launch_velocity=v.tolist(), acceleration=a.tolist())
        for method, f, use_a in (
            ("regression", field, False),
            ("dynamic", field, True),
            ("velocity", field, False),
            ("unsplit", raw, True),
        ):
            score = evaluate(
                c,
                replay(
                    f, s, s[-1, 0], t, acceleration=use_a, smooth=method == "regression"
                ),
            )
            row[method] = dict(
                stone_error=score["points"]["Stone"]["error"],
                elbow_error=score["points"]["Elbow"]["error"],
                offset=score["event"]["offset"],
            )
        rows.append(row)
    return rows


def jitter(c, s, field, event, bound):
    """Enumerate tracking errors in the five-pick throw prefix, fixing the grip.

    The secondary probe is a least-squares velocity over the same five picks.
    Compare its nominal value with the unperturbed replay before reporting.
    """
    prefix = s[s[:, 0] <= event]
    if (
        len(prefix) != 5
        or not np.allclose(prefix[:, 0], np.linspace(0, event, 5))
        or event > 0.2
    ):
        raise ValueError("Expected the sampled five-point release window")
    stone = next(p for p in c["points"] if p["name"] == "Stone")
    x0 = stone["xy"]
    if not at(field.free, x0):
        return dict(bound=bound, reason="Stone remains attached")
    offsets = np.array(list(product((-bound, 0, bound), repeat=8))).reshape(-1, 4, 2)
    xy = np.tile(prefix[None, :, 1:], (len(offsets), 1, 1))
    xy[:, 1:] += offsets
    u = prefix[:, 0] - event / 2
    slopes = dict(
        velocity=(xy[:, -1] - xy[:, 2]) / (event / 2),
        regression=np.einsum("i,bij->bj", u, xy) / (u @ u),
    )
    slopes["regression"][~np.any(slopes["velocity"], axis=1)] = 0
    scores = {}
    for name, v in slopes.items():
        change = xy[:, -1] - xy[:, 0] + (s[-1, 0] - event) * v
        pos = x0 + change @ at(field.matrix, x0).T
        errors = np.linalg.norm(pos - stone["end"], axis=1)
        scores[name] = dict(
            ahead=int((pos[:, 0] > s[-1, 1]).sum()),
            clean=float(errors[len(errors) // 2]),
            median=float(np.median(errors)),
            worst=float(errors.max()),
        )
        nominal = evaluate(
            c,
            replay(
                field,
                s,
                s[-1, 0],
                event,
                acceleration=False,
                smooth=name == "regression",
            ),
        )
        np.testing.assert_allclose(
            scores[name]["clean"], nominal["points"]["Stone"]["error"]
        )
    return dict(bound=bound, variants=len(offsets), **scores)


def check_baseline(previous, records, data):
    """Reject an altered reference gesture or a change in the old response."""
    baseline = read(previous / "metrics.json")["cases"]
    expected = list(cases(data))
    if len(baseline) != len(expected):
        raise ValueError("Different number of reference trials")
    for ref, c in zip(baseline, expected):
        if any(ref[key] != val for key, val in c.items()):
            raise ValueError("Reference trial changed")
        for label in KINDS:
            old = ref["scores"][label + " vector"]["points"]
            new = records[c["id"]]["models"][label]["vector"]["points"]
            for point in c["points"]:
                key = point["name"]
                if new[key]["predicted"] != old[key]["predicted"]:
                    raise ValueError("Original vector prediction changed")


def report(previous, out):
    if previous.resolve() == out.resolve():
        raise ValueError("Use a separate output directory")
    data, tracks = read(MANIFEST), read(TRACKS)
    check_tracks(data, tracks)
    fields, models = inputs(previous, data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(exist_ok=True)
    records = {}
    gallery = []
    for c in cases(data):
        s, event, state = gesture(c, tracks)
        name = c["id"]
        key = Path(c["source"]).stem
        view = viewer(c, s, event)
        if name == "late":
            track = tracks["skip"]
            lo = int(key.removeprefix("skip"))
            view["window"] = [
                dict(frame=i, time=(i - lo) / track["fps"])
                for i in range(track["window"][0], track["window"][1] + 1)
            ]
        rec = dict(state=state, reference=diagnostic(c, None), models={})
        records[name] = rec
        for label, kind in KINDS.items():
            z = fields[kind][key] if kind in fields else None
            old, raw, field, axis = head(z, models[kind], c["grip"])
            grids = forecasts(s, event, old, raw, field)
            result = {k: evaluate(c, g) for k, g in grids.items()}
            rec["models"][label] = result
            result["ownership"] = dict(
                axis=axis.tolist(),
                eligible=int(raw.free.sum()),
                outer=int(field.free.sum()),
                released=[
                    p["name"]
                    for p in c["points"]
                    if event is not None and at(field.free, p["xy"])
                ],
                unsplit=[
                    p["name"]
                    for p in c["points"]
                    if event is not None and at(raw.free, p["xy"])
                ],
            )
            if name == "arm":
                arc, fit = arc_probe(field, s)
                result["arc"] = dict(fit=fit, **evaluate(c, replay(arc, s, s[-1, 0])))
            if name == "late":
                result["jitter"] = jitter(
                    c, s, field, event, tracks["skip"]["uncertainty_px"]
                )
                result["window"] = onset(c, s, raw, field, tracks["skip"])
                if kind in fields:
                    result["unrelated"] = {}
                    for other in ("arm0", "atlas0", "lift0"):
                        wrong = head(fields[kind][other], models[kind], c["grip"])[2]
                        score = evaluate(
                            c, replay(wrong, s, s[-1, 0], event, acceleration=False)
                        )
                        result["unrelated"][other] = dict(
                            stone=score["points"]["Stone"]["error"],
                            elbow=score["points"]["Elbow"]["error"],
                            offset=score["event"]["offset"],
                        )
            if label != "Geometry":
                for p in view["points"].values():
                    xy = p["xy"]
                    p["models"][label] = dict(
                        matrix=at(field.matrix, xy).ravel().tolist(),
                        free=bool(at(field.free, xy)),
                        old=(xy + at(grids["vector"], xy)).tolist(),
                        arc=at(arc.matrix, xy).ravel().tolist()
                        if name == "arm" and fit
                        else None,
                    )
        if name in ("arm", "atlas", "lift", "late"):
            gallery.append(view)
            for photo in (c["source"], c["after"]):
                shutil.copyfile(previous / photo, out / photo)
    check_baseline(previous, records, data)
    summary = summarize(records, data)
    save(
        out / "metrics.json",
        dict(
            cases=records,
            summary=summary,
            frames=data["frames"],
            tracks=digest(TRACKS),
            fields=FIELDS,
            weights=WEIGHTS,
        ),
    )
    save(out / "summary.json", summary)
    write(out, dict(cases=gallery, credits=data["credits"]))


def summarize(records, data):
    marks = data["marks"]
    result = {}
    for model in KINDS:
        m = {k: v["models"][model] for k, v in records.items()}
        stats = {}
        for method in (
            "vector",
            "held",
            "velocity",
            "regression",
            "dynamic",
            "unsplit",
            "reversed",
            "unsplit_velocity",
            "reversed_velocity",
        ):
            a = m["arm"][method]
            t = m["late"][method]
            predicted = np.subtract(
                t["points"]["Stone"]["predicted"],
                m["flight"][method]["points"]["Stone"]["predicted"],
            )
            observed = np.subtract(marks["skip78"]["Stone"], marks["skip60"]["Stone"])
            stats[method] = dict(
                elbow=a["points"]["Elbow"]["error"],
                angle=a["event"]["angle_end"],
                length=a["event"]["forearm_end"],
                round_rise=m["atlas"][method]["event"]["rise"],
                round_error=m["atlas"][method]["points"]["Stone"]["error"],
                knee_error=m["atlas"][method]["points"]["Knee"]["error"],
                rotating_rise=m["lift"][method]["event"]["rise"],
                rotating_error=m["lift"][method]["points"]["Stone"]["error"],
                dx=t["event"]["offset"][0],
                throw_error=t["points"]["Stone"]["error"],
                throw_elbow=t["points"]["Elbow"]["error"],
                coast=predicted.tolist(),
                travel=float(np.linalg.norm(predicted)),
                coast_error=float(np.linalg.norm(predicted - observed)),
                cold_travel=float(
                    np.linalg.norm(m["coast"][method]["points"]["Stone"]["predicted"])
                ),
                **{
                    metric: float(
                        np.mean(
                            [m[s][method][metric] for s in ("arm", "atlas", "lift")]
                            + [
                                np.mean(
                                    [
                                        m[x][method][metric]
                                        for x in (
                                            "held",
                                            "early",
                                            "flight",
                                            "late",
                                            "coast",
                                        )
                                    ]
                                )
                            ]
                        )
                    )
                    for metric in ("mobile", "fixed")
                },
            )
        result[model] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.previous.resolve(), args.out.resolve())
