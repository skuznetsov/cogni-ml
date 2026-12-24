"""Repeat the registered real drags with multiple concurrent vectors per cell."""

import argparse
import shutil
from itertools import product
from pathlib import Path

import numpy as np

from scene_gesture_motion import replay
from scene_gesture_probe import (
    FIELDS,
    KINDS,
    MANIFEST,
    TRACKS,
    WEIGHTS,
    at,
    cases,
    check_tracks,
    digest,
    gesture,
    head,
    inputs,
    read,
    save,
)
from scene_photo_probe import reach
from scene_slots_gallery import write
from scene_slots_motion import Layers, OccludedPair, Slot, select, stroke

PRIOR = "1c997dd45e414219d29837dd9392cb19dddc12f052f0fd83443fa9099d341c75"
# Clicks on the two exposed stone surfaces, picked on atlas0 alone.
HANDLES = [[183, 407], [326, 395]]
# At 4x zoom (212,400) is on the stone, not the leg. Four paired edge
# probes are kept separate from the original, easier interior checks.
EDGE = [
    [212, 400],
    [222, 400],
    [204, 421],
    [215, 421],
    [199, 440],
    [210, 440],
    [200, 460],
    [211, 460],
]
# Two extra source contours chosen after the lower leg comparison. The
# forearm is a non-load surface for classification, not a request to pin it.
THIGH = [
    [174, 382],
    [174, 368],
    [185, 385],
    [185, 372],
    [196, 391],
    [196, 379],
    [207, 395],
    [207, 383],
]
ARM = [
    [310, 366],
    [299, 366],
    [311, 384],
    [299, 384],
    [310, 408],
    [298, 408],
    [315, 426],
    [303, 426],
]
EDGE_LABELS = [Slot.LOAD, Slot.PIN] * 4
# Additional visible source probes. Never fit to the destination or its displacement.
LEFT = [[176, 416], [182, 435], [189, 450]]
RIGHT = [[331, 377], [332, 403], [326, 425]]
LEG = [
    [231, 330],
    [247, 354],
    [258, 382],
    [249, 423],
    [236, 458],
    [236, 490],
    [276, 393],
]
VIEWS = {"atlas": "Knee", "lift": "Elbow", "late": "Elbow"}


def setup(z, weights, grip):
    _, _, field, axis = head(z, weights, grip)
    return Layers(field, np.asarray(grip), reach(z, grip), axis)


def coordinates(c):
    return {p["name"]: p["xy"] for p in c["points"]}


def assigned(c, layers):
    """Generate the blind hypothesis before using any part identities.

    Only explicit controls consume the two named anchors. Keep other landmarks
    on the blind route. Use the same two source clicks for every model.
    """
    xy = coordinates(c)
    blind = dict(zip(xy, layers.route(list(xy.values())).tolist()))
    modes = {"auto": blind}
    if c["id"] in VIEWS:
        joint = VIEWS[c["id"]]
        chosen = dict(blind)
        chosen["Stone"] = Slot.LOAD
        chosen[joint] = Slot.PIN if joint == "Knee" else Slot.CARRIER
        wrong = dict(chosen)
        wrong["Stone"], wrong[joint] = wrong[joint], wrong["Stone"]
        modes.update(owner=chosen, swap=wrong, hold=chosen)
    if c["id"] == "atlas":
        modes["stroke"] = dict(zip(xy, stroke(list(xy.values()), HANDLES).tolist()))
    return modes


def positions(layers, s, event, t, xy, modes):
    """Generate whole fields before reading the requested source projections."""
    shared = replay(layers.carrier, s, t, event, acceleration=False)
    predictions = {"shared": np.array([at(shared, p) for p in xy.values()])}
    grid = layers.vectors(s, t, event)
    held = layers.vectors(s, t) if event is not None else grid
    for mode, slots in modes.items():
        predictions[mode] = select(
            held if mode == "hold" else grid, list(xy.values()), [slots[k] for k in xy]
        )
    return predictions


def compare(c, predictions, modes, reference):
    result = {}
    for mode, deltas in predictions.items():
        items = {}
        for p, delta in zip(c["points"], deltas, strict=True):
            key = p["name"]
            if mode == "shared" and reference[key]["predicted"] != delta.tolist():
                raise ValueError(f"Changed baseline for {c['id']} {key}")
            end = p["xy"] + delta
            items[key] = dict(
                slot=Slot(modes[mode][key]).name if mode in modes else None,
                delta=delta.tolist(),
                end=end.tolist(),
                drift=float(np.linalg.norm(delta)),
                error=float(np.linalg.norm(end - p["end"])),
            )
        result[mode] = items
    return result


def view_case(c, s, event):
    return dict(
        id=c["id"],
        source=c["source"],
        after=c["after"],
        grip=c["grip"],
        times=s[:, 0].tolist(),
        wrist=s[:, 1:].tolist(),
        release=event,
        points={
            p["name"]: dict(xy=p["xy"], end=p["end"])
            for p in c["points"]
            if p["name"] in ("Stone", VIEWS[c["id"]])
        },
        handles=HANDLES if c["id"] == "atlas" else None,
        models={},
    )


def operators(view, layers, modes):
    """Expose the linear responses for interactive drags without loading models.

    Each column uses a one-pixel drag over one second. With a stationary hand
    after release, subtract the held offset to isolate one second of coasting.
    """
    xy = {k: v["xy"] for k, v in view["points"].items()}
    held, coast = [], []
    for unit in np.eye(2):
        s = np.array([[0, *layers.grip], [1, *(layers.grip + unit)]])
        held.append(positions(layers, s, None, 1, xy, modes))
        coast.append(positions(layers, s, 1, 2, xy, modes))
    result = {}
    for mode in held[0]:
        matrix = np.stack([v[mode] for v in held], axis=-1)
        flight = np.stack([v[mode] for v in coast], axis=-1) - matrix
        result[mode] = {
            key: dict(drag=matrix[i].tolist(), coast=flight[i].tolist())
            for i, key in enumerate(xy)
        }
    return result


def trajectories(view, layers, s, event, modes, result):
    xy = {k: v["xy"] for k, v in view["points"].items()}
    out = {mode: {k: [] for k in xy} for mode in result}
    for t in s[:, 0]:
        step = positions(layers, s, event, t, xy, modes)
        for mode, values in step.items():
            for k, d in zip(xy, values, strict=True):
                out[mode][k].append((xy[k] + d).tolist())
    for mode, paths in out.items():
        for k, path in paths.items():
            if path[0] != xy[k] or path[-1] != result[mode][k]["end"]:
                raise ValueError("Viewer endpoint disagrees with replay")
    return out


def sweep(c, layers):
    """Perturb projected anchors independently. These are sensitivity counts."""
    xy = coordinates(c)
    pair = np.array([xy["Stone"], xy[VIEWS[c["id"]]]])
    desired = [Slot.LOAD, Slot.PIN if c["id"] == "atlas" else Slot.CARRIER]

    def success(guess):
        return int(np.all(guess == desired, axis=-1).sum())

    stats = {}
    for bound in (4, 8):
        shifts = np.array(list(product((-bound, 0, bound), repeat=4))).reshape(-1, 2, 2)
        row = dict(variants=len(shifts), auto=success(layers.route(pair + shifts)))
        if c["id"] == "atlas":
            row["stroke"] = success(stroke(pair + shifts, HANDLES))
            row["handle_jitter"] = success(
                np.array([stroke(pair, h) for h in HANDLES + shifts])
            )
        stats[str(bound)] = row
    if c["id"] == "atlas":
        checks = HANDLES + LEG + EDGE
        stats["surface_checks"] = dict(
            xy=checks,
            proposed=layers.route(checks).tolist(),
            stroke=stroke(checks, HANDLES).tolist(),
        )
        stats["width"] = {str(r): stroke(pair, HANDLES, r).tolist() for r in (4, 8, 16)}
    return stats


def occlusion(c, z, layers, s):
    """A guided handle behind the occluder. The visible surface has its own route."""
    pair = OccludedPair(HANDLES, z)
    target = {p["name"]: p["end"] for p in c["points"]}
    xy = coordinates(c)
    q = LEFT + RIGHT + LEG + EDGE
    visible = q + [xy["Knee"], xy["Stone"]]
    predictions = [pair.move(layers.vectors(s, t), visible) for t in s[:, 0]]
    hidden, front = predictions[-1]
    anchored = pair.visible(visible)
    report = dict(
        handles=HANDLES,
        center=pair.center.tolist(),
        end=hidden.tolist(),
        start_error=float(np.linalg.norm(pair.center - xy["Stone"])),
        error=float(np.linalg.norm(hidden - target["Stone"])),
        knee_drift=float(np.linalg.norm(front[-2] - xy["Knee"])),
        visible_at_center=float(np.linalg.norm(front[-1] - xy["Stone"])),
        checks=q,
        expected=[Slot.LOAD] * 6 + [Slot.PIN] * len(LEG) + EDGE_LABELS,
        visible_slots=anchored[:-2].tolist(),
        projected_slots=stroke(q, HANDLES).tolist(),
    )
    # Rotate which two clicks are given. Score only unclicked surface probes.
    variations = []
    all_stone = LEFT + RIGHT + HANDLES
    for a, b in product(LEFT + [HANDLES[0]], RIGHT + [HANDLES[1]]):
        trial = OccludedPair([a, b], z)
        test = [v for v in all_stone if v not in (a, b)]
        checks = test + LEG + EDGE
        classes = trial.visible(checks + [xy["Knee"]])
        path = [trial.move(layers.vectors(s, t), xy["Knee"]) for t in s[:, 0]]
        variations.append(
            dict(
                handles=[a, b],
                xy=checks,
                slots=classes[:-1].tolist(),
                paths=dict(
                    Stone=[v.tolist() for v, _ in path],
                    Knee=[v.tolist() for _, v in path],
                ),
                stone=int((classes[:6] == Slot.LOAD).sum()),
                leg=int((classes[6 : 6 + len(LEG)] == Slot.PIN).sum()),
                edge=int((classes[-1 - len(EDGE) : -1] == EDGE_LABELS).sum()),
                both_sides=int(
                    np.all(
                        (classes[-1 - len(EDGE) : -1] == EDGE_LABELS).reshape(-1, 2),
                        axis=1,
                    ).sum()
                ),
                pinned=bool(classes[-1] == Slot.PIN),
                start_error=float(np.linalg.norm(trial.center - xy["Stone"])),
            )
        )
    report["variants"] = variations
    report["counts"] = {
        name: sum(v[name] for v in variations)
        for name in ("stone", "leg", "pinned", "edge", "both_sides")
    }
    paths = dict(
        Stone=[p.tolist() for p, _ in predictions],
        Knee=[v[-2].tolist() for _, v in predictions],
    )
    return report, paths


def boundaries(z, variants, *, pool=False):
    """Score both sides together, with the same 16 click pairs for each edge."""
    q = EDGE + THIGH + ARM
    classes = np.array(
        [OccludedPair(row["handles"], z, pool=pool).visible(q) for row in variants]
    )
    result = {}
    for name, labels in zip(
        ("shin", "thigh", "arm"), np.split(classes, 3, axis=1), strict=True
    ):
        correct = labels == EDGE_LABELS
        result[name] = dict(
            points=int(correct.sum()),
            both=int(correct.reshape(-1, 2).all(axis=1).sum()),
            pairs=correct.reshape(len(variants), -1, 2)
            .all(axis=2)
            .sum(axis=0)
            .tolist(),
        )
    return result


def release_checks(c, layers, s, event, track):
    xy = coordinates(c)
    at_event = layers.vectors(s, event, event)
    np.testing.assert_array_equal(at_event, layers.vectors(s, event))
    end = layers.vectors(s, s[-1, 0], event)
    frozen = layers.vectors(s[s[:, 0] <= event], s[-1, 0], event)
    np.testing.assert_array_equal(end[:, :, Slot.LOAD], frozen[:, :, Slot.LOAD])
    np.testing.assert_array_equal(
        end[:, :, Slot.CARRIER], layers.vectors(s, s[-1, 0])[:, :, Slot.CARRIER]
    )
    offset = int(Path(c["source"]).stem.removeprefix("skip"))
    target = next(p["end"] for p in c["points"] if p["name"] == "Stone")
    rows = {}
    for frame in range(track["window"][0], track["window"][1] + 1):
        grid = layers.vectors(s, s[-1, 0], (frame - offset) / track["fps"])
        forecast = xy["Stone"] + select(grid, xy["Stone"], Slot.LOAD)
        rows[str(frame)] = dict(
            ahead=float(forecast[0] - s[-1, 1]),
            error=float(np.linalg.norm(forecast - target)),
        )
    return rows


def summarize(records):
    summary = {}
    for label in KINDS:

        def result(name):
            return records[name]["models"][label]["scores"]

        lift, atlas, late = result("lift"), result("atlas"), result("late")
        metrics = {}
        for mode in late:
            stone = late[mode]["Stone"]
            metrics[mode] = dict(
                round_rise=-atlas[mode]["Stone"]["delta"][1],
                round_error=atlas[mode]["Stone"]["error"],
                knee_drift=atlas[mode]["Knee"]["drift"],
                knee_error=atlas[mode]["Knee"]["error"],
                slab_rise=-lift[mode]["Stone"]["delta"][1],
                slab_error=lift[mode]["Stone"]["error"],
                ahead=stone["end"][0] - records["late"]["wrist_end"][0],
                throw_error=stone["error"],
                elbow_error=late[mode]["Elbow"]["error"],
            )
        for mode in ("shared", "auto"):
            metrics[mode]["continuation"] = np.subtract(
                late[mode]["Stone"]["end"], result("flight")[mode]["Stone"]["end"]
            ).tolist()
        summary[label] = metrics
    return summary


def report(previous, prior, out):
    if out.resolve() in (previous.resolve(), prior.resolve()):
        raise ValueError("Choose a separate output folder")
    if digest(prior / "metrics.json") != PRIOR:
        raise ValueError("Unexpected single-vector reference")
    reference = read(prior / "metrics.json")["cases"]
    data, tracks = read(MANIFEST), read(TRACKS)
    check_tracks(data, tracks)
    fields, weights = inputs(previous, data)
    records = {}
    gallery = []
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for c in cases(data):
        s, event, state = gesture(c, tracks)
        name = c["id"]
        key = Path(c["source"]).stem
        xy = coordinates(c)
        rec = dict(
            state=state,
            release=event,
            wrist_end=s[-1, 1:].tolist(),
            points=c["points"],
            models={},
        )
        records[name] = rec
        if name in VIEWS:
            view = view_case(c, s, event)
            gallery.append(view)
            for photo in (c["source"], c["after"]):
                shutil.copyfile(previous / photo, out / photo)
        for label, kind in KINDS.items():
            z = fields[kind][key] if kind in fields else None
            layers = setup(z, weights[kind], c["grip"])
            modes = assigned(c, layers)
            predictions = positions(layers, s, event, s[-1, 0], xy, modes)
            ref = reference[name]["models"][label]["velocity"]["points"]
            scores = compare(c, predictions, modes, ref)
            record = dict(scores=scores, axis=layers.axis.tolist())
            rec["models"][label] = record
            if name in VIEWS:
                record["sensitivity"] = sweep(c, layers)
                if kind in fields:
                    view["models"][label] = trajectories(
                        view, layers, s, event, modes, scores
                    )
                    view.setdefault("operators", {})[label] = operators(
                        view, layers, modes
                    )
                    wrong = {}
                    for other in ("arm0", "atlas0", "lift0", "skip25"):
                        if other == key:
                            continue
                        unrelated = setup(fields[kind][other], weights[kind], c["grip"])
                        guessed = assigned(c, unrelated)["auto"]
                        wrong[other] = {
                            p: Slot(guessed[p]).name for p in view["points"]
                        }
                    record["wrong_photo"] = wrong
            if name == "atlas":
                check, paths = occlusion(c, z, layers, s)
                record["occlusion"] = check
                record["boundaries"] = boundaries(z, check["variants"])
                if kind == "ideo":
                    record["pooled"] = boundaries(z, check["variants"], pool=True)
                if kind in fields:
                    view["models"][label]["behind"] = paths
                    view.setdefault("surfaces", {})[label] = dict(
                        xy=check["checks"],
                        expected=check["expected"],
                        behind=check["visible_slots"],
                        stroke=check["projected_slots"],
                    )
                    view["surfaces"][label]["pairs"] = check["variants"]
                    record["unrelated_edges"] = {
                        other: sum(
                            int(
                                (
                                    OccludedPair(
                                        v["handles"], fields[kind][other]
                                    ).visible(EDGE)
                                    == EDGE_LABELS
                                ).sum()
                            )
                            for v in check["variants"]
                        )
                        for other in ("arm0", "lift0", "skip25")
                    }
            if name == "late":
                record["release_window"] = release_checks(
                    c, layers, s, event, tracks["skip"]
                )
    if set(records) != set(reference):
        raise ValueError("Different trial set")
    summary = summarize(records)
    save(
        out / "metrics.json",
        dict(
            cases=records,
            summary=summary,
            prior=PRIOR,
            manifest=digest(MANIFEST),
            tracks=digest(TRACKS),
            fields=FIELDS,
            weights=WEIGHTS,
        ),
    )
    save(out / "summary.json", summary)
    atlas = records["atlas"]["models"]
    edges = {label: atlas[label]["boundaries"] for label in KINDS}
    edges["Ideogram 2×2"] = atlas["Ideogram"]["pooled"]
    write(out, dict(credits=data["credits"][1:], cases=gallery, edges=edges))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "prior", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    report(args.previous, args.prior, args.out)
