"""Evaluate independent token vectors on held-out real photo pairs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scene_bodice_probe import load_fields
from scene_dot_probe import encode
from scene_photo_gallery import write
from scene_photo_probe import evaluate, flow, scalar_bound
from scene_pivot_trace import digest, read, save
from scene_vector_field import KINDS, predict, train
from scene_vector_sources import MANIFEST, originals, prepare

DESCRIPTIONS = {
    "Qwen vector": "Learned 2D response per Qwen Image 2.1 token. Dragging can turn or amplify local motion.",
    "Ideogram vector": "Learned 2D response per Ideogram 4.6 Dev token. The handle follows the cursor exactly.",
    "Qwen scalar": "Previous Qwen graph. Only a fraction of the original drag can reach each point.",
    "Ideogram scalar": "Previous Ideogram graph. Connections are weighted by local feature similarity.",
    "Geometry vector": "Same learned vector field with visual features removed. It sees only positions.",
    "Distance": "The drag falls off with distance from the grip. No image features.",
    "Grip only": "Only the token under the wrist moves. Use this to check trivial arm bends.",
    "Stationary": "Every point including the grip stays in place.",
}


def cases(data):
    for row in data["trials"]:
        source, target = [data["marks"][row[side]] for side in ("before", "after")]
        if source.keys() != target.keys() or any(
            len(xy) != 2 for xy in (*source.values(), *target.values())
        ):
            raise ValueError("Mismatched landmarks")
        marks = {k: xy + target[k] for k, xy in source.items()}
        anchors = data["anchors"][row["series"]]
        x, y, u, v = marks["Wrist"]
        if (u, v) == (x, y) or any(
            not (0 <= val < 512) for coords in [*marks.values(), *anchors] for val in coords
        ):
            raise ValueError("Invalid registered track")
        points = [
            dict(name=name, xy=coords[:2], end=coords[2:], role="mobile")
            for name, coords in marks.items()
            if name != "Wrist"
        ]
        points.extend(
            dict(name=f"Anchor {i + 1}", xy=p, end=p, role="fixed") for i, p in enumerate(anchors)
        )
        yield dict(
            id=row["id"],
            title=row["title"],
            series=row["series"],
            source=f"frames/{row['before']}.png",
            after=f"frames/{row['after']}.png",
            grip=[x, y],
            drag=[u - x, v - y],
            points=points,
        )


def validate(root, previous, data):
    """Hash both sides but let only source frames into the native manifest."""
    old = set(read(previous / "design.json")["images"].values())
    old.update(read(previous / "references.json").values())
    used, source, ids = set(), {}, set()
    for c in cases(data):
        if c["id"] in ids or c["source"] == c["after"]:
            raise ValueError("Duplicate case or self-pair")
        ids.add(c["id"])
        for role in ("source", "after"):
            frame = root / c[role]
            name = frame.stem
            used.add(name)
            stamp = digest(frame)
            if stamp in old or stamp != data["frames"][name]:
                raise ValueError(f"Old or changed image {name}")
            img = cv2.imread(str(frame))
            if img is None or img.shape != (512, 512, 3):
                raise ValueError(f"Wrong photo size {name}")
            if role == "source":
                source[name] = stamp
    if used != set(data["frames"]) or len(set(data["frames"].values())) != len(used):
        raise ValueError("Unexpected photos or duplicate content")
    return dict(images=source)


def angle(shoulder, elbow, wrist):
    a = np.subtract(shoulder, elbow)
    b = np.subtract(wrist, elbow)
    size = float(np.linalg.norm(a) * np.linalg.norm(b))
    if size < 1e-8:
        raise ValueError("Collapsed arm")
    return float(np.degrees(np.arccos(np.clip((a @ b) / size, -1, 1))))


def diagnostic(c, score):
    """Landmarks enter here only after all token vectors have been computed."""
    before = {p["name"]: np.array(p["xy"]) for p in c["points"]}
    before["Wrist"] = np.array(c["grip"])
    if score is None:
        end = {p["name"]: np.array(p["end"]) for p in c["points"]}
        end["Wrist"] = before["Wrist"] + c["drag"]
    else:
        end = {k: before[k] + v["predicted"] for k, v in score["points"].items()}
        end["Wrist"] = before["Wrist"] + score["grip_motion"]
    out = {}
    if {"Elbow", "Shoulder"} <= before.keys():

        def arm(p):
            return angle(p["Shoulder"], p["Elbow"], p["Wrist"])

        out.update(
            angle_start=arm(before),
            angle_end=arm(end),
            flexion=arm(before) - arm(end),
            forearm_start=float(np.linalg.norm(before["Wrist"] - before["Elbow"])),
            forearm_end=float(np.linalg.norm(end["Wrist"] - end["Elbow"])),
        )
    if "Stone" in before:

        def gap(p):
            return float(np.linalg.norm(p["Stone"] - p["Wrist"]))

        out.update(
            gap_start=gap(before),
            gap_end=gap(end),
            offset=(end["Stone"] - end["Wrist"]).tolist(),
            separation=gap(end) - gap(before),
            rise=float(before["Stone"][1] - end["Stone"][1]),
        )
    return out


def directional_error(c, score):
    """Remove transverse motion while retaining signed displacement along the drag."""
    u = np.asarray(c["drag"], float)
    u /= np.linalg.norm(u)
    mobile = [score["points"][p["name"]] for p in c["points"] if p["role"] == "mobile"]
    v = np.array([p["predicted"] for p in mobile])
    obs = np.array([p["observed"] for p in mobile])
    along = ((v @ u)[:, None]) * u
    clipped = np.clip((v @ u), 0, np.linalg.norm(c["drag"]))[:, None] * u

    def avg(t):
        return float(np.linalg.norm(t, axis=1).mean())

    return dict(
        projected=avg(along - obs),
        scalarized=avg(clipped - obs),
        sideways=avg(v - along),
        true_sideways=avg(obs - (obs @ u)[:, None] * u),
    )


def follow_through(marks):
    """Post-hoc control with extra information, excluded from all model scores."""
    earlier, current, later = (marks[f"skip{i}"] for i in (41, 60, 78))
    u, v = (np.array(p["Wrist"]) for p in (current, later))
    a, b, c = (np.array(p["Stone"]) for p in (earlier, current, later))
    same = np.array_equal(u // 16, v // 16)
    travel = float(np.linalg.norm(c - b))
    predicted = b + (b - a) * (78 - 60) / (60 - 41)
    return dict(
        wrist_travel=float(np.linalg.norm(v - u)),
        stone_travel=travel,
        same_wrist_cell=bool(same),
        # Triangle inequality for a common start and a cell-only endpoint.
        quantized_pair_lower_bound=travel / 2 if same else 0.0,
        extra_history_endpoint=predicted.tolist(),
        extra_history_error=float(np.linalg.norm(predicted - c)),
    )


def release_sensitivity(marks, forecast):
    """Stress manual wrist and stone locations independently, not extra trials."""
    offsets = np.array([(x, y) for x in (-8, 0, 8) for y in (-8, 0, 8)])
    start, end = marks["skip25"], marks["skip78"]
    stones = start["Stone"] + offsets
    x, y = (stones // 16).T
    samples = {"Qwen vector": [], "Ideogram vector": []}
    for grip in start["Wrist"] + offsets:
        fields = forecast("skip25", grip)
        for dest in end["Wrist"] + offsets:
            for name, values in samples.items():
                shifts = flow(fields[name].astype(float).round(6), dest - grip)[y, x]
                predicted = stones + shifts
                errors = np.linalg.norm(predicted[:, None, :] - (end["Stone"] + offsets), axis=-1)
                delta_x = predicted[:, 0] - dest[0]
                true_x = (end["Stone"] + offsets)[:, 0] - dest[0]
                correct = (delta_x[:, None] * true_x[None, :]) > 0
                values.append((errors, correct))
    result = {}
    for name, values in samples.items():
        errors, correct = map(np.stack, zip(*values))
        result[name] = dict(
            perturbations=int(correct.size),
            right_side=int(correct.sum()),
            min_error=float(errors.min()),
            max_error=float(errors.max()),
        )
    return result


def report(root, previous, data):
    training = read(root / "training.json")
    if (
        digest(root / "weights.npz") != training["weights"]
        or training["images"] != read(previous / "design.json")["images"]
        or any(
            training["latent_hashes"][kind] != read(previous / kind / "encode/hashes.json")
            for kind in ("qwen", "ideo")
        )
    ):
        raise ValueError("Changed checkpoint or training manifest")
    design = validate(root, previous, data)
    if design != read(root / "design.json"):
        raise ValueError("Changed image manifest")
    fields = {k: load_fields(root, k, design) for k in ("qwen", "ideo")}
    with np.load(root / "weights.npz", allow_pickle=False) as saved:
        models = dict(saved)
    if set(models) != set(KINDS):
        raise ValueError("Missing fitted model")
    rows = list(cases(data))
    series = {Path(c["source"]).stem: c["series"] for c in rows}

    def forecast(key, grip):
        return predict(models, {k: x[key] for k, x in fields.items()}, grip)

    records, viewer = [], []
    for c in rows:
        key = Path(c["source"]).stem
        forward = forecast(key, c["grip"])
        wrong = [k for k, s in series.items() if s != c["series"]]
        if not wrong:
            raise ValueError("Need an unrelated sequence")
        swapped = [forecast(k, c["grip"]) for k in wrong]
        table, methods = {}, {}
        for name, coeff in forward.items():
            coeff = coeff.astype(float).round(6)
            score = evaluate(coeff, c)
            controls = [evaluate(f[name].astype(float).round(6), c) for f in swapped]
            table[name] = dict(
                **score,
                **directional_error(c, score),
                event=diagnostic(c, score),
                swapped=float(np.mean([s["mobile"] for s in controls])),
            )
            methods[name] = dict(
                coeff=coeff.tolist(), **{k: score[k] for k in ("mobile", "fixed", "grip_error")}
            )
        records.append(
            dict(
                **c,
                scores=table,
                observed=diagnostic(c, None),
                scalar_bound=scalar_bound(c),
                wrong=wrong,
            )
        )
        viewer.append(dict(**c, methods=methods))
    # Horizons of the same throw are correlated. Give each series one vote.
    summary = {
        name: {
            k: float(
                np.mean(
                    [
                        np.mean([r["scores"][name][k] for r in records if r["series"] == s])
                        for s in sorted(set(series.values()))
                    ]
                )
            )
            for k in (
                "mobile",
                "fixed",
                "grip_error",
                "projected",
                "scalarized",
                "sideways",
                "swapped",
            )
        }
        for name in DESCRIPTIONS
    }
    save(
        root / "metrics.json",
        dict(
            cases=records,
            summary=summary,
            inputs=data["frames"],
            throw_diagnostic=follow_through(data["marks"]),
            release_sensitivity=release_sensitivity(data["marks"], forecast),
            training=training,
        ),
    )
    (root / "results.json").write_text(
        json.dumps(
            dict(cases=viewer, credits=data["credits"], descriptions=DESCRIPTIONS),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
    write(root)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "fetch", "prepare", "encode", "report"))
    parser.add_argument("previous", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    previous, root = args.previous.resolve(), args.root.resolve()
    if args.stage == "fit":
        root.mkdir(parents=True, exist_ok=True)
        models, audit = train(previous)
        np.savez(root / "weights.npz", **models)
        save(
            root / "training.json",
            dict(
                metrics=["mobile", "fixed"],
                models=audit,
                images=read(previous / "design.json")["images"],
                latent_hashes={
                    k: read(previous / k / "encode/hashes.json") for k in ("qwen", "ideo")
                },
                weights=digest(root / "weights.npz"),
            ),
        )
        return
    data = read(MANIFEST)
    if args.stage == "fetch":
        originals(root, data, fetch=True)
    elif args.stage == "prepare":
        prepare(root, data)
    elif args.stage == "encode":
        save(root / "design.json", validate(root, previous, data))
        for kind in ("qwen", "ideo"):
            encode(root, kind)
    else:
        report(root, previous, data)


if __name__ == "__main__":
    main()
