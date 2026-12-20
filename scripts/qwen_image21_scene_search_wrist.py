"""Local follow-up with registered arms. Keep held-out cuff labels out of inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from qwen_image21_scene_draft import Renderer, View, poses
from qwen_image21_scene_draft_score import (
    distal_support,
    read_image,
    rotate_points,
    score,
    target_edges,
)
from qwen_image21_scene_pivot import commands, registrations
from qwen_image21_scene_pivot_direction import alignment, extra
from qwen_image21_scene_pivot_preview import split
from qwen_image21_scene_pivot_query import (
    LAYERS,
    OFFSETS,
    attention,
    labels,
    point,
    readout,
    standardize,
    tokens,
)


def load(path):
    return json.loads(path.read_text())


def local_maps(prior, samples, centers, train):
    n = len(train)
    y = labels(train, centers[:n])
    maps = {}
    for layer in LAYERS:

        def batch(kind):
            return np.stack(
                [
                    tokens(prior / "taps", r, c, layer, kind)
                    for r, c in zip(samples, centers)
                ]
            )

        for kind in ("q", "k"):
            x = batch(kind)
            maps[f"{kind}{layer}"] = standardize(x[n:] @ readout(x[:n], y))
        maps[f"attn{layer}"] = attention(batch("qr"), batch("kr"), n, y)[n:]
    for kind in ("q", "k", "attn"):
        for name, layers in (("mid", (10, 18)), ("all", LAYERS)):
            maps[kind + name] = np.mean([maps[f"{kind}{i}"] for i in layers], axis=0)
    return maps


def localize(maps, center, arm, vae):
    # Fixed widths in source pixels. No cuff label is used for the prior.
    middle = np.mean([arm["palm"], arm["elbow"]], axis=0)
    axis = np.subtract(arm["palm"], arm["elbow"]).astype(float)
    if np.linalg.norm(axis) < 1e-8:
        raise ValueError("zero length arm")
    axis /= np.linalg.norm(axis)
    delta = OFFSETS + center - middle
    penalty = 0.5 * ((delta @ axis / 8) ** 2 + (delta @ [-axis[1], axis[0]] / 4) ** 2)
    combined = standardize((maps["qmid"] + maps["kmid"]) * 0.5)
    candidates = {k: point(m, center) for k, m in maps.items()}
    candidates["midpoint"] = middle
    candidates["axis"] = point(combined - penalty, center)
    accept = alignment(arm, *vae)["along"] > 0
    candidates["hybrid"] = candidates["axis"] if accept else middle
    return dict(accepted=accept, points={k: v.tolist() for k, v in candidates.items()})


def predict(prior):
    regs = registrations()
    train = [r["id"] for r in regs if r["split"] == "train"]
    test = [r["id"] for r in regs if r["split"] == "test"]
    arms = {r["id"]: r for r in regs}
    more = {f"{i}_arm{j}": r for i, j, r in extra()}
    arms.update(more)
    ids = train + test + [i + "_shift" for i in test] + list(more)
    samples = load(prior / "queries.json") + load(prior / "direction.json")
    refs = {r["id"]: r for r in samples}
    if len(refs) != len(samples) or set(refs) != set(
        ids + [i + "_shift" for i in train]
    ):
        raise ValueError("unexpected crops")
    centers = np.array([refs[i.removesuffix("_shift")]["center"] for i in ids])
    features = local_maps(prior, [refs[i] for i in ids], centers, train)
    vae = {
        (r["id"] if r["arm"] is None else f"{r['id']}_arm{r['arm']}"): (
            r["wrist"],
            r["decoy"],
        )
        for r in load(prior / "vae_control.json")
    }
    predictions = {}
    for j, key in enumerate(ids[len(train) :]):
        i = key.removesuffix("_shift")
        predictions[key] = localize(
            {k: v[j] for k, v in features.items()},
            centers[j + len(train)],
            arms[i],
            vae[i],
        )
    # Reproduce a prior endpoint on the exact same candidate grid.
    for i, row in load(prior / "query_points.json").items():
        if not np.allclose(
            row["learned_q"], predictions[i]["points"]["qall"], atol=1e-3, rtol=0
        ):
            raise ValueError(f"prior Q reproduction failed {i}")
    return predictions


def compare(predictions, prior):
    reference = {
        r["id"]: r["pivot"]
        for near in (False, True)
        for r in poses(near)
        if r["split"] == "test"
    }
    fixture = (
        Path(__file__).resolve().parents[1]
        / "spec/fixtures/qwen_image21_scene_wrist_estimates.json"
    )
    estimates = load(fixture)
    crops = load(prior / "direction.json")
    if set(estimates) != {r["id"] for r in crops} or len(estimates) != 19:
        raise ValueError("invalid additional estimate split")
    spread = []
    for r in crops:
        # Reverse the native crop's pixel-center transform.
        a, b = np.array([v["xy"] for v in estimates[r["id"]]], float)
        spread.append(np.linalg.norm(a - b) / 4)
        reference[r["id"]] = r["center"] + ((a + b) / 2 - 127.5) / 4 - 0.5
    results = {}
    for group in ("ninja21", "ninja22", "estimates"):
        ids = [
            i
            for i in reference
            if (
                i in estimates
                if group == "estimates"
                else i.startswith(group) and i not in estimates
            )
        ]
        methods = {}
        for m in predictions[ids[0]]["points"]:
            points = np.array([predictions[i]["points"][m] for i in ids])
            e = np.linalg.norm(points - np.array([reference[i] for i in ids]), axis=1)
            v = dict(
                median=float(np.median(e)),
                mean=float(np.mean(e)),
                within4=int((e <= 4).sum()),
            )
            if group != "estimates":
                shifted = np.array(
                    [predictions[i + "_shift"]["points"][m] for i in ids]
                )
                v["drift"] = float(np.median(np.linalg.norm(shifted - points, axis=1)))
            methods[m] = v
        results[group] = dict(
            n=len(ids),
            accepted=sum(predictions[i]["accepted"] for i in ids),
            methods=methods,
        )
    results["estimate_disagreement_px"] = float(np.median(spread))
    return results


def turns(predictions, cache, draft, root, weights):
    # Use the registered synthetic control to isolate pivot placement.
    methods = ("midpoint", "q3", "q10", "axis", "hybrid")
    for name in methods:
        (root / name).mkdir(exist_ok=True)
    renderer = Renderer(root, weights, cache)
    try:
        for r in commands():
            view = View(cache, r["id"], r["elbow"], r["palm"])
            for name in methods:
                p = predictions[r["id"]]["points"][name]
                renderer.render(
                    view, view.field(r["angle"], p), root / name / (r["key"] + ".png")
                )
    finally:
        renderer.close()
    report = {}
    for group in ("ninja21", "ninja22"):
        results = {name: [] for name in methods}
        for r in poses(group == "ninja21"):
            if r["split"] != "test":
                continue
            folder = split(draft, r["id"])
            base = r["key"] + ".png"
            src, target = [
                read_image(folder / name / base) for name in ("source", "target")
            ]
            mask = (
                np.fromfile(folder / "hand" / (r["id"] + ".u8"), np.uint8).reshape(
                    192, 192
                )
                > 0
            )
            y, x = np.where(distal_support(mask, np.asarray(r["pivot"]), r["palm"]))
            xx, yy = rotate_points(x, y, r["pivot"], r["angle"])
            for name in methods:
                path = root / name / base
                if (
                    name == "midpoint"
                    and path.read_bytes() != (folder / "coarse" / base).read_bytes()
                ):
                    raise ValueError("midpoint rendering changed")
                img = read_image(path)
                angle = score(src, img, mask, r)["angle_error_deg"]
                edges = target_edges(target, img, xx, yy)["placed_edges"]
                results[name].append((angle is not None and angle <= 5, edges))
        report[group] = {
            k: dict(
                n=len(v),
                hits=sum(a for a, b in v),
                edges=float(np.mean([b for a, b in v])),
            )
            for k, v in results.items()
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--turns", type=Path, nargs=3, metavar=("CACHE", "DRAFT", "WEIGHTS")
    )
    args = parser.parse_args()
    pred = predict(args.prior)
    summary = compare(pred, args.prior)
    if args.turns:
        cache, draft, weights = args.turns
        summary["turns"] = turns(pred, cache, draft, args.root, weights)
    (args.root / "wrist.json").write_text(
        json.dumps(dict(summary=summary, predictions=pred), indent=2, allow_nan=False)
        + "\n"
    )
    print(json.dumps(summary, indent=2))
