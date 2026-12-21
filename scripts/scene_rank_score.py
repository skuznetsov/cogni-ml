"""Audit frozen motion rankings. A pair succeeds only if both choices switch correctly."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from scene_rank_geometry import registration
from scene_rank_images import REPLICATION_SEED, SEED, SHAPES, SIGMA, load_cases
from scene_rank_inputs import SUPPORTS, TRAVEL, design, prepare, surface

MODELS = {**SHAPES, "hy": (16, 16, 32)}


def check_design(rows, replication=False):
    indices, motions = design(replication)
    expected = {(i, s, m) for i in indices for s in SUPPORTS for m in motions}
    if (
        len(rows) != len(expected)
        or len({r["id"] for r in rows}) != len(rows)
        or {(r["pair"], r["support"], r["motion"]) for r in rows} != expected
    ):
        raise ValueError("Expected the complete paired design with unique IDs")
    sources = {}
    gestures = {}
    for r in rows:
        key = r["pair"], r["support"]
        if sources.setdefault(key, r["source"]) != r["source"]:
            raise ValueError("Mismatched source within a support")
        gesture = r["point"], r["drag"]
        if (
            gestures.setdefault(r["pair"], gesture) != gesture
            or np.shape(gesture) != (2, 2)
            or not np.isfinite(gesture).all()
            or not np.isclose(np.linalg.norm(r["drag"]), TRAVEL)
        ):
            raise ValueError("Mismatched gestures")
    if len(set(sources.values())) != 16:
        raise ValueError("Expected a different source for each support")


def summarize(rows, scores, replication=False):
    check_design(rows, replication)
    indices, motions = design(replication)
    if (
        set(scores) != {r["id"] for r in rows}
        or not np.isfinite(list(scores.values())).all()
    ):
        raise ValueError("Missing or invalid trial scores")
    by_key = {(r["pair"], r["support"], r["motion"]): scores[r["id"]] for r in rows}
    pairs = {}
    totals = Counter()
    for i in indices:
        details = {}
        for s in SUPPORTS:
            d = {m: by_key[i, s, m] for m in motions}

            def winner(choices):
                a, b = sorted(choices, key=d.get)[:2]
                return a if d[a] < d[b] else "tie"

            details[s] = dict(
                rotation=winner(SUPPORTS),
                best=winner(motions),
                gap=d["near"] - d["far"],
            )
            totals[details[s]["best"]] += 1
        delta = details["far"]["gap"] - details["near"]["gap"]
        pairs[i] = dict(
            **details,
            interaction=delta,
            switch=all(details[s]["rotation"] == s for s in SUPPORTS),
            both=all(details[s]["best"] == s for s in SUPPORTS),
        )
    return dict(
        switch=sum(v["switch"] for v in pairs.values()),
        rotation_wins=sum(
            v[s]["rotation"] == s for v in pairs.values() for s in SUPPORTS
        ),
        interaction=sum(v["interaction"] > 0 for v in pairs.values()),
        wins=sum(v[s]["best"] == s for v in pairs.values() for s in SUPPORTS),
        both=sum(v["both"] for v in pairs.values()),
        winners=dict(totals),
        pairs=pairs,
    )


def mse(a, b):
    return float(np.mean(np.square(np.subtract(a, b, dtype=np.float64))))


def geometric_control(image):
    """Privileged paint key. Measure distance of pin to the fitted bar centerline."""
    pin = np.all(image == (225, 218, 180), axis=-1)
    bright = (image.min(axis=-1) >= 110) & ~pin
    colors, counts = np.unique(image[bright], axis=0, return_counts=True)
    if not pin.any() or not counts.size:
        raise ValueError("Synthetic pin or bar paint missing")
    xy = np.argwhere(np.all(image == colors[counts.argmax()], axis=-1))
    center = xy.mean(axis=0)
    normal = np.linalg.eigh(np.cov(xy.T))[1][:, 0]
    return float(abs((np.argwhere(pin).mean(axis=0) - center) @ normal))


def controls(rows):
    result = {
        k: {}
        for k in (
            "source_change",
            "total_variation",
            "fixed_near",
            "paint_geometry",
            "rigid_gap",
        )
    }
    for r in rows:
        key = r["id"]
        source, last = [
            cv2.imread(str(p), cv2.IMREAD_COLOR)[:, :, ::-1]
            for p in (r["source"], r["frames"][-1])
        ]
        result["source_change"][key] = mse(source, last)
        result["total_variation"][key] = int(
            sum(
                np.abs(np.diff(last.astype(np.int16), axis=axis)).sum()
                for axis in (0, 1)
            )
        )
        result["fixed_near"][key] = int(r["motion"] != "near")
        result["paint_geometry"][key] = geometric_control(last)
        result["rigid_gap"][key] = registration(source, last, r["point"])[0]
    return result


@lru_cache(maxsize=64)
def local_mask(pair, size):
    """Pool the same cells for both supports. Do not select the true pin."""
    world = surface(pair)[0]
    centers = np.array([world([x, 0]) for x in SUPPORTS.values()])
    xy = (np.indices((size, size))[::-1].transpose(1, 2, 0) + 0.5) * (512 / size)
    dist2 = ((xy[:, :, None] - centers) ** 2).sum(-1)
    mask = (dist2 <= 48**2).any(-1)
    mask.flags.writeable = False
    return mask


def sensitivity(error, mask):
    square = np.square(error)
    return dict(
        mae=float(np.mean(np.abs(error))),
        inside=float(square[mask].mean()),
        outside=float(square[~mask].mean()),
    )


def read_model(root, rows, name, seed=SEED):
    video = name in ("hy", "hy_swapped")
    shape = MODELS["hy" if video else name]
    noise = np.random.default_rng(seed).standard_normal(shape, dtype=np.float32)
    results, raw, history_change, cache = {}, {}, {}, {}
    checks = {}
    for r in rows:
        key = r["id"]
        with np.load(root / name / (key + ".npz"), allow_pickle=False) as saved:
            if (
                saved["seed"].item() != seed
                or np.float32(saved["sigma"].item()) != SIGMA
            ):
                raise ValueError(f"{key}: inconsistent noise schedule")

            def field(k):
                a = saved[k]
                if (
                    a.shape != shape
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"{key}: invalid {k}")
                return a

            target, pred = field("target"), field("prediction")
            results[key] = mse(target, pred)
            if name != "hy_swapped":
                mask = local_mask(r["pair"], shape[0])
                for metric, value in sensitivity(
                    np.subtract(target, pred, dtype=np.float64), mask
                ).items():
                    checks.setdefault(name + "_" + metric, {})[key] = value
            raw[key] = mse(target, (np.float32(1) - SIGMA) * target + SIGMA * noise)
            if video:
                history = field("history")
                if history.tobytes() != cache.setdefault(
                    r["source"], history.tobytes()
                ):
                    raise ValueError(f"{key}: history depends on future")
                history_change[key] = mse(target, history)
    if video and len(set(cache.values())) != 16:
        raise ValueError("Collapsed histories")
    extra = {name + "_no_step": raw, **checks}
    if history_change:
        extra["hy_history_change"] = history_change
    return results, extra


def compare_history(primary, other):
    """Effect of moving history near -> far at each fixed future support."""
    deltas = {}
    for i, pair in primary["pairs"].items():
        alt = other["pairs"][i]
        deltas[i] = dict(
            near=alt["near"]["gap"] - pair["near"]["gap"],
            far=pair["far"]["gap"] - alt["far"]["gap"],
        )
    return dict(
        toward_history=sum(d > 0 for v in deltas.values() for d in v.values()),
        both=sum(min(v.values()) > 0 for v in deltas.values()),
        choice_flips=sum(
            primary["pairs"][i][s]["gap"] * other["pairs"][i][s]["gap"] < 0
            for i in deltas
            for s in SUPPORTS
        ),
        flips_toward_history=sum(
            primary["pairs"][i][s]["rotation"] == s
            and other["pairs"][i][s]["rotation"] not in (s, "tie")
            for i in deltas
            for s in SUPPORTS
        ),
        deltas=deltas,
    )


def check_swap(root, rows):
    ids = {(r["pair"], r["support"], r["motion"]): r["id"] for r in rows}
    for r in rows:
        other = ids[r["pair"], "far" if r["support"] == "near" else "near", r["motion"]]
        file = r["id"] + ".npz"
        with (
            np.load(root / "hy" / file) as ref,
            np.load(root / "hy_swapped" / file) as alt,
            np.load(root / "hy" / (other + ".npz")) as neighbor,
        ):
            if (
                ref["target"].tobytes() != alt["target"].tobytes()
                or neighbor["history"].tobytes() != alt["history"].tobytes()
            ):
                raise ValueError("Mismatched counterfactual history or changed future")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", nargs="*", metavar="MODEL")
    p.add_argument("--replication", action="store_true")
    args = p.parse_args()
    rep = args.replication
    seed = REPLICATION_SEED if rep else SEED
    root = args.root
    rows = load_cases(root, rep)
    check_design(rows, rep)
    if sorted(rows, key=lambda r: r["id"]) != prepare(
        root, verify=True, replication=rep
    ):
        raise ValueError("Trial mapping or source gesture changed")
    models = {}
    baselines = controls(rows)
    for name in args.models or (["ideo"] if rep else MODELS):
        if rep and name == "hy":
            p.error("HyNomas uses the primary design only")
        if name not in MODELS or name in models:
            p.error(f"Invalid or duplicate model {name}")
        models[name], extra = read_model(root, rows, name, seed)
        baselines.update(extra)
    if "hy" in models:
        check_swap(root, rows)
        baselines["hy_swapped"], _ = read_model(root, rows, "hy_swapped")
    summary = {}
    print(
        "method   switch/8  rotation/16  interaction/8  winners"
        if rep
        else "method   switch/8  rotation/16  four-way/16  both/8  interaction/8  winners"
    )
    for name, values in {**models, **baselines}.items():
        a = summary[name] = summarize(rows, values, rep)
        if rep:
            print(name, a["switch"], a["rotation_wins"], a["interaction"], a["winners"])
            continue
        print(
            name,
            *(
                a[k]
                for k in (
                    "switch",
                    "rotation_wins",
                    "wins",
                    "both",
                    "interaction",
                    "winners",
                )
            ),
        )
    data = dict(models=models, controls=baselines, summary=summary)
    if "hy" in models:
        history = data["history"] = compare_history(
            summary["hy"], summary["hy_swapped"]
        )
        print(
            "History intervention", {k: v for k, v in history.items() if k != "deltas"}
        )
    (root / "scores.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
