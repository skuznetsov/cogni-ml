"""Score native aperture predictions and matched background changes."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import qwen_image21_composition as comp
import qwen_image21_composition_svd as svd
import qwen_image21_mixed_cells as mixed
import qwen_image21_pendant_move as move

ARMS = ("svd", "old", "net")
BACKGROUNDS = ("dark", "light", "pattern")


def test_rows(root):
    rows = json.loads((root / "data/rows.json").read_text())
    if [r["key"] for r in rows] != [f"h{i:02d}" for i in range(12)]:
        raise ValueError("Unexpected aperture keys")
    poses = []
    for i in range(0, 12, 3):
        group = rows[i : i + 3]
        pose = (group[0]["dx"], group[0]["dy"])
        if tuple(r["background"] for r in group) != BACKGROUNDS or any(
            (r["dx"], r["dy"]) != pose for r in group
        ):
            raise ValueError("Unmatched background triple")
        poses.append(pose)
    if set(poses) != set(itertools.product((-48, -80), (-32, 32))):
        raise ValueError("Unexpected aperture poses")
    return rows


def aperture_error(pred, target, mask):
    """Unweighted mean of RGB bytes, with a separate positive-tail guard."""
    if not mask.any():
        raise ValueError("Empty aperture")
    delta = (pred[..., :3].astype(float) - target[..., :3]).mean(axis=-1)[mask]
    mae = float(np.abs(pred[mask, :3].astype(float) - target[mask, :3]).mean())
    bias = float(delta.mean())
    bright = float((delta > 20).mean())
    return dict(
        mae=mae,
        bias=bias,
        bright_fraction=bright,
        passes=mae <= 10 and abs(bias) <= 5 and bright <= 0.05,
    )


def aperture_change(dark, light, native_dark, native_light, mask):
    """Project the predicted mean RGB change onto the matched native change."""
    if not mask.any():
        raise ValueError("Empty aperture")

    def delta(a, b):
        return (b[..., :3].astype(float) - a[..., :3]).mean(axis=-1)[mask]

    actual = delta(dark, light)
    reference = delta(native_dark, native_light)
    if abs(float(reference.mean())) <= 20:
        raise ValueError("Weak native aperture contrast")
    return dict(
        reference=float(reference.mean()),
        response=float(actual.mean()),
        gain=float(np.dot(actual, reference) / np.dot(reference, reference)),
    )


def score(base: Path, model: str):
    root = base / "test"
    d = root / model
    rows = test_rows(root)
    locked = json.loads((d / "locked.json").read_text())
    expected = {
        f"{r['key']}_{order}_{arm}{suffix}.f32"
        for r, order, arm, suffix in itertools.product(
            rows, move.ORDERS, ARMS, ("", "twin")
        )
    }
    if (
        not isinstance(locked, dict)
        or set(locked) != expected
        or locked != svd.digest(d / "latent")
    ):
        raise ValueError("Changed or incomplete predictions")
    results = {}
    for i in range(0, len(rows), 3):
        group = rows[i : i + 3]
        geometry = [move.geometry(root, row) for row in group]
        masks = [move.mask(root, row["key"], "mark") for row in group]
        if any(
            not np.array_equal(x, y)
            for g in geometry[1:]
            for x, y in zip(geometry[0], g)
        ) or any(not np.array_equal(masks[0], m) for m in masks[1:]):
            raise ValueError("Background triple geometry mismatch")
        a, b0, b = geometry[0]
        fixed, moved = mixed.opening(a, b), mixed.opening(b, a)
        if fixed.sum() != 69 or moved.sum() != 69:
            raise ValueError("Unexpected exposed aperture")
        mixed_cells = mixed.selection(a, b)
        active_cells = ndi.binary_dilation(mixed_cells, comp.EIGHT)
        foreground = {}
        for row, mark in zip(group, masks):
            k = row["key"]

            def raw(s):
                return comp.png(root / "data/frames" / f"{k}_{s}.png")

            def native(s):
                return comp.png(d / "png" / f"{k}_{s}.png")

            if (
                mark.sum() != 85
                or (mark & ~(a & b)).any()
                or not np.array_equal(
                    mark, np.any(raw("ba") != raw("baplain"), axis=-1)
                )
            ):
                raise ValueError("Invalid diamond")
            start, visible, plain = map(native, ("start", "ba", "baplain"))
            results[k] = {}
            bg = ~(a | b)
            unchanged = bg & ~b0
            distance = ndi.distance_transform_edt(bg)
            for order in move.ORDERS:
                target, truth = native(order), raw(order)
                if not np.array_equal(
                    truth[~bg], foreground.setdefault(order, truth[~bg])
                ):
                    raise ValueError("Background triple changed the foreground")
                if not np.array_equal(truth[unchanged], raw("start")[unchanged]):
                    raise ValueError("Background changed in the fixture")
                result = dict(
                    mixed_cells=int(mixed_cells.sum()),
                    active_cells=int(active_cells.sum()),
                    floor=move.region_error(target, start, unchanged),
                    raw_floor=move.region_error(target, truth, bg),
                    target_min=int(target[..., 3].min()),
                )
                front, rear = (a, b) if order == "ab" else (b, a)
                rim = ndi.binary_dilation(moved, iterations=3) & (
                    b if order == "ba" else b & ~a
                )
                if not rim.any():
                    raise ValueError("Empty aperture rim")
                regions = dict(
                    diamond=mark,
                    object=~bg,
                    background=bg,
                    vacated=bg & b0,
                    fixed_hole=fixed,
                    moved_hole=moved,
                    exterior=~ndi.binary_fill_holes(a | b),
                    edge=bg & (distance <= 3),
                    far=distance > 3,
                    rim=rim,
                    front=front,
                    rear=rear & ~front,
                )
                for arm in ARMS:
                    pred, twin = (
                        native(f"{order}_{arm}{suffix}") for suffix in ("", "twin")
                    )
                    stat = move.response(pred, twin, visible, plain, mark)
                    stat.update(
                        {
                            name: move.region_error(pred, target, mask)
                            for name, mask in regions.items()
                        }
                    )
                    stat.update(
                        unchanged=move.region_error(pred, start, unchanged),
                        plane=move.region_error(pred, truth, bg),
                        backing=mixed.backing(pred, target, raw("bg"), ~bg),
                        alpha_min=int(pred[..., 3].min()),
                        alpha_low=int((pred[..., 3] < 240).sum()),
                        aperture=aperture_error(pred, target, moved),
                    )
                    stat["passes"] = (
                        stat["ratio"] <= 0.1 and stat["diamond"]["mae"] <= 5
                        if order == "ab"
                        else stat["gain"] >= 0.5
                    )
                    result[arm] = stat
                results[k][order] = result
        dark, light = (r["key"] for r in group[:2])
        for order, arm in itertools.product(move.ORDERS, ARMS):

            def image(key, suffix):
                return comp.png(d / "png" / f"{key}_{suffix}.png")

            change = aperture_change(
                image(dark, f"{order}_{arm}"),
                image(light, f"{order}_{arm}"),
                image(dark, order),
                image(light, order),
                moved,
            )
            for row in group:
                results[row["key"]][order][arm]["aperture_change"] = change
    comp.save_json(d / "score.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("model", choices=comp.CHANNELS)
    args = parser.parse_args()
    score(args.base, args.model)
