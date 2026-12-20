"""Supplemental aperture probes, separate from the locked comparison."""

import argparse
import itertools
import json
from pathlib import Path

import qwen_image21_aperture as lab
import qwen_image21_aperture_score as evaluation
import qwen_image21_composition as comp
import qwen_image21_composition_svd as svd
import qwen_image21_mixed_cells as mixed
import qwen_image21_pendant_move as move


def cases(base, previous):
    for row in evaluation.test_rows(base / "test"):
        yield base / "test", row
    # This earlier witness motivated the experiment. Keep it out of the holdout.
    root = previous / "test"
    yield root, next(r for r in mixed.test_rows(root) if r["key"] == "m05")


def predict(base, model, previous):
    folder = base / "train" / model / "aperture"
    final = lab.checkpoint(folder, model)
    warm = lab.ApertureNet(model)
    path = folder / "warm.safetensors"
    if (
        mixed.digest(path)
        != json.loads((folder / "fit.json").read_text())["sha256"]["warm"]
    ):
        raise ValueError("Warm checkpoint mismatch")
    warm.load_weights(str(path))
    out = base / "probes" / model / "latent"
    out.mkdir(parents=True)
    for root, row in cases(base, previous):
        for order, plain in itertools.product(move.ORDERS, (False, True)):
            inputs = lab.inputs(root, model, row, order, plain)
            if row["key"] == "m05":
                arms = {"net": lab.apply(final, inputs)}
            else:
                arms = {"route": inputs[1], "warm": lab.apply(warm, inputs)}
            for arm, z in arms.items():
                key = f"{row['key']}_{order}_{arm}{'twin' if plain else ''}"
                svd.save_z(out / f"{key}.f32", z)
    comp.save_json(out.parent / "locked.json", svd.digest(out))


def score(base, model, previous):
    d = base / "probes" / model
    locked = json.loads((d / "locked.json").read_text())
    if len(locked) != 100 or locked != svd.digest(d / "latent"):
        raise ValueError("Changed or incomplete probe predictions")
    results = {}
    for root, row in cases(base, previous):
        k = row["key"]
        a, _, b = move.geometry(root, row)
        mark = move.mask(root, k, "mark")
        hole = mixed.opening(b, a)
        refs = root / model / "png"
        visible, plain = (comp.png(refs / f"{k}_{s}.png") for s in ("ba", "baplain"))
        results[k] = {}
        for order in move.ORDERS:
            target = comp.png(refs / f"{k}_{order}.png")
            results[k][order] = {}
            arms = ("old", "net") if k == "m05" else ("route", "warm")
            for arm in arms:
                if arm == "old":
                    pred, twin = (
                        comp.png(refs / f"{k}_{order}_{s}.png") for s in ("net", "twin")
                    )
                else:
                    pred, twin = (
                        comp.png(d / "png" / f"{k}_{order}_{arm}{s}.png")
                        for s in ("", "twin")
                    )
                stat = move.response(pred, twin, visible, plain, mark)
                stat.update(
                    aperture=evaluation.aperture_error(pred, target, hole),
                    diamond=move.region_error(pred, target, mark),
                    object=move.region_error(pred, target, a | b),
                )
                results[k][order][arm] = stat
    comp.save_json(d / "score.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("base", type=Path)
    parser.add_argument("model", choices=comp.CHANNELS)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    (predict if args.action == "predict" else score)(
        args.base, args.model, args.previous
    )
