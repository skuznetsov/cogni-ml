#!/usr/bin/env python3
"""Evaluate frozen native light analyzers on paired latent fixtures."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from qwen_image21_train_light_analyzer import CHANNELS, features, fitting_digest, manifest, predict, targets


def directions(y):
    a, e = np.deg2rad(y[:, :2]).T
    return np.column_stack((np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)))


def colors(y):
    rgb = np.column_stack((y[:, 2], np.zeros(len(y)), y[:, 3]))
    rgb = np.exp2(rgb - rgb.max(1, keepdims=True))
    return rgb / rgb.mean(1, keepdims=True)


def angle(a, b):
    cosine = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def errors(y, pred):
    if y.shape != pred.shape or not len(y):
        raise ValueError("need matching nonempty targets and predictions")
    return dict(n=len(y),
                direction_deg=float(angle(directions(y), directions(pred)).mean()),
                color_deg=float(angle(colors(y), colors(pred)).mean()),
                intensity_ev=float(np.abs(y[:, 4] - pred[:, 4]).mean()),
                diameter_deg=float(np.abs(np.exp2(y[:, 5]) - np.exp2(pred[:, 5])).mean()))


def score(rows, predictions):
    truth = targets(rows)
    indices = {r["key"]: i for i, r in enumerate(rows)}
    result = {}
    for kind in sorted({r["kind"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["kind"] == kind and r["split"] == "test"]
        group = {k: errors(truth[idx], p[idx]) for k, p in predictions.items()}
        p = predictions["spatial"]
        group["per_subject"] = {}
        for ident in sorted({rows[i]["id"] for i in idx}):
            ii = [i for i in idx if rows[i]["id"] == ident]
            group["per_subject"][ident] = errors(truth[ii], p[ii])
        gaps, true_gaps = [], []
        for i in idx:
            if "pair" in rows[i]:
                j = indices[rows[i]["pair"]]
                small, large = sorted((i, j), key=lambda k: truth[k, 5])
                gaps.append(float(2 ** p[large, 5] - 2 ** p[small, 5]))
                true_gaps.append(rows[large]["diameter"] - rows[small]["diameter"])
        if gaps:
            group["size_pairs"] = dict(n=len(gaps), ordered=sum(g > 0 for g in gaps),
                                       mean_gap_deg=float(np.mean(gaps)), gaps_deg=gaps,
                                       true_gap_deg=float(np.mean(true_gaps)))
        for variant in ("tint", "background"):
            ii = [i for i, r in enumerate(rows) if r["kind"] == kind
                  and r["split"] == "stress" and r["variant"] == variant]
            if ii:
                jj = [indices[rows[i]["pair"]] for i in ii]
                group[variant] = dict(drift=errors(p[jj], p[ii]), original=errors(truth[jj], p[jj]),
                                      changed=errors(truth[ii], p[ii]))
        result[kind] = group
    return result


def native_predictions(binary, model, codec, directory, rows, x):
    files = [directory / (r["key"] + ".f32") for r in rows]
    output = subprocess.check_output([binary, model, codec, *files], text=True)
    results = [json.loads(s) for s in output.splitlines()]
    if [p["file"] for p in results] != [f.name for f in files]:
        raise ValueError("missing, extra or reordered native predictions")
    raw = np.array([p["raw"] for p in results], dtype=float)
    expected = reference(model, "spatial", x)
    np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-7)
    decoded = [[p["az"], p["el"], *p["rgb"], p["ev"], p["diameter"]] for p in results]
    compare = np.column_stack((raw[:, :2], colors(raw), raw[:, 4], np.exp2(raw[:, 5])))
    np.testing.assert_allclose(decoded, compare, rtol=1e-10, atol=1e-10)
    records = {r["key"]: p for r, p in zip(rows, results)}
    return raw, records, float(np.abs(raw - expected).max())


def reference(model, name, x):
    with np.load(model / (name + ".npz"), allow_pickle=False) as data:
        weights = [data["arr_" + str(i)].astype(float) for i in range(8)]
    return predict(weights, x)


def evaluate(root, binary, alternate=None):
    rows = manifest(root / "rows.json")
    summary, records, extra = {}, {}, {}
    for codec, c in CHANNELS.items():
        model, directory = root / "models" / codec, root / "z" / codec
        selection = json.loads((model / "selection.json").read_text())
        if selection["fitting_digest"] != fitting_digest(rows):
            raise ValueError("training or validation labels changed")
        seen = {}
        x = features(rows, directory, codec, seen)
        known = {r["key"] for r in rows if r["split"] in ("train", "valid")}
        if {h: k for h, k in seen.items() if k in known} != selection["training_latents"]:
            raise ValueError("training or validation latents changed")
        raw, records[codec], parity = native_predictions(binary, model, codec, directory, rows, x)
        avg = targets([r for r in rows if r["split"] == "train"]).mean(0)
        with np.load(model / "ridge.npz", allow_pickle=False) as data:
            mu, inv, w, ym, ys = [data["arr_" + str(i)] for i in range(5)]
            ridge = (((x - mu) * inv) @ w) * ys + ym
        controls = dict(spatial=raw, ridge=ridge, constant=np.broadcast_to(avg, raw.shape),
                        shuffled=reference(model, "shuffled", x),
                        global_only=reference(model, "global", x[:, 32 * c:]))
        stats = score(rows, controls)
        stats["max_native_error"] = parity
        stats["native_rows"] = len(rows)
        if alternate:
            idx = [i for i, r in enumerate(rows) if r["split"] == "test" and r["kind"] == "portrait"]
            alt_rows = [rows[i] for i in idx]
            alt_dir = alternate / "z" / codec
            alt_x = features(alt_rows, alt_dir, codec, seen)
            pred, extra[codec], alt_parity = native_predictions(binary, model, codec, alt_dir, alt_rows, alt_x)
            stats["alternate"] = dict(mae=errors(targets(alt_rows), pred),
                                      drift=errors(raw[idx], pred), max_native_error=alt_parity)
            # Compare geometry and background sensitivity on exactly the same settings.
            refs = {r["pair"] for r in rows if r["split"] == "stress" and r["kind"] == "portrait"
                    and r["variant"] == "background"}
            matched = [i for i, r in enumerate(alt_rows) if r["key"] in refs]
            if matched:
                stats["alternate"]["background_matched_drift"] = errors(raw[idx][matched], pred[matched])
        summary[codec] = stats
        print(codec, json.dumps({k: stats[k]["spatial"] for k in ("portrait", "object")}))
    for path, data in ((root / "summary.json", summary), (root / "predictions.json", records)):
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if alternate:
        (alternate / "predictions.json").write_text(json.dumps(extra, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--alternate", type=Path, help="matched test portraits, same keys and lighting")
    args = parser.parse_args()
    evaluate(args.root, args.binary.resolve(), args.alternate)
