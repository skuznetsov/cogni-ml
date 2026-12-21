"""Supervised palm-conditioned localization from single-token influence maps.

Usage: INPUT_JSON OUTPUT_JSON. The baseline uses geometry alone.
"""

import json
import sys
from pathlib import Path

import numpy as np

from qwen_image21_scene_search import GRID, XY, fixtures


def gaussian(distance, width):
    return np.exp(-np.sum(distance * distance, axis=-1) / (2 * width**2))


def geometry(palm):
    delta = XY - palm
    center = np.array([95.5, 95.5]) - palm
    unit = center / max(np.linalg.norm(center), 1.0)
    along = delta @ unit
    across = delta @ np.array([-unit[1], unit[0]])
    radius = np.linalg.norm(delta, axis=1)
    # Fixed basis, identical for every query. Learn its coefficients on train.
    cols = [
        np.ones(256),
        delta[:, 0] / 96,
        delta[:, 1] / 96,
        along / 96,
        abs(across) / 96,
    ]
    for r in (24, 48, 72):
        for a in (-1, 0, 1):
            cols.append(
                np.exp(
                    -0.5 * ((radius - r) / 16) ** 2
                    - 0.5 * ((along - a * radius) / 22) ** 2
                )
            )
    return np.stack(cols, axis=1)


def influence(values, source, palm):
    v = np.asarray(values, dtype=np.float64).reshape(256).copy()
    if not np.isfinite(v).all() or (v < 0).any() or not 0 <= source < 256:
        raise ValueError("invalid influence map")
    v[source] = 0
    # Remove the query location even for a shuffled map.
    v[np.argmin(np.sum((XY - palm) ** 2, axis=1))] = 0
    scale = v.max()
    v = v / scale if scale > 0 else v
    grid = v.reshape(16, 16)
    padded = np.pad(grid, 1, mode="edge")
    smooth = (
        sum(padded[y : y + 16, x : x + 16] for y in range(3) for x in range(3)).reshape(
            -1
        )
        / 9
    )
    return np.stack([v, smooth], axis=1)


def fit(x, y):
    x = np.concatenate(x)
    y = np.concatenate(y)
    mean = x.mean(0)
    scale = x.std(0)
    # Keep intercept intact and avoid dividing by a constant column.
    mean[0], scale[0] = 0, 1
    scale = np.maximum(scale, 1e-6)
    z = (x - mean) / scale
    ridge = np.eye(z.shape[1]) * (0.01 * len(z))
    ridge[0, 0] = 0
    weights = np.linalg.solve(z.T @ z + ridge, z.T @ y)
    return mean, scale, weights


def predict(model, x):
    mean, scale, weights = model
    scores = ((x - mean) / scale) @ weights
    result = []
    for col in scores.T:
        index = int(np.argmax(col))
        local = (abs(GRID - GRID[index]) <= 1).all(axis=1)
        w = np.exp(2 * (col[local] - col[local].max()))
        result.append((w @ XY[local] / w.sum()).tolist())
    return result


HARD = ("ninja22_062", "ninja22_078")
JOINTS = ("elbow", "shoulder")


def summarize(predictions, samples):
    errors = np.array(
        [
            [np.linalg.norm(np.asarray(pred[j]) - arm[p]) for j, p in enumerate(JOINTS)]
            for pred, (_, arm, _, _) in zip(predictions, samples)
        ]
    )

    def metrics(e):
        return {
            p: {
                "median_px": float(np.median(e[:, j])),
                "within_12": int((e[:, j] <= 12).sum()),
                "within_24": int((e[:, j] <= 24).sum()),
                "n": len(e),
            }
            for j, p in enumerate(JOINTS)
        }

    frames = {}
    for ident in HARD:
        indices = [k for k, row in enumerate(samples) if row[0] == ident]
        if not indices:
            continue
        arms = []
        for arm_index, k in enumerate(indices):
            arms.append(
                {
                    "arm_index": arm_index,
                    "palm": samples[k][1]["palm"],
                    "targets": {p: samples[k][1][p] for p in JOINTS},
                    "predicted": {p: predictions[k][j] for j, p in enumerate(JOINTS)},
                    "error_px": {p: float(errors[k, j]) for j, p in enumerate(JOINTS)},
                }
            )
        frames[ident] = {"metrics": metrics(errors[indices]), "arms": arms}
    return {"heldout": metrics(errors), "frames": frames}


def run(data, fixture_data=None):
    subjects, train, test = fixtures() if fixture_data is None else fixture_data
    frames = {str(f["id"]): f for f in data["frames"]}
    if set(train + test) - frames.keys():
        raise ValueError("missing fixture frames")
    rows = {}
    for ident in train + test:
        arms = [a for a in subjects[ident]["arms"] if a["clear"]]
        supplied = frames[ident]["arms"]
        if len(supplied) != len(arms):
            raise ValueError(f"arm count mismatch {ident}")
        for a, b in zip(arms, supplied):
            if any(
                not np.array_equal(a[k], b[k]) for k in ("palm", "elbow", "shoulder")
            ):
                raise ValueError(f"fixture mismatch {ident}")
        rows[ident] = arms
    output = {}
    for layer in ("H11", "H4", "H7"):
        if not all(layer in frames[i]["maps"] for i in train + test):
            continue
        maps = {
            i: {int(m["source"]): m["values"] for m in frames[i]["maps"][layer]}
            for i in train + test
        }
        samples = []
        for partition in (train, test):
            group = []
            for ident in partition:
                for arm in rows[ident]:
                    palm = np.asarray(arm["palm"])
                    source = int(np.argmin(np.sum((XY - palm) ** 2, axis=1)))
                    if source not in maps[ident]:
                        raise ValueError(f"missing source {ident} {source} {layer}")
                    group.append((ident, arm, source, maps[ident][source]))
            samples.append(group)
        if len(samples[1]) != 47:
            raise ValueError("unexpected held-out arm count")

        def features(group, mode):
            result = []
            for n, (ident, arm, source, values) in enumerate(group):
                palm = np.asarray(arm["palm"])
                g = geometry(palm)
                if mode != "geometry":
                    if mode == "shuffled":
                        # First cyclic successor from a different frame.
                        step = 1
                        while group[(n + step) % len(group)][0] == ident:
                            step += 1
                        _, _, source, values = group[(n + step) % len(group)]
                    g = np.column_stack([g, influence(values, source, palm)])
                result.append(g)
            return result

        labels = [
            np.stack([gaussian(XY - a[p], 12) for p in ("elbow", "shoulder")], axis=1)
            for _, a, _, _ in samples[0]
        ]
        results = {}
        for mode in ("geometry", "true", "shuffled"):
            model = fit(features(samples[0], mode), labels)
            predictions = [predict(model, x) for x in features(samples[1], mode)]
            results[mode] = summarize(predictions, samples[1])
        # Evaluate wrong-image maps with the true-map model. No control labels
        # participate in fitting. The aggregate covers supplied held-out frames.
        key = layer + "_wrong_image"
        available = [i for i in test if key in frames[i]["maps"]]
        if available:
            model = fit(features(samples[0], "true"), labels)
            control_samples, predictions = [], []
            for row in samples[1]:
                ident, arm, source, _ = row
                if ident not in available:
                    continue
                lookup = {
                    int(m["source"]): m["values"] for m in frames[ident]["maps"][key]
                }
                x = np.column_stack(
                    [
                        geometry(np.asarray(arm["palm"])),
                        influence(lookup[source], source, arm["palm"]),
                    ]
                )
                predictions.append(predict(model, x))
                control_samples.append(row)
            if control_samples:
                results["wrong_image_same_coordinates"] = summarize(
                    predictions, control_samples
                )
        output[layer] = results
    return output


def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(run(data), indent=2) + "\n")


if __name__ == "__main__":
    main()
