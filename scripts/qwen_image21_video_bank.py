"""Exploratory read-only memory for upright, registered views of a printed face.

Learn a linear readability score on the *other* movie. Query-time ranking uses
only past clear latent codes. OCR is restricted to training labels and scoring.
"""

import argparse
from pathlib import Path

import numpy as np

import qwen_image21_composition as comp
import qwen_image21_video_data as data
import qwen_image21_video_memory as memory
import qwen_image21_video_score as quality


def features(z):
    # Per-channel contrast, spatial difference and curvature in the native grid.
    terms = [z.std((0, 1))]
    for order in [1, 2]:
        for axis in [0, 1]:
            terms.append(np.abs(np.diff(z, n=order, axis=axis)).mean((0, 1)))
    return np.concatenate(terms).astype("d")


def fit(x, y):
    x = np.stack(x)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-5)
    x = (x - mu) / sd
    # Kernel ridge. The normalized linear kernel has mean diagonal near one.
    w = (
        x.T
        @ np.linalg.solve(
            x @ x.T / x.shape[1] + 0.25 * np.eye(len(x)), np.asarray(y) - np.mean(y)
        )
        / x.shape[1]
    )
    return mu, sd, w


def rank(rows, clip, cutoff, reader, params):
    mu, sd, w = params

    def score(row):
        return float(((features(reader(row)) - mu) / sd) @ w)

    valid = [
        r
        for r in rows
        if r["obj"] == "box"
        and r["clip"] == clip
        and r["state"] == "clear"
        and r["i"] <= cutoff
    ]
    if not valid:
        raise ValueError("No earlier panel")
    return max(valid, key=score)


def cases(clip):
    schedule = {k: s for k, s in data.events(clip).items() if s[0]["obj"] == "box"}
    lookup = data.annotations("box")
    extra = {21: (43, 60, 77), 22: (25, 32, 39)}
    schedule[f"extra{clip}"] = data.sequence(
        tuple(lookup[clip, j] for j in extra[clip])
    )
    return schedule


def test(root, model, binary, train):
    folder = root / model
    candidates = list(data.annotations("box").values())
    rows = [r for r in candidates if r["state"] == "clear" and r["clip"] == train]

    def path(r, raw=False):
        return (root / "crops" if raw else folder / "png") / (data.name(r) + ".png")

    def read(r):
        return memory.latent(root, model, r)

    labels = quality.recognize(binary, [path(r) for r in rows])
    scores = [quality.read_text(labels[path(r)]) for r in rows]
    fit_y = [len(s["words"]) + 2 * int(s["heading"]) for s in scores]
    params = fit([features(read(r)) for r in rows], fit_y)
    clip = 43 - train
    schedule = cases(clip)
    selected = {}
    for k, seq in schedule.items():
        a, b, c = seq
        pair = rank([a, b], clip, b["i"], read, params)
        bank = rank(candidates, clip, b["i"], read, params)
        selected[k] = {
            "raw": path(c, True),
            "native": path(c),
            "copy": path(a if memory.choose_memory(seq) else b),
            "pair": path(pair),
            "bank": path(bank),
        }
    # Freeze all choices before reading any withheld image or recognition.
    report = {
        "train": train,
        "model": model,
        "labels": dict(zip(map(data.name, rows), fit_y)),
        "choices": {k: {a: p.stem for a, p in v.items()} for k, v in selected.items()},
    }
    comp.save_json(folder / f"choices{train}.json", report)
    evaluation = quality.recognize(
        binary, [p for group in selected.values() for p in group.values()]
    )
    result = {}
    for k, files in selected.items():
        ocr = {a: quality.read_text(evaluation[p]) for a, p in files.items()}
        for a, row in ocr.items():
            row["hits"] = sorted(set(ocr["raw"]["words"]) & set(row["words"]))
            row["frame"] = files[a].stem
        result[k] = ocr
        print(
            model,
            k,
            *(
                f"{a} {r['frame'][-3:]} {int(r['heading'])}/{len(r['hits'])}"
                for a, r in ocr.items()
            ),
            flush=True,
        )
    comp.save_json(folder / f"bank{train}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("ocr", type=Path)
    args = p.parse_args()
    for model in comp.CHANNELS:
        for train in (22, 21):
            test(args.root, model, args.ocr, train)
