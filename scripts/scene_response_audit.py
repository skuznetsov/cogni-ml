"""Audit a complete paired run and compare response strength to local contrast."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_response_inputs import injection, requests
from scene_response_score import cell_maps, summarize


def appearance(source, image, distance):
    """Training-free source-only heuristics, evaluated on the same latent grid."""
    h, w = distance.shape
    local = distance <= max(20, float(distance.min()))
    x = source.astype(float)
    x -= x.mean(axis=(0, 1))
    cue = x[local].mean(0)
    norm = np.linalg.norm(x, axis=-1) * np.linalg.norm(cue)
    cosine = np.divide(x @ cue, norm, out=np.zeros_like(norm), where=norm > 0)
    with Image.open(image) as original:
        if original.size != (512, 512):
            raise ValueError("Unexpected source dimensions")
        rgb = np.asarray(
            original.convert("RGB").resize((w, h), Image.Resampling.BOX), dtype=float
        )
    return dict(
        latent_cosine=cosine, color=-np.linalg.norm(rgb - rgb[local].mean(0), axis=-1)
    )


def compare(m, contrast, comparison, baselines=None):
    """Average within a distance ring per moving cell, then across moving cells.

    A trial is one moving cell versus one eligible control, with ties worth
    half a win. Nearby rings, large control regions and unpaired cells cannot
    add extra votes. Contrast matching additionally requires a ratio in [1/2, 2].
    """
    r = (m["distance"] / 16).astype(int)
    scores = m["response_norm"]
    moving = m["remote"] & m["mobile"] & ~m["anchor"] & (m["expected"] > 1e-8)
    reference = m["remote"] & comparison & ~m["mobile"]
    features = {"response": scores, "contrast": contrast, **(baselines or {})}
    trials = {k: [] for k in features}
    similar = {k: [] for k in features}

    def ranked(a, b):
        return (a > b).astype(float) + 0.5 * (a == b)

    for band in np.unique(r[moving]):
        use = moving & (r == band)
        other = reference & (r == band)
        if not other.any():
            continue
        x, y = contrast[use, None], contrast[other]
        pairs = (x <= 2 * y) & (y <= 2 * x)
        valid = np.flatnonzero(pairs.any(1))
        for name, values in features.items():
            rank = ranked(values[use, None], values[other])
            trials[name].extend(rank.mean(1))
            similar[name].extend(rank[i, pairs[i]].mean() for i in valid)

    def mean(x):
        return float(np.mean(x)) if x else None

    return dict(
        n=int(moving.sum()),
        paired=len(trials["response"]),
        matched=len(similar["response"]),
        **{k: mean(v) for k, v in trials.items()},
        **{"matched_" + k: mean(v) for k, v in similar.items()},
    )


def lever_templates(source, plus, minus, m, point, labels):
    """Compare complete response templates with privileged evaluation geometry.

    Away from the injection, the velocity difference has the opposite sign to
    the clean difference. A constant offset relocates a rotation's center
    without changing its angular displacement. Use the midpoint of the two
    motion extrema on each axis as the offset for a symmetric-bar control.
    """
    use = m["mobile"] & m["remote"] & ~m["anchor"]
    if not use.any():
        raise ValueError("No unperturbed lever cells")
    gy, gx = np.gradient(
        source.astype(float), 512 / source.shape[0], 512 / source.shape[1], axis=(0, 1)
    )
    response = (minus.astype(float) - plus.astype(float))[use]
    reference = m["flow"]
    truth = labels["flow"]
    values = truth[labels["mobile"]]
    offset = (values.max(0) + values.min(0)) * 0.5
    x, y = (np.asarray(point) * np.asarray(truth.shape[:2][::-1]) / 512).astype(int)
    local = truth[y, x]

    def cosine(flow):
        field = np.broadcast_to(flow, reference.shape)[use]
        expected = -gx[use] * field[:, 0, None] - gy[use] * field[:, 1, None]
        size = np.linalg.norm(expected) * np.linalg.norm(response)
        return float(np.sum(expected * response) / size) if size else None

    return {
        "reference": cosine(reference),
        "symmetric_bar": cosine(reference - offset),
        "translation": cosine(local),
    }


def pointer_baseline(source, delta, row, labels):
    """Project a uniform translation with the same sign test, without a model."""
    z = source.astype(float)
    gy, gx = np.gradient(z, 512 / z.shape[0], 512 / z.shape[1], axis=(0, 1))
    u = row["drag"] / np.linalg.norm(row["drag"])
    response = -(gx * u[0] + gy * u[1])
    m = cell_maps(
        z,
        z + response,
        z - response,
        delta,
        **labels,
        point=row["point"],
        drag=row["drag"],
    )
    record = summarize(m)
    return {
        k: record[k]
        for k in ("mobile_signed_agreement", "mobile_gain", "far", "other_link")
    }


def inspect(root, model, row):
    key = row["id"] + ".npz"
    with np.load(root / model / key) as z, np.load(root / "labels" / key) as labels:
        source = z["source"]
        delta = z["delta"]
        if not np.array_equal(delta, injection(source, row["point"], row["drag"])):
            raise ValueError("Injected tangent mismatch for " + key)
        target = z["target_source"] if "target_source" in z else source
        if target.shape != source.shape:
            raise ValueError("Source and readout grids differ")
        m = cell_maps(
            target,
            z["plus"],
            z["minus"],
            delta,
            **labels,
            point=row["point"],
            drag=row["drag"],
        )
        if np.any(m["injected"] & (m["distance"] >= 40)):
            raise ValueError("Direct perturbation leaked into readout region")
        gradients = np.gradient(target.astype(float), axis=(0, 1))
        contrast = np.sqrt(sum((g * g).sum(-1) for g in gradients))
        baselines = appearance(target, row["image"], m["distance"])
        result = summarize(m)
        result["pointer"] = pointer_baseline(target, delta, row, labels)
        if row["category"] == "seesaw":
            result["velocity_templates"] = lever_templates(
                target, z["plus"], z["minus"], m, row["point"], labels
            )
        result["background_rank"] = compare(
            m, contrast, ~m["neighbor"] & ~m["anchor"], baselines
        )
        result["anchor_rank"] = compare(m, contrast, m["anchor"], baselines)
        result["neighbor_rank"] = compare(m, contrast, m["neighbor"], baselines)
    return result, m


def velocity_diagnostic(scored):
    """Exploratory readout. Positive velocity has negative clean cosine."""
    near = [r["near_parallel"]["template_cosine"] for r in scored]
    far = [r["far"]["template_cosine"] for r in scored]
    transverse = [r["far"]["transverse_cosine"] for r in scored]
    both = [
        (n, f, t)
        for n, f, t in zip(near, far, transverse)
        if n is not None and f is not None and t is not None
    ]
    templates = [r["velocity_templates"] for r in scored]
    valid = [t for t in templates if None not in t.values()]
    return dict(
        far_positive=sum(f < 0 for f in far if f is not None),
        far_total=sum(f is not None for f in far),
        both_positive=sum(n < 0 and f < 0 for n, f, _ in both),
        both_and_far_dominant=sum(n < 0 and -f > abs(t) for n, f, t in both),
        paired_total=len(both),
        beats_translation=sum(t["reference"] > t["translation"] for t in valid),
        beats_symmetric=sum(t["reference"] > t["symmetric_bar"] for t in valid),
        templates_total=len(valid),
    )


def audit(root, model, category=None):
    rows = requests(root / "cases.json")
    if category is not None:
        rows = [r for r in rows if r["category"] == category]
        if not rows:
            raise ValueError("No gestures in the requested category")
    results = {}
    for row in rows:
        record, _ = inspect(root, model, row)
        results[row["id"]] = dict(
            scene=row["scene"], category=row["category"], **record
        )
    far = [row["far"] for row in results.values() if row["category"] == "seesaw"]
    valid = [r for r in far if r["gain"] is not None]
    joint = [r for r in valid if r["identifiable_gain"] is not None]
    primary = dict(
        positive=sum(r["gain"] > 0 for r in valid),
        eligible=len(valid),
        agreements=float(np.mean([r["signed_agreement"] for r in valid]))
        if valid
        else None,
        dominates=sum(
            r["identifiable_gain"] > abs(r["orthogonal_gain"]) for r in joint
        ),
        identifiable=len(joint),
    )
    print(model, primary)
    report = {}
    for category in sorted({r["category"] for r in results.values()}):
        group = [r for r in results.values() if r["category"] == category]
        if len({r["scene"] for r in group}) != len(group):
            raise ValueError("Categories must contain one gesture per source")
        fields = {}
        for key in (
            "mobile_signed_agreement",
            "mobile_gain",
            "background_rank",
            "neighbor_rank",
            "anchor_rank",
        ):
            if key.endswith("_rank"):
                for field in (
                    "response",
                    "contrast",
                    "color",
                    "latent_cosine",
                    "matched_response",
                    "matched_contrast",
                    "matched_color",
                    "matched_latent_cosine",
                ):
                    fields[key + "." + field] = [r[key][field] for r in group]
            else:
                fields[key] = [r[key] for r in group]
        report[category] = {}
        for key, values in fields.items():
            v = [x for x in values if x is not None]
            report[category][key] = dict(
                n=len(v), mean=float(np.mean(v)) if v else None
            )
        print(category, json.dumps(report[category], allow_nan=False))
    velocity = velocity_diagnostic(
        [r for r in results.values() if r["category"] == "seesaw"]
    )
    print(model, "velocity", velocity)
    output = dict(primary=primary, velocity=velocity, categories=report, cases=results)
    (root / model / "audit.json").write_text(
        json.dumps(output, allow_nan=False, indent=2) + "\n"
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--category", help="Audit a category-only run")
    args = parser.parse_args()
    for name in args.models:
        audit(args.root, name, args.category)
