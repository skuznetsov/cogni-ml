"""Score the frozen still-contact protocol. Higher values prefer a candidate."""

import argparse
import json
from pathlib import Path

import numpy as np

from hy_contact_fixtures import flank_width
from hy_contact_probe import inputs
from hy_pivot_encode import pixels
from hy_pivot_inputs import path_gap
from hy_pivot_score import audit, summarize, continuity, cosine


def readout(fields, projected, cells, grab):
    if (
        fields.shape != (54, 3, 4, 64)
        or projected.shape != (4,)
        or not np.isfinite(fields).all()
        or (fields < 0).any()
        or not np.isfinite(projected).all()
        or (projected <= 0).any()
        or grab in np.ravel(cells)
    ):
        raise ValueError("Invalid maps or non-remote readout")
    mean = fields.astype(float).mean(axis=0)
    scores, maps = {}, {}
    for i, name in enumerate(("attention", "ffn", "tv")):
        raw, sham = mean[i, :2, grab], mean[i, 2:, grab]
        if (sham <= 0).any():
            raise ValueError("Undefined sham normalization")
        scores[name] = (raw / sham).tolist()
        scores[name + "_raw"] = raw.tolist()
        scores[name + "_sham"] = sham.tolist()
        scores[name + "_local"] = [
            float(mean[i, k, site].mean()) for k, site in enumerate(cells)
        ]
        if name != "tv":
            maps[name] = mean[i, :2].tolist()
    scores["projected"] = projected[:2].tolist()
    return scores, maps


def path_response(affinity, views, points, feet):
    """Exploratory loss in own-post coherence, including the edited cells."""
    if affinity.shape != (2, 5, 64, 64) or not np.isfinite(affinity).all():
        raise ValueError("Missing attention or FFN affinity")
    out = {}
    for name, matrices in (
        ("attention", affinity[0]),
        ("ffn", affinity[1]),
        ("dcae", [cosine(v) for v in views]),
    ):
        # continuity() returns a loss, lower when the path is coherent.
        losses = np.array(
            [
                continuity(m, points, feet, normalize=name != "attention")
                for m in matrices
            ]
        )
        own = losses[1:3].diagonal()
        out["path_" + name] = (-losses[0]).tolist()
        out["drop_" + name] = (own - losses[0]).tolist()
        # Sign selected after the first eight decoys. Independent check only
        # on the fresh paint/plain pairs. Keep the original direction too.
        if name in ("ffn", "dcae"):
            out["retention_" + name] = (losses[0] - own).tolist()
        out["matched_drop_" + name] = (own - losses[3:5].diagonal()).tolist()
    return out


def higher_wins(rows, scores):
    # The existing paired evaluator operates on losses.
    return summarize(
        rows,
        {id_: {k: [-a, -b] for k, (a, b) in v.items()} for id_, v in scores.items()},
    )


def run(root):
    jobs = {k: (j, d) for k, j, d in inputs(root)}
    rows = json.loads((root / "labels.json").read_text())
    audit([r | jobs[r["key"]][0] for r in rows], jobs)
    if {p.stem for p in (root / "maps").glob("*.npz")} != jobs.keys():
        raise ValueError("Expected exact coverage of inference queries")
    results, cases = {}, []
    for row in rows:
        key = row["key"]
        job, (views, cells, grab) = jobs[key]
        with np.load(root / "maps" / (key + ".npz")) as data:
            if cells != data["cells"].tolist() or grab != data["grab"].item():
                raise ValueError("Intervention geometry changed")
            scores, maps = readout(data["fields"], data["projected"], cells, grab)
            if job["feet"] is not None:
                scores.update(
                    path_response(data["affinity"], views, job["points"], job["feet"])
                )
        p, feet, click = job["points"], job["feet"], job["grab"]
        scores["proximity"] = (-np.linalg.norm(np.asarray(p) - click, axis=1)).tolist()
        if feet is not None:
            rgb = pixels(job["image"])
            scores["color"] = [-v for v in path_gap(rgb, p, feet)]
            scores["width"] = flank_width(rgb, p, feet)
        results[row["id"]] = scores
        display = {
            k: scores[k]
            for k in (
                "attention",
                "ffn",
                "tv",
                "attention_raw",
                "attention_sham",
                "ffn_raw",
                "ffn_sham",
            )
        }
        if feet is not None:
            for k in ("path_ffn", "retention_ffn", "retention_dcae", "width"):
                display[k] = scores[k]
        cases.append(
            dict(
                **row,
                image=job["image"],
                points=p,
                grab=click,
                cells=cells,
                maps=maps,
                scores=display,
            )
        )
    report = higher_wins(rows, results)
    for name, data in (
        ("summary", report),
        ("verdicts", results),
        ("gallery", dict(cases=cases)),
    ):
        (root / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(
        "Each entry gives both-correct / signed-direction / individual wins. Unpaired clips show wins only."
    )
    for name, methods in report.items():
        print(
            name,
            " ".join(
                f"{k}={r['both']}/{r['direction']}/{r['wins']}"
                if "both" in r
                else f"{k}={r['wins']}"
                for k, r in methods.items()
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
