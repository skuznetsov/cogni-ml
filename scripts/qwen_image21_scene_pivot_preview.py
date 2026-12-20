"""Apply source-only pivot estimates. Test cuffs are absent from the commands."""

import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from qwen_image21_scene_draft import Renderer, View
from qwen_image21_scene_pivot import commands, hinge
from qwen_image21_scene_pivot_joint import load, predict, VARIANTS

COPIED = ("source", "target", "coarse", "ffn")
QUERIES = (
    "qq",
    "raw_qk",
    "post_qq",
    "qk",
    "attention",
    "learned_q",
    "learned_k",
    "oriented",
    "blend",
)
RENDERED = (*QUERIES, "pivot", "hard", *VARIANTS)
TIMED = ("coarse", "pivot", "learned_q", "aux")


def split(prior, ident):
    return prior if ident.startswith("ninja22_") else prior / "near"


def flow(method, view, angle, points, models):
    if method == "coarse":
        return view.field(angle)
    if method == "hard":
        return hinge(
            view.grid - np.asarray(points["pivot"], np.float32), angle, view.side
        )[0]
    if method in models:
        return predict(models[method], view, angle, points["pivot"])
    return view.field(angle, points[method])


def render(cache, prior, root, weights):
    heat = json.loads((root / "heatmaps.json").read_text())
    q = json.loads((root / "query_points.json").read_text())
    models = load(root)
    for name in (*COPIED, *RENDERED):
        (root / name).mkdir(exist_ok=True)
    records = []
    renderer = Renderer(root, weights, cache)
    rows = commands()
    try:
        for ident in dict.fromkeys(r["id"] for r in rows):
            use = [r for r in rows if r["id"] == ident]
            view = View(cache, ident, use[0]["elbow"], use[0]["palm"])
            points = dict(q[ident], pivot=heat[ident]["pivot"])
            renderer.render(view)
            for r in use:
                base = r["key"] + ".png"
                for name in COPIED:
                    shutil.copyfile(
                        split(prior, ident) / name / base, root / name / base
                    )
                for name in RENDERED:
                    field = flow(name, view, r["angle"], points, models)
                    renderer.render(view, field, root / name / base)
            for j, r in enumerate(use):
                for name in TIMED[j:] + TIMED[:j]:
                    start = perf_counter()
                    field = flow(name, view, r["angle"], points, models)
                    response = renderer.render(view, field)
                    elapsed = (perf_counter() - start) * 1e3
                    if response["load_ms"] != 0:
                        raise ValueError("cold preview")
                    records.append(
                        dict(
                            key=r["key"],
                            method=name,
                            wall_ms=elapsed,
                            render_ms=response["ms"],
                        )
                    )
            check = root / "rest.png"
            renderer.render(view, flow("aux", view, 0, points, models), check)
            if (
                check.read_bytes()
                != (root / "source" / (use[0]["key"] + ".png")).read_bytes()
            ):
                raise ValueError("nonidentity after preview")
            check.unlink()
            print(ident, "zero replay OK", flush=True)
    finally:
        renderer.close()
    (root / "timing.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "prior", "root", "weights"):
        p.add_argument(name, type=Path)
    torch.set_num_threads(2)
    render(**vars(p.parse_args()))
