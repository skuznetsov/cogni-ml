"""Fit angle-independent heatmaps and cache one prediction per registered source."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from qwen_image21_scene_draft import View
from qwen_image21_scene_draft_train import SEEDS
from qwen_image21_scene_pivot import registrations
from qwen_image21_scene_pivot_net import fit_pivot, locate


def run(cache, root):
    models = []
    for seed in SEEDS:
        start = perf_counter()
        model = fit_pivot(cache, seed)
        save_file(model.state_dict(), str(root / f"pivot-{seed}.safetensors"))
        print(seed, "training seconds", round(perf_counter() - start, 2), flush=True)
        models.append(model)
    results = {}
    for row in registrations():
        if row["split"] == "train":
            continue
        ident = row["id"]
        view = View(cache, ident, row["elbow"], row["palm"])
        start = perf_counter()
        pts = np.array([locate(m, view) for m in models])
        results[ident] = dict(
            ms=(perf_counter() - start) * 1000,
            points=pts.tolist(),
            pivot=pts.mean(0).tolist(),
        )
    (root / "heatmaps.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("root", type=Path)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
