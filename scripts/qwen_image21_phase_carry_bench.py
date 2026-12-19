"""Measure source-only feature transport and static controls in the same worker."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from qwen_image21_phase_carry import kernel_for, prepare, project_basis, shift
from qwen_image21_phase_fit import CHANNELS
from qwen_image21_phase_local import ARMS, FOLD_ARMS, PREVIOUS, frozen, load, proposal
from qwen_image21_phase_multi_bench import run_arms
from qwen_image21_phase_student import digest, move, packed


def correct(state, dx, dy, predict, oldnet, stats, method, net):
    base, old = move(state.source, dx, dy, predict, oldnet, stats)
    stride = 8 if stats[2].size else 16
    if net is None or (dx or dy) % stride == 0:
        return base, old
    field = (
        shift(state.field, dx, dy)
        if method.startswith("carry_") or method in FOLD_ARMS
        else state.field
    )
    delta = packed(np.asarray(net(field, mx.array(proposal(old, dx, dy)[None]))[0]))
    support = (base != state.source.z).any(-1, keepdims=True)
    result = np.where(support, old + delta, state.source.z)
    if result.shape != old.shape or not np.isfinite(result).all():
        raise ValueError("Invalid residual prediction")
    return base, result


def verify_pair(left, right, init):
    if (
        left["initial"] != init["sha256"]
        or right["initial"] != init["sha256"]
        or any(left[k] != right[k] for k in ("seed", "epochs", "teacher_sha256"))
        or not all(
            np.isclose(left["before"][k], right["before"][k], atol=1e-6, rtol=1e-5)
            for k in ("object", "contour", "background", "global", "latent")
        )
    ):
        raise ValueError("Color controls need identical starting weights and budgets")


def verify_fold_pair(rgb, features, init):
    verify_pair(rgb, features, init)
    if (
        not rgb.get("feature_targets_sha256")
        or rgb["feature_targets_sha256"] != features.get("feature_targets_sha256")
        or not all(
            np.isclose(rgb["before"][k], features["before"][k], atol=1e-6, rtol=1e-5)
            for k in ("amplitude", "phase", "half", "final")
        )
    ):
        raise ValueError("Fold arms must share feature labels and starting responses")


def bench(root, parent, previous, run, codec, weights, worker, repeat, fold_run=None):
    start = time.perf_counter()
    predict, oldnet, stats = frozen(parent, previous, codec)
    prev = PREVIOUS[codec]
    cache = run / "cache"
    origin = previous / prev / codec
    old = json.loads((origin / "fit.json").read_text())
    if old["method"] != prev or old["sha256"] != digest(origin / "student.safetensors"):
        raise ValueError("Wrong v5 baseline")
    metadata, arms = {}, {}
    if fold_run is None:
        metadata[prev] = old
        arms[prev] = (oldnet, stats, prev, None)
    methods = ARMS if fold_run is None else ("carry_rgb", *FOLD_ARMS)
    for method in methods:
        source = fold_run if method in FOLD_ARMS else run
        net, info = load(source, codec, cache, previous, method)
        if any(info[k] != old[k] for k in ("teacher_sha256", "seed", "epochs")):
            raise ValueError("Unmatched v5 supervision or training budget")
        metadata[method] = info
        arms[method] = (oldnet, stats, method, net)
    if len({x["sha256"] for x in metadata.values()}) != len(arms):
        raise ValueError("Duplicate checkpoints")
    if fold_run is None:
        for branch in ("carry", "static"):
            _, init = load(run / "pre", codec, cache, previous, branch)
            verify_pair(metadata[branch + "_luma"], metadata[branch + "_rgb"], init)
    else:
        _, init = load(fold_run / "pre", codec, cache, previous, "fold")
        verify_fold_pair(metadata["fold_rgb"], metadata["fold_features"], init)
    with np.load(cache / codec / "basis.npz") as data:
        basis = data["basis"]
        mean, std = mx.array(data["mean"]), mx.array(data["std"])
    checked = False

    def prepare_source(src, decode):
        nonlocal checked
        if not checked:
            fresh = project_basis(kernel_for(decode, codec))
            if not np.allclose(fresh, basis, atol=1e-6):
                raise ValueError("Output projection mismatch")
            checked = True
        item = prepare(src, decode, basis)
        item.field = (item.field - mean) / std
        mx.eval(item.field)
        return item

    return run_arms(
        root,
        codec,
        weights,
        worker,
        repeat,
        tuple(arms),
        arms,
        predict,
        list(metadata.values()),
        start,
        prepare_fn=prepare_source,
        move_fn=correct,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "previous", "run"):
        parser.add_argument(name, type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("weights", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--fold-run", type=Path)
    parser.add_argument("--repeat", type=int, default=10)
    print(json.dumps(bench(**vars(parser.parse_args())), allow_nan=False))
