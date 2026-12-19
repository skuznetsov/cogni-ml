"""Compare matched folded students using different decoder projection widths."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np

from qwen_image21_phase_bench import elapsed
from qwen_image21_phase_carry import kernel_for, prepare, project_basis
from qwen_image21_phase_carry_bench import correct
from qwen_image21_phase_fit import CHANNELS
from qwen_image21_phase_local import frozen, load
from qwen_image21_phase_multi_bench import rotate, run_arms


def widths(codec):
    return {
        "ch12": 12,
        "ch32": 32,
        "ch64": 64,
        "chfull": 144 if codec == "qwen" else 128,
    }


def check_bases(bases, codec):
    """Require orthonormal prefixes in a common coordinate frame."""
    sizes = widths(codec)
    full = bases["chfull"]
    if full.shape != (sizes["chfull"], sizes["chfull"]):
        raise ValueError("Invalid full basis geometry")
    for name, width in sizes.items():
        basis = bases[name]
        if (
            basis.shape != (full.shape[0], width)
            or not np.isfinite(basis).all()
            or not np.allclose(basis.T @ basis, np.eye(width), atol=2e-6, rtol=0)
            or not np.allclose(basis, full[:, :width], atol=2e-6, rtol=0)
        ):
            raise ValueError("Invalid or mismatched projection width: " + name)


def check_metadata(metadata, initial):
    reference = metadata["ch12"]
    pre = initial["ch12"]
    pre_keys = ("seed", "epochs", "train", "val", "previous")
    if any(not pre.get(k) for k in pre_keys):
        raise ValueError("Missing pretraining budget or parent")
    keys = ("seed", "epochs", "teacher_sha256", "feature_targets_sha256")
    if any(not reference.get(k) for k in keys):
        raise ValueError("Missing supervision or budget")
    for name, info in metadata.items():
        if (
            initial[name]["method"] != "fold"
            or any(initial[name].get(k) != pre[k] for k in pre_keys)
            or info["method"] != "fold_features"
            or info["initial"] != initial[name]["sha256"]
            or any(info.get(k) != reference[k] for k in keys)
        ):
            raise ValueError("Unmatched fold supervision or budget: " + name)
    if len({info["sha256"] for info in metadata.values()}) != len(metadata):
        raise ValueError("Duplicate checkpoints")


def move_width(states, dx, dy, predictor, old, stat, method, net):
    return correct(states[method], dx, dy, predictor, old, stat, "fold_features", net)


def bench(
    root, parent, previous, carry, fold, experiment, codec, weights, worker, repeat=10
):
    start = time.perf_counter()
    predict, oldnet, stats = frozen(parent, previous, codec)
    sizes = widths(codec)
    nets, metadata, initial, bases, means, stds = {}, {}, {}, {}, {}, {}
    for name, width in sizes.items():
        run = fold if name == "ch12" else experiment / name
        cache = (carry if name == "ch12" else run) / "cache"
        net, info = load(run, codec, cache, previous, "fold_features")
        _, init = load(run / "pre", codec, cache, previous, "fold")
        if net.input_channels != width:
            raise ValueError("Network width mismatch: " + name)
        nets[name], metadata[name], initial[name] = net, info, init
        with np.load(cache / codec / "basis.npz") as data:
            bases[name] = data["basis"]
            means[name], stds[name] = data["mean"], data["std"]
        if (
            means[name].shape != (width,)
            or stds[name].shape != (width,)
            or not np.isfinite(means[name]).all()
            or not np.isfinite(stds[name]).all()
            or not (stds[name] > 0).all()
        ):
            raise ValueError("Invalid normalization: " + name)
    check_bases(bases, codec)
    check_metadata(metadata, initial)
    for name, width in sizes.items():
        if not all(
            np.allclose(values[name], values["chfull"][:width], atol=2e-6, rtol=0)
            for values in (means, stds)
        ):
            raise ValueError("Normalization prefix mismatch: " + name)

    prepare_by_method_ms = {name: [] for name in sizes}
    checked = False
    source_count = 0

    def prepare_source(src, decode):
        nonlocal checked, source_count
        if not checked:
            fresh = project_basis(kernel_for(decode, codec))
            if not np.allclose(fresh, bases["ch12"], atol=2e-6, rtol=0):
                raise ValueError("Output projection mismatch")
            checked = True
        states = {}
        for name in rotate(tuple(sizes), source_count):
            t = time.perf_counter()
            item = prepare(src, decode, bases[name])
            item.field = (item.field - mx.array(means[name])) / mx.array(stds[name])
            mx.eval(item.field)
            prepare_by_method_ms[name].append(elapsed(t))
            if states:
                ref = next(iter(states.values())).source
                if not (
                    item.source.z.tobytes() == ref.z.tobytes()
                    and np.array_equal(item.source.y, ref.y)
                    and np.array_equal(item.source.x, ref.x)
                ):
                    raise ValueError("Source support mismatch: " + name)
            states[name] = item
        source_count += 1
        return states

    arms = {name: (oldnet, stats, name, nets[name]) for name in sizes}
    report = run_arms(
        root,
        codec,
        weights,
        worker,
        repeat,
        tuple(sizes),
        arms,
        predict,
        [dict(info, method=name) for name, info in metadata.items()],
        start,
        prepare_fn=prepare_source,
        move_fn=move_width,
    )
    # Keep the legacy preparation series comparable with the 12-channel bench.
    report["prepare_ms"] = prepare_by_method_ms["ch12"]
    report["prepare_by_method_ms"] = prepare_by_method_ms
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "previous", "carry", "fold", "experiment"):
        parser.add_argument(name, type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("weights", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--repeat", type=int, default=10)
    print(json.dumps(bench(**vars(parser.parse_args())), allow_nan=False))
