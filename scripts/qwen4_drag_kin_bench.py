"""Interleave old and new batch-one CPU readouts, with a fixed warm vision prefix."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from qwen4_drag_field import drag_field
from qwen4_drag_graph_eval import checkpoint, dataset
from qwen4_drag_kin import BoundDrag
from qwen4_drag_kin_eval import load_model
from qwen4_drag_train import compact, relative, load_tap, stats
from qwen4_drag_transfer import transfer_cases


def benchmark(models, rows, d, paths, basis, reference):
    phases = ("projection", "encode", "fresh_head", "click", "drag")
    record = {name: {k: [] for k in phases} for name in models}
    for i in range(-4, len(rows)):
        raw = load_tap(paths[i])
        order = list(models)
        order = order[i % len(order) :] + order[: i % len(order)]
        for name in order:
            net = models[name]
            typed = name in ("typed", "self")
            start = perf_counter_ns()
            x = relative(raw) if name == "previous_relative" else compact(raw, basis)
            if typed:
                x = np.concatenate((x, relative(raw)))
            f = torch.from_numpy(x[None])
            t0 = perf_counter_ns()
            cache = net.encode(f)
            t1 = perf_counter_ns()
            if i >= 0:
                record[name]["projection"].append((t0 - start) / 1e6)
                record[name]["encode"].append((t1 - t0) / 1e6)
            for j in range(4):
                p = torch.from_numpy(d["point"][i, j])[None]
                v = d["drag"][i, j]
                delta = torch.from_numpy(v)[None, None]
                begin = perf_counter_ns()
                if typed:
                    drag = BoundDrag(
                        net.click(cache, p, "self" if name == "self" else "graph"), p
                    )
                    field = drag.move(v)
                    first = perf_counter_ns()
                    update = drag.move(v)
                    last = perf_counter_ns()
                else:
                    coeff, _ = net.click(cache, p)
                    value = drag_field(coeff, delta)
                    first = perf_counter_ns()
                    second = drag_field(coeff, delta)
                    last = perf_counter_ns()
                    field = value[0, 0].permute(1, 2, 0).numpy()
                    update = second[0, 0].permute(1, 2, 0).numpy()
                if not np.array_equal(field, update):
                    raise ValueError("cached response diverged")
                # Batch size changes vector reduction order in CPU convolutions.
                np.testing.assert_allclose(
                    field, reference[name][i, j], atol=0.02, rtol=0.0005
                )
                if i >= 0:
                    record[name]["click"].append((first - begin) / 1e6)
                    record[name]["drag"].append((last - first) / 1e6)
                    if j == 0:
                        record[name]["fresh_head"].append(
                            (first - begin + t1 - start) / 1e6
                        )
    cat = np.repeat([row["category"] for row in rows], 4)
    summary = {}
    for name, measurements in record.items():
        summary[name] = {phase: stats(values) for phase, values in measurements.items()}
        summary[name]["categories"] = {
            c: {
                p: stats(np.array(measurements[p])[cat == c]) for p in ("click", "drag")
            }
            for c in np.unique(cat)
        }
    return summary


@torch.inference_mode()
def main(base, previous, transfer, root):
    torch.set_num_threads(1)
    models = {
        name: checkpoint(base, previous, ck)[0]
        for name, ck in (("previous", "graph"), ("previous_relative", "rel_graph"))
    }
    models["self"] = load_model(base, root, "self")[0]
    models["typed"] = load_model(base, root, "graph")[0]
    basis = np.load(base / "basis.npy")
    report = {}
    for split in ("mechanisms", "transfer"):
        rows, d, _ = dataset(base, previous, transfer, split)
        if split == "mechanisms":
            paths = [previous / "taps" / (r["id"] + ".layer5.f32") for r in rows]
        else:
            cases = list(transfer_cases(transfer))
            if [c["id"] for c in cases] != [r["id"] for r in rows]:
                raise ValueError("inconsistent transfer order")
            paths = [c["tap_path"] for c in cases]
        with np.load(root / (split + ".npz")) as z:
            reference = {
                "typed": z["pred"],
                "self": z["ablated"],
                "previous": z["baseline"],
                "previous_relative": z["previous_relative"],
            }
        report[split] = benchmark(models, rows, d, paths, basis, reference)
        print(
            split,
            {name: (m["click"], m["drag"]) for name, m in report[split].items()},
            flush=True,
        )
    logs = [json.loads(s) for s in (root / "vision.jsonl").read_text().splitlines()]
    warm = logs[5:]
    report["train_prefix"] = dict(
        load_ms=logs[0]["load_ms"],
        png_and_vision=stats([v["png_ms"] + v["encode_ms"] for v in warm]),
    )
    (root / "timing.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "previous", "transfer", "root"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
