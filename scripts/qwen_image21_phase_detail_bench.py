"""Compare matched regional continuation objectives on identical native moves."""

import argparse
import json
import math
from pathlib import Path
import re
import time

from qwen_image21_phase_fit import CHANNELS, load_predictor
from qwen_image21_phase_multi import load_multi
from qwen_image21_phase_multi_bench import run_arms


def methods_for(codec):
    if codec not in CHANNELS:
        raise ValueError("Unknown codec")
    return ("regional", "continued", "spectral") + (
        ("guided",) if codec == "qwen" else ()
    )


def metadata_for(paths, codec):
    """Check matched training provenance before loading any model."""
    methods = methods_for(codec)
    metadata = [
        json.loads((paths[method] / codec / "fit.json").read_text())
        for method in methods
    ]
    for method, info in zip(methods, metadata, strict=True):
        if info.get("method") != method or info.get("codec") != codec:
            raise ValueError("Expected matching method and codec metadata")
        if not isinstance(info.get("sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", info["sha256"]
        ):
            raise ValueError("Invalid checkpoint digest")
    if len({info["sha256"] for info in metadata}) != len(metadata):
        raise ValueError("Expected distinct checkpoints")

    new = metadata[1:]
    fields = (
        "object",
        "contour",
        "background",
        "global",
        "amplitude",
        "phase",
        "latent",
    )
    for info in new:
        before = info.get("before")
        if (
            not isinstance(before, dict)
            or set(before) != set(fields)
            or any(
                type(before[k]) not in (float, int) or not math.isfinite(before[k])
                for k in fields
            )
            or info.get("initial") != metadata[0]["sha256"]
            or type(info.get("seed")) is not int
            or type(info.get("epochs")) is not int
            or info["epochs"] < 1
            or not isinstance(info.get("teacher_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", info["teacher_sha256"])
        ):
            raise ValueError("Invalid matched training metadata")
    first = new[0]
    for info in new[1:]:
        if any(info[k] != first[k] for k in ("seed", "epochs")) or any(
            info["before"][k] != first["before"][k] for k in fields[:-1]
        ):
            raise ValueError("Expected matched training conditions")
    if (
        new[1]["before"]["latent"] != first["before"]["latent"]
        or new[1]["teacher_sha256"] != first["teacher_sha256"]
    ):
        raise ValueError("Expected matched continued and spectral teachers")
    if len(new) == 3 and (
        new[2]["teacher_sha256"] == first["teacher_sha256"]
        or new[2]["before"]["latent"] == first["before"]["latent"]
    ):
        raise ValueError("Expected distinct guided teacher")
    return metadata


def bench(root, parent, regional, run, codec, weights, worker, repeat):
    start = time.perf_counter()
    methods = methods_for(codec)
    paths = {method: run / method for method in methods[1:]}
    paths["regional"] = regional
    metadata = metadata_for(paths, codec)
    predict = load_predictor(parent, codec)
    arms = {method: load_multi(parent, paths[method], codec) for method in methods}
    return run_arms(
        root, codec, weights, worker, repeat, methods, arms, predict, metadata, start
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "regional", "run"):
        parser.add_argument(name, type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("weights", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    print(
        json.dumps(
            bench(
                args.root,
                args.parent,
                args.regional,
                args.run,
                args.codec,
                args.weights,
                args.worker,
                args.repeat,
            ),
            allow_nan=False,
        )
    )
