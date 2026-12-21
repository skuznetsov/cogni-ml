"""Replay single-click Vision prefixes against full captures, then time cache hits."""

import argparse
import filecmp
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import tempfile


def stats(samples):
    if not all(math.isfinite(v) and v > 0 for v in samples):
        raise ValueError("invalid timing")
    return dict(count=len(samples), min_ms=min(samples), median_ms=median(samples))


def check_readout(clicks, arms, predictions):
    errors = []
    for click, arm, pred in zip(clicks, arms, predictions, strict=True):
        if any(item[k] != click[k] for item in (arm, pred) for k in ("id", "palm")):
            raise ValueError("inconsistent click order")
        for joint in ("elbow", "shoulder"):
            for ref, got in zip(arm["image"][joint], pred[joint], strict=True):
                if not math.isclose(ref, got, abs_tol=1e-6, rel_tol=0):
                    raise ValueError(f"prediction mismatch at {click} {joint}")
                errors.append(abs(ref - got))
    return max(errors)


def run(args):
    fit, out = args.fit, args.output
    out.mkdir(parents=True, exist_ok=False)
    clicks = json.loads((fit / "clicks.json").read_text())
    poses = {r["id"]: r["pose"] for r in json.loads((fit / "palms.json").read_text())}
    layers = json.loads((fit / "results.json").read_text())["layers"]
    blocks = sorted(map(int, layers))
    if len(clicks) != 47 or len(poses) != 31:
        raise ValueError("expected 47 clicks on 31 frames")
    # One request per palm, including a fresh encode for the second arm.
    warm = 4
    sequence = clicks[:warm] + clicks
    requests = [
        dict(id=f"p{i}", pose=poses[c["id"]], palms=[c["palm"]])
        for i, c in enumerate(sequence)
    ]
    manifest = out / "requests.json"
    manifest.write_text(json.dumps(requests))
    summary, expected = {}, {}
    timings = {b: [] for b in blocks}
    weights = {b: fit / f"readout-{b}.json" for b in blocks}
    for b in blocks:
        cmd = [args.click, weights[b], args.taps, fit / "clicks.json"]
        predictions = json.loads(subprocess.check_output(cmd))
        error = check_readout(clicks, layers[str(b)]["arms"], predictions)
        expected[b] = [
            {k: v for k, v in row.items() if k != "id"} for row in predictions
        ]
        cached = json.loads(subprocess.check_output(cmd + ["--benchmark", "20"]))
        if not cached["outputs_verified"] or cached["count"] != 20 * len(clicks):
            raise ValueError("unverified cached results")
        summary[b] = dict(cached=cached, max_coordinate_error_px=error)

    mid = len(blocks) // 2
    rotated = blocks[mid:] + blocks[:mid]
    orders = [blocks, blocks[::-1], rotated, rotated[::-1]]
    for series, order in enumerate(orders):
        for b in order:
            log = out / f"run-{series}-block-{b}.jsonl"
            with tempfile.TemporaryDirectory(dir=out) as dest:
                with log.open("w") as stream:
                    subprocess.run(
                        [
                            args.vision,
                            args.model,
                            manifest,
                            dest,
                            "--stop-at",
                            str(b),
                            "--readout",
                            weights[b],
                        ],
                        stdout=stream,
                        check=True,
                    )
                rows = [json.loads(s) for s in log.read_text().splitlines()][1:]
                reference = expected[b][:warm] + expected[b]
                for request, click, row, pred in zip(
                    requests, sequence, rows, reference, strict=True
                ):
                    if row["id"] != request["id"] or row["predictions"] != [pred]:
                        raise ValueError(f"cache mismatch in {log} at {request['id']}")
                    suffix = f".layer{b}.f32"
                    if not filecmp.cmp(
                        Path(dest) / (row["id"] + suffix),
                        args.taps / (click["id"] + suffix),
                        shallow=False,
                    ):
                        raise ValueError(f"tap mismatch in {log} at {request['id']}")
            timings[b].extend(rows[warm:])
            print(f"series {series + 1} block {b} verified", flush=True)
    for b, rows in timings.items():
        summary[b]["frame"] = stats(
            [r["png_ms"] + r["encode_ms"] + r["readout_ms"] for r in rows]
        )
        summary[b]["gpu"] = stats([r["gpu_ms"] for r in rows])
    report = dict(orders=orders, warmup_per_run=warm, blocks=summary)
    (out / "timings.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vision", "click", "model", "fit", "taps", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
