"""Freeze Qwen pose predictions, then audit their decoded PNGs against held-out truth."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from qwen_image21_phase_fit import read_z
from qwen_image21_phase_student import digest
from qwen_image21_pose_replay import benchmark, protected
from qwen_image21_pose_student import checked_rows, crop, load, patch, predict

RESERVED = {"a", "b", "raw_b", "decoded_b"}


def names_checked(names):
    if (
        not names
        or len(names) != len(set(names))
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) or n in RESERVED for n in names)
    ):
        raise ValueError("Expected distinct safe arm names")


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def model_hashes(path):
    return {
        name: digest(path / name)
        for name in ("fit.json", "norm.npz", "student.safetensors")
    }


def source_path(root, row):
    return root / "z" / "qwen" / (row["source"] + "_a.f32")


def predict_run(root, run, arms, repeat):
    names_checked(list(arms))
    if repeat < 1:
        raise ValueError("A positive repeat count is required")
    rows = checked_rows(root, True)
    schedule = digest(root / "rows.json")
    models = {}
    loaded = {}
    for name, path in arms.items():
        if not path.is_absolute():
            raise ValueError("Model paths must be absolute")
        models[name] = dict(path=str(path), hashes=model_hashes(path))
        loaded[name] = load(path, "qwen")
    run.mkdir(parents=True, exist_ok=False)
    (run / "z").mkdir()
    sources = {}
    cache = {}
    with (run / "timing.jsonl").open("x") as log:
        for row in rows:
            source = row["source"]
            path = source_path(root, row)
            if source not in cache:
                sources[source] = digest(path)
                z = read_z(path, 64)
                z.flags.writeable = False
                cache[source] = z
            z = cache[source]
            record = dict(
                key=row["key"],
                source_sha256=sources[source],
                rotation=row["rotation"],
                ms={},
                sha256={},
            )
            for arm, params in loaded.items():
                result, times = benchmark(lambda: predict(z, row, *params), repeat)
                if result.shape != z.shape or result.dtype != np.float32:
                    raise ValueError("Unexpected latent layout")
                protected(z, result, row["b"])
                zero = dict(row, dx=0, dy=0, rotation=0, b=row["a"])
                if predict(z, zero, *params).tobytes() != z.tobytes():
                    raise ValueError("Zero motion changed source")
                out = run / "z" / f"{row['key']}_{arm}.f32"
                with out.open("xb") as f:
                    result.astype("<f4", copy=False).tofile(f)
                record["ms"][arm] = times
                record["sha256"][arm] = digest(out)
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
    if (
        digest(root / "rows.json") != schedule
        or any(digest(source_path(root, r)) != sources[r["source"]] for r in rows)
        or any(model_hashes(Path(m["path"])) != m["hashes"] for m in models.values())
    ):
        raise ValueError("Inputs changed during prediction")
    write_json(
        run / "manifest.json",
        dict(
            version=1,
            codec="qwen",
            root=str(root.resolve()),
            schedule_sha256=schedule,
            models=models,
            sources=sources,
            repeat=repeat,
            timing_sha256=digest(run / "timing.jsonl"),
        ),
    )


def verify(root, run):
    manifest = json.loads((run / "manifest.json").read_text())
    if (
        manifest["version"] != 1
        or manifest["codec"] != "qwen"
        or manifest["root"] != str(root.resolve())
        or manifest["schedule_sha256"] != digest(root / "rows.json")
        or manifest["timing_sha256"] != digest(run / "timing.jsonl")
    ):
        raise ValueError("Prediction manifest or schedule mismatch")
    arms = list(manifest["models"])
    names_checked(arms)
    for model in manifest["models"].values():
        if model_hashes(Path(model["path"])) != model["hashes"]:
            raise ValueError("Model changed")
    rows = checked_rows(root, True)
    records = [
        json.loads(line) for line in (run / "timing.jsonl").read_text().splitlines()
    ]
    if len(records) != len(rows):
        raise ValueError("Incomplete timing records")
    timings = {}
    for row, record in zip(rows, records):
        key = row["key"]
        source = row["source"]
        if (
            record["key"] != key
            or record["rotation"] != row["rotation"]
            or record["source_sha256"] != manifest["sources"][source]
            or digest(source_path(root, row)) != manifest["sources"][source]
            or set(record["ms"]) != set(arms)
            or set(record["sha256"]) != set(arms)
        ):
            raise ValueError("Replay input mismatch")
        for arm in arms:
            times = record["ms"][arm]
            if (
                len(times) != manifest["repeat"]
                or not np.isfinite(times).all()
                or min(times) <= 0
                or digest(run / "z" / f"{key}_{arm}.f32") != record["sha256"][arm]
            ):
                raise ValueError("Prediction or timing mismatch")
        timings[key] = record["ms"]
    return rows, arms, timings


def summary(scores, timings, arms):
    from qwen_image21_pose_report import summarize, percentiles

    cases = scores["cases"]
    out = {}
    for arm in arms:
        values = [cases[k][arm] for k in timings]
        entry = out[arm] = summarize(values)
        entry["calls_ms"] = percentiles([t for k in timings for t in timings[k][arm]])
        entry["pose_medians_ms"] = percentiles(
            [np.median(timings[k][arm]) for k in timings]
        )
        entry["twins"] = {k: v[arm] for k, v in scores["twins"].items() if arm in v}
        entry["marks_matched"] = sum(v["mark_hits"] for v in values)
        entry["combined"] = sum(v["combined"] for v in values)
    comparisons = {}
    metrics = (
        "all_marks",
        "detail_pass",
        "engraving_pass",
        "joint_pass",
        "opaque",
        "object_mae_native",
        "object_mae_raw",
        "marks_mae_native",
        "engraving_mae_native",
        "engraving_mae_raw",
        "engraving_gain",
        "hole_iou",
        "background_mae",
        "halo_mae",
        "marks_matched",
        "combined",
    )
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:
            comparisons[f"{b} - {a}"] = {k: out[b][k] - out[a][k] for k in metrics}
    return dict(arms=out, comparisons=comparisons)


def score_run(root, run, truth):
    from qwen_image21_pose_audit import run as audit

    rows, arms, timings = verify(root, run)
    if (truth / "rows.json").exists() and digest(truth / "rows.json") != digest(
        root / "rows.json"
    ):
        raise ValueError("Truth schedule differs from prediction schedule")
    for name in ("score.json", "summary.json"):
        if (run / name).exists():
            raise FileExistsError(run / name)
    # Record the exact PNG inputs consumed by the audit. Decoding is external.
    paths = {run / "png" / f"{r['source']}_a.png" for r in rows}
    paths.update(
        run / "png" / f"{r['key']}_{arm}.png" for r in rows for arm in (*arms, "b")
    )
    paths.update(truth / "oracle" / f"{r['key']}_b.png" for r in rows)
    paths.update(
        truth / "masks" / f"{r['key']}_{suffix}.png"
        for r in rows
        for suffix in ("b", "marks")
    )
    hashes = {str(p.resolve()): digest(p) for p in sorted(paths)}
    scores = audit(root, truth, run / "png", arms)
    if any(digest(Path(p)) != h for p, h in hashes.items()):
        raise ValueError("PNG inputs changed during audit")
    verify(root, run)
    result = summary(scores, timings, arms)
    result["png_inputs_sha256"] = hashes
    write_json(run / "score.json", scores)
    write_json(run / "summary.json", result)


def contrast_metrics(actual, expected):
    """Describe latent alignment only. The decoder may preserve orthogonal changes."""
    from qwen_image21_pose_report import response

    gain = response(actual, expected)
    ratio = float(np.linalg.norm(actual) / np.linalg.norm(expected))
    return dict(
        projection=gain, norm_ratio=ratio, cosine=gain / ratio if ratio else None
    )


def twin_intervention(predicted, encoded, pos, stats):
    """Post-hoc diagnostic only. Requires privileged target latents at the same pose."""
    if stats[2].size or any(z.shape != (12, 12, 64) for z in (*predicted, *encoded)):
        raise ValueError("Expected Qwen 192px latents")

    def delta(pair):
        a, b = (patch(z, pos, stats).astype(float) for z in pair)
        return a - b

    observed, reference = delta(predicted), delta(encoded)
    power = (reference**2).sum()
    if power < 1e-12 or not np.isfinite(power):
        raise ValueError("No reference contrast")
    parallel = reference * ((observed * reference).sum() / power)
    y, x = crop(pos)
    window = np.s_[y : y + 8, x : x + 8]
    a, b = predicted
    center = (a[window].astype(float) + b[window].astype(float)) * 0.5
    outputs = {}
    for name, diff in (
        ("orthogonal", observed - parallel),
        ("parallel", parallel),
        ("identical", np.zeros_like(observed)),
    ):
        left, right = a.copy(), b.copy()
        offset = diff * stats[1] * 0.5
        left[window], right[window] = center + offset, center - offset
        outputs[name] = left, right
    return outputs


def compare_twins(root, run, targets):
    """Open encoded B only after all prediction hashes have been checked."""
    rows, arms, _ = verify(root, run)
    models = json.loads((run / "manifest.json").read_text())["models"]
    if len({m["hashes"]["norm.npz"] for m in models.values()}) != 1:
        raise ValueError("Mismatched normalization")
    with np.load(
        Path(models[arms[0]]["path"]) / "norm.npz", allow_pickle=False
    ) as norm:
        stats = tuple(norm[k] for k in ("mean", "std", "affine"))
    output = {}
    for row in rows:
        if row.get("twin_of") is None:
            continue
        pair = [
            r
            for r in rows
            if r["identity"] == row["twin_of"]
            and all(r[k] == row[k] for k in ("a", "b", "rotation"))
        ]
        if len(pair) != 1:
            raise ValueError("No unique matched twin")
        left, right = pair[0]["key"], row["key"]

        def delta(folder, suffix):
            def read(key):
                return patch(
                    read_z(folder / f"{key}_{suffix}.f32", 64), row["b"], stats
                )

            return read(left) - read(right)

        expected = delta(targets, "b")
        output[left + "__" + right] = {
            arm: contrast_metrics(delta(run / "z", arm), expected) for arm in arms
        }
    if len(output) != 8:
        raise ValueError("Expected eight paired engraving changes")
    write_json(run / "latent_twins.json", output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pred = sub.add_parser("predict")
    pred.add_argument("root", type=Path)
    pred.add_argument("run", type=Path)
    pred.add_argument("--arm", action="append", required=True)
    pred.add_argument("--repeat", type=int, default=11)
    score = sub.add_parser("score")
    for name in ("root", "run", "truth"):
        score.add_argument(name, type=Path)
    twins = sub.add_parser("twins")
    for name in ("root", "run", "targets"):
        twins.add_argument(name, type=Path)
    args = p.parse_args()
    if args.command == "predict":
        pairs = [a.split("=", 1) for a in args.arm]
        if any(len(pair) != 2 for pair in pairs):
            p.error("Expected --arm name=/absolute/model/path")
        names_checked([n for n, _ in pairs])
        predict_run(args.root, args.run, {n: Path(v) for n, v in pairs}, args.repeat)
    elif args.command == "twins":
        compare_twins(args.root, args.run, args.targets)
    else:
        score_run(args.root, args.run, args.truth)


if __name__ == "__main__":
    main()
