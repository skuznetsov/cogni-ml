"""Replay the frozen real Qwen attention-21 positive control from graph-v58."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from scene_pivot_layers import profile, projected_response, response, swap_metrics
from scene_pivot_trace import (
    PAIRS,
    SIGMA,
    SIGNS,
    SUPPORTS,
    activations,
    digest,
    fields,
    name,
    read,
    save,
    transplant,
)

KIND = "qwen"
LAYER = 21
SLOT = 4 * LAYER + 1


def score(base, previous, archive):
    """Reproduce the immediate readout using the archived projected velocities."""
    q = archive / KIND
    hashes = read(previous / KIND / "fields.json")
    profiles = read(q / "profiles.json")
    swaps = read(q / "swaps.json")
    if profiles["sites"]["attn"] != LAYER or swaps["sites"] != profiles["sites"]:
        raise ValueError("Unexpected selected site")
    expected = swaps["arms"]["real"]["attn"]
    slot = 2 * LAYER + 1
    before, after = [], []
    for j, i in enumerate(PAIRS):
        _, _, _, templates, _, mask, _ = fields(base, previous / KIND, KIND, i, hashes)
        a, b = [], []
        for side, view in enumerate(SUPPORTS):
            original = projected_response(q / "trace", KIND, "real", i, view, mask)
            patched = projected_response(
                q / "patch", KIND, "real", i, view, mask, "attn-"
            )
            if not np.array_equal(original[:slot], patched[:slot]):
                raise ValueError("Changed upstream projection")
            norm = np.linalg.norm(response(q / "trace", KIND, "real", i, view)[mask])
            a.append(profile(original, templates, mask)[0][slot])
            b.append(profile(patched, templates, mask, norm)[0][slot])
            np.testing.assert_allclose(
                a[-1],
                profiles["arms"]["real"][j]["views"][side]["gaps"][slot],
                atol=1e-10,
                rtol=0,
            )
            np.testing.assert_allclose(
                b[-1],
                expected["trajectories"][j][side][slot],
                atol=1e-10,
                rtol=0,
            )
        before.append(a)
        after.append(b)
    metrics = swap_metrics(before, after)
    if metrics["correct_shift"] != 16 or metrics["both_correct_shift"] != 8:
        raise ValueError(f"Positive control failed: {metrics}")
    return metrics


def run(base, previous, archive, out, runner):
    q = archive / KIND
    trace, patch = q / "trace", q / "patch"
    trace_hashes = read(trace / "hashes.json")
    patch_hashes = read(patch / "hashes.json")
    trace_jobs = {j["id"]: j for j in read(trace / "jobs.json")}
    patch_jobs = {j["id"]: j for j in read(patch / "jobs.json")}
    metrics = score(base, previous, archive)
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    # Raw traces are large; retain their verified hashes and discard only our scratch.
    with tempfile.TemporaryDirectory(prefix="native-", dir=out) as tmp:
        root = Path(tmp)
        raw, moved = root / "trace", root / "patch"
        for folder in (raw, moved):
            folder.mkdir()
            (folder / "cond").symlink_to((base / KIND / "cond").resolve(strict=True))

        def invoke(folder, jobs):
            manifest = folder / "jobs.json"
            save(manifest, jobs)
            subprocess.run([runner, "run", manifest, folder], check=True)

        def job(folder, stem, sample, **kw):
            (folder / (stem + ".sample")).symlink_to(sample.resolve(strict=True))
            return dict(
                id=stem,
                sigma=float(SIGMA),
                input=str(sample),
                output=str(folder / (stem + ".clean")),
                **kw,
            )

        originals, patches = [], []
        for i in PAIRS:
            for view in SUPPORTS:
                for sign in SIGNS:
                    stem = name("real", i, view, sign)
                    item = trace_jobs[stem]
                    sample = trace / (stem + ".sample")
                    if digest(sample) != trace_hashes[stem]["input"]:
                        raise ValueError(f"Changed sample {stem}")
                    rows = item["rows"]
                    originals.append(
                        job(
                            raw,
                            stem,
                            sample,
                            rows=rows,
                            trace=str(raw / (stem + ".trace")),
                        )
                    )
        first = originals[0]
        invoke(raw, [job(raw, "warmup", Path(first["input"])), *originals])
        for item in originals:
            stem = item["id"]
            stamps = {k: digest(Path(item[k])) for k in ("input", "output", "trace")}
            if stamps != trace_hashes[stem]:
                raise ValueError(f"Original replay changed: {stem}")
            report[stem] = stamps

        for i in PAIRS:
            for view, other in zip(SUPPORTS, reversed(SUPPORTS)):
                for sign in SIGNS:
                    stem = name("real", i, view, sign)
                    key = "attn-" + stem
                    rows = trace_jobs[stem]["rows"]
                    donor_stem = name("real", i, other, sign)
                    if (
                        rows != trace_jobs[donor_stem]["rows"]
                        or rows != patch_jobs[key]["rows"]
                    ):
                        raise ValueError(f"Unmatched rows: {stem}")
                    if (patch_jobs[key]["layer"], patch_jobs[key]["branch"]) != (
                        LAYER,
                        "attn",
                    ):
                        raise ValueError("Unexpected patch site")

                    def branches(side):
                        return np.stack(
                            [
                                activations(
                                    raw / (name("real", i, side, s) + ".trace"),
                                    KIND,
                                    rows,
                                )[SLOT]
                                for s in SIGNS
                            ]
                        )

                    index = SIGNS.index(sign)
                    data = transplant(branches(view), branches(other))[index]
                    dest = moved / (key + ".patch")
                    data.tofile(dest)
                    if digest(dest) != patch_hashes[key]["patch"] or digest(
                        patch / (key + ".patch")
                    ) != digest(dest):
                        raise ValueError(f"Frozen patch mismatch: {key}")
                    sample = trace / (stem + ".sample")
                    patches.append(
                        job(
                            moved,
                            key,
                            sample,
                            rows=rows,
                            branch="attn",
                            layer=LAYER,
                            patch=str(dest),
                            trace=str(moved / (key + ".trace")),
                        )
                    )
        invoke(moved, [job(moved, "warmup", Path(first["input"])), *patches])
        for item in patches:
            key = item["id"]
            stamps = {
                k: digest(Path(item[k])) for k in ("input", "output", "trace", "patch")
            }
            if stamps != patch_hashes[key]:
                raise ValueError(f"Patched replay changed: {key}")
            report[key] = stamps
    save(
        out / "verified.json",
        dict(layer=LAYER, original=32, patched=32, metrics=metrics, hashes=report),
    )
    print(json.dumps(metrics, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "previous", "archive", "out", "runner"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    run(
        *(
            getattr(a, k).resolve()
            for k in ("base", "previous", "archive", "out", "runner")
        )
    )


if __name__ == "__main__":
    main()
