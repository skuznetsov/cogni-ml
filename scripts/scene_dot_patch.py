"""Intervene on the earlier fabric sites with calibration-only mean directions."""

import argparse
from pathlib import Path

import numpy as np

from scene_dot_probe import FACTORS, SITES, SOURCE, key
from scene_dot_transfer import projection, relative_gain, toggle
from scene_fabric_probe import changed, field
from scene_pivot_trace import activations, digest, forward, job, read, save


def run(root, kind, base):
    folder = root / kind
    ref, work = folder / "trace", folder / "patch"
    codes = np.load(folder / "attention.npz")
    info = read(root / "design.json")
    stamps = read(ref / "hashes.json")
    work.mkdir()
    jobs, checks = [], []
    if kind == "qwen":
        jobs.append(job(work, "warmup", ref / "original.sample"))
    rng = np.random.default_rng(43132)
    for layout in (2, 3):
        source = key(layout, SOURCE)
        rows = info["rows"][str(layout)]
        for ext, label in (("sample", "input"), ("trace", "trace")):
            if digest(ref / f"{source}.{ext}") != stamps[source][label]:
                raise ValueError("Stale source")
        before = activations(ref / (source + ".trace"), kind, rows)
        for site in SITES[kind]:
            slot = 4 * site + 1
            own = before[slot]

            def add(label, value):
                stem = f"{source}-{site}-{label}"
                path = work / (stem + ".patch")
                value.astype("<f4").tofile(path)
                params = dict(rows=rows, layer=site, branch="attn", patch=str(path))
                if label != "self":
                    params["trace"] = str(work / (stem + ".trace"))
                jobs.append(job(work, stem, ref / (source + ".sample"), **params))
                checks.append((source, rows, stem, slot, label))

            add("self", own)
            for i, attr in enumerate(FACTORS):
                if site != SITES[kind][0 if i < 2 else -1]:
                    continue
                delta = codes[f"attn{site}_mean_axes"][i] * (1 - 2 * SOURCE[i])
                add(attr, changed(own, delta))
                add(attr + "-shuffle", changed(own, rng.permutation(delta)))
    forward(base, work, kind, root / (kind + "-probe"), jobs, ideogram_noise_fraction=True)
    results = {}
    for source, rows, stem, slot, label in checks:
        path = work / (stem + ".clean")
        if label == "self":
            if digest(path) != stamps[source]["output"]:
                raise ValueError("Self-patch differs from unmodified prediction")
            continue
        before = activations(ref / (source + ".trace"), kind, rows)
        after = activations(work / (stem + ".trace"), kind, rows)
        if (
            before[:slot].tobytes() != after[:slot].tobytes()
            or after[slot].tobytes() != (work / (stem + ".patch")).read_bytes()
            or np.array_equal(before[slot + 1], after[slot + 1])
        ):
            raise ValueError(f"Patch audit failed at {stem}")

        def clean(n):
            p = ref / (n + ".clean")
            if digest(p) != stamps[n]["output"]:
                raise ValueError("Stale prediction")
            return field(p).astype(float)

        baseline = clean(source)
        refs = [(clean(key(int(source[1]), toggle(SOURCE, j))) - baseline)[rows] for j in range(4)]
        shift = field(path) - baseline
        attr = label.split("-")[0]
        i = FACTORS.index(attr)
        coeff = projection(refs, shift[rows])
        score = dict(
            site=slot // 4,
            gain=relative_gain(shift[rows], np.zeros_like(shift[rows]), refs[i]),
            projections=coeff.tolist(),
            target=float(coeff[i]),
            outside_energy=float(1 - (np.linalg.norm(shift[rows]) / np.linalg.norm(shift)) ** 2),
        )
        results.setdefault(source, {}).setdefault(attr, {})[
            "shuffle" if "-" in label else "mean"
        ] = score
        print(kind, stem, "gain", round(score["gain"], 5), "joint", np.round(coeff, 4))
    save(
        work / "checks.json",
        dict(axes=digest(folder / "attention.npz"), verified=[c[2] for c in checks]),
    )
    save(folder / "patch.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    cli.add_argument("base", type=Path)
    args = cli.parse_args()
    run(args.root.resolve(), args.kind, args.base.resolve())
