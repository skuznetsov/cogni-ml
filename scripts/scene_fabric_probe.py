"""Factorial probe of native image denoisers. No generation prompt is consumed."""

import argparse
import itertools
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scene_pivot_layers import project
from scene_pivot_trace import LAYERS, SIGMA, activations, digest, forward, job, read, save

FACTORS = ("color", "print")
TRAIN = (0, 1)
TEST = 2
PALETTE = tuple(itertools.product(range(2), repeat=2))
NROWS = 48


def key(layout, c, p):
    return f"l{layout}-c{c}-p{p}"


def donor(bits, i):
    return tuple(v ^ int(i == j) for j, v in enumerate(bits))


def field(path):
    x = np.fromfile(path, "<f4").reshape(1024, -1)
    if x.shape[1] not in (64, 128) or not np.isfinite(x).all():
        raise ValueError("Invalid packed latent")
    return x


def choose_rows(mask, count=NROWS):
    if mask.shape != (512, 512) or mask.dtype != np.bool_:
        raise ValueError("Expected 512x512 binary mask")
    coverage = mask.reshape(32, 16, 32, 16).mean((1, 3)).ravel()
    valid = np.flatnonzero(coverage >= 0.98)
    if len(valid) < count:
        raise ValueError("Insufficient interior tokens")
    return valid[np.linspace(0, len(valid) - 1, count, dtype=int)].tolist()


def fixtures(root, source, mask_path):
    from scene_fabric_controls import render

    out = root / "stimuli"
    out.mkdir(parents=True)
    mask = np.array(Image.open(mask_path).convert("L")) == 255
    rows = choose_rows(mask)
    with Image.open(source) as frame:
        if frame.size != (512, 512):
            raise ValueError("Expected 512px square frame")
        frame.convert("RGB").save(out / "photo.png")
    for layout in (*TRAIN, TEST):
        for c, p in PALETTE:
            pixel = render(mask, layout, c, p)
            if not p:
                dots = pixel
            elif not np.array_equal(
                np.sort(dots[mask].view("V3"), axis=0), np.sort(pixel[mask].view("V3"), axis=0)
            ):
                raise ValueError("Color histogram leakage")
            if not c and not p:
                backdrop = pixel[~mask]
            elif not np.array_equal(backdrop, pixel[~mask]):
                raise ValueError("Background leakage")
            Image.fromarray(pixel).save(out / (key(layout, c, p) + ".png"))
    save(
        root / "stimuli.json",
        dict(
            rows=rows,
            source=digest(source),
            mask=digest(mask_path),
            hashes={p.stem: digest(p) for p in sorted(out.glob("*.png"))},
        ),
    )


def trace(root, kind, base, runner, lens):
    info = read(root / "stimuli.json")
    rows = info["rows"]
    enc = root / kind / "encode"
    enc.mkdir(parents=True)
    work = enc.parent / "trace"
    work.mkdir()
    jobs = []
    for name, stamp in info["hashes"].items():
        path = root / "stimuli" / (name + ".png")
        if digest(path) != stamp:
            raise ValueError("Input changed")
        jobs.append(dict(id=name, image=str(path), output=str(enc / (name + ".f32"))))
    manifest = enc / "jobs.json"
    save(manifest, jobs)
    subprocess.run(
        (
            [runner, "encode", manifest, enc]
            if kind == "qwen"
            else [runner, "encode-batch", os.environ["IDEO"], manifest]
        ),
        check=True,
    )
    save(enc / "hashes.json", {j["id"]: digest(Path(j["output"])) for j in jobs})
    runs = []
    names = list(info["hashes"])
    for name in names:
        z = field(enc / (name + ".f32"))
        layout = 3 if name == "photo" else int(name[1])
        noise = np.random.default_rng(73177 + layout).standard_normal(z.shape, dtype=np.float32)
        x = (1 - SIGMA) * z + SIGMA * noise
        if kind == "qwen" and not runs:
            runs.append(job(work, "warmup", x))
        runs.append(job(work, name, x, trace=str(work / (name + ".trace")), rows=rows))
    runs.append(job(work, "replay", work / "photo.sample"))
    forward(base, work, kind, runner, runs, ideogram_noise_fraction=True)
    if digest(work / "photo.clean") != digest(work / "replay.clean"):
        raise ValueError("Traced and untraced outputs differ")
    project(
        work,
        kind,
        lens,
        expected_ids=names,
        ideogram_time=np.float32(1) - SIGMA if kind == "ideo" else None,
    )


def contrasts(arr):
    """Rows are ordered red dots, red stripes, blue dots, blue stripes."""
    a, b, c, d = np.asarray(arr, dtype=np.float64)
    return np.stack([((c - a) + (d - b)) / 2, ((b - a) + (d - c)) / 2])


def coordinates(axes, changes):
    """Joint signed coordinates in the native units of two non-orthogonal contrasts."""
    a = np.asarray(axes, dtype=np.float64).reshape(2, -1)
    x = np.asarray(changes, dtype=np.float64).reshape(-1, a.shape[1])
    gram = a @ a.T
    if not np.isfinite(gram).all() or np.linalg.cond(gram) > 1e6:
        raise ValueError("Ill-conditioned directions")
    return np.linalg.solve(gram, a @ x.T).T


def site(index):
    return dict(branch=("attn", "ffn")[index % 2], layer=int(index // 2))


def clean_prediction(kind, sample, velocity):
    if kind == "ideo":
        return sample + SIGMA * velocity
    if kind == "qwen":
        return sample - SIGMA * velocity
    raise ValueError("Unknown flow convention")


def reconstruction(root, kind):
    folder = root / kind
    errors = {}
    for n in read(root / "stimuli.json")["hashes"]:
        z = field(folder / "encode" / (n + ".f32")).astype(float)

        def rmse(suffix):
            return float(np.sqrt(np.mean((field(folder / "trace" / (n + suffix)) - z) ** 2)))

        errors[n] = {"noisy": rmse(".sample"), "predicted": rmse(".clean")}
    save(folder / "reconstruction.json", errors)
    if any(case["predicted"] >= case["noisy"] for case in errors.values()):
        raise ValueError(
            "Clean prediction did not improve every input. Check the flow clock and sign."
        )


def profile(root, kind):
    reconstruction(root, kind)
    work = root / kind / "trace"
    enc = work.parent / "encode"
    rows = read(root / "stimuli.json")["rows"]
    increments, errors = [], []
    for layout in TRAIN:
        names = [key(layout, *bits) for bits in PALETTE]
        axes = contrasts([field(enc / (n + ".f32"))[rows] for n in names])
        predictions = []
        for name in names:
            x = field(work / (name + ".sample"))[rows]
            v = np.fromfile(work / (name + ".velocity"), "<f4").reshape(
                1 + LAYERS[kind] * 2, *x.shape
            )
            pred = clean_prediction(kind, x[None], v)
            errors.append(float(np.max(abs(pred[-1] - field(work / (name + ".clean"))[rows]))))
            predictions.append(pred)
        effects = contrasts(predictions)
        increments.append(
            [np.diff(coordinates(axes, effect)[:, i]) for i, effect in enumerate(effects)]
        )
    if max(errors) > 0.001:
        raise ValueError(f"Head lens mismatch: {max(errors)}")
    scores = np.mean(increments, 0)
    sites = {}
    for i, factor in enumerate(FACTORS):
        index = int(scores[i].argmax())
        if not scores[i, index] > 0:
            raise ValueError("No positive site")
        sites[factor] = dict(**site(index), index=index, gain=float(scores[i, index]))
    save(
        work.parent / "selection.json",
        dict(sites=sites, increments=scores.tolist(), head_max_abs=max(errors), train=list(TRAIN)),
    )
    print(kind, sites, "maximum frozen head error", max(errors), flush=True)


def readout(ref, kind, rows, slot):
    """Fit two linear coordinates on pooled branches of the two training layouts."""

    def pooled(name):
        a = activations(ref / (name + ".trace"), kind, rows)
        return np.asarray(a[slot], dtype=float).mean(0)

    train = np.mean([[pooled(key(layout, *b)) for b in PALETTE] for layout in TRAIN], axis=0)
    axes = contrasts(train)
    names = [key(TEST, *bits) for bits in PALETTE] + ["photo"]
    predictions = coordinates(axes, [pooled(n) - train.mean(0) for n in names])
    return axes, dict(zip(names, predictions.tolist()))


def changed(own, delta):
    """Bound FP32 rounding for a channel-permutation control or broadcast shift."""
    patched = (own.astype(float) + delta).astype("<f4")
    norm = np.linalg.norm(np.broadcast_to(delta, own.shape).astype(float))
    delivered = np.linalg.norm(patched.astype(float) - own)
    if not norm > 0 or not abs(delivered / norm - 1) < 1e-5:
        raise ValueError("Intervention norm mismatch")
    return patched


def patch(root, kind, base, runner):
    folder = root / kind
    work, ref = folder / "patch", folder / "trace"
    work.mkdir()
    sites = read(folder / "selection.json")["sites"]
    rows = read(root / "stimuli.json")["rows"]
    cache = read(ref / "hashes.json")
    for name, stamps in cache.items():
        for label, suffix in (("input", "sample"), ("output", "clean"), ("trace", "trace")):
            if label in stamps and digest(ref / (name + "." + suffix)) != stamps[label]:
                raise ValueError(f"Changed {name} {label}")
    jobs, audits, readouts = [], [], {}
    if kind == "qwen":
        jobs.append(job(work, "warmup", ref / "photo.sample"))
    rng = np.random.default_rng(42001)
    for i, factor in enumerate(FACTORS):
        index = sites[factor]["index"]
        slot = 2 * index + 1
        axes, readouts[factor] = readout(ref, kind, rows, slot)
        # The review stage archives the origin and checks these pooled directions.
        np.save(folder / (factor + "-axes.npy"), axes)
        print(factor, "readout", readouts[factor], flush=True)

        def branch(name):
            return activations(ref / (name + ".trace"), kind, rows)[slot]

        def add(tag, source, values, check=True):
            stem = f"{factor}-{tag}-{source}"
            path = work / (stem + ".patch")
            np.asarray(values, dtype="<f4").tofile(path)
            knobs = dict(rows=rows, patch=str(path), **site(index))
            if check:
                knobs["trace"] = str(work / (stem + ".trace"))
            jobs.append(job(work, stem, ref / (source + ".sample"), **knobs))
            audits.append((stem, source, slot, check))

        add("self", "photo", branch("photo"), False)
        for bits in PALETTE:
            source = key(TEST, *bits)
            own = branch(source)
            other = branch(key(TEST, *donor(bits, i)))
            delta = other.astype(float) - own
            add("swap", source, other)
            add("shuffled", source, changed(own, delta[:, rng.permutation(delta.shape[1])]), False)
        own = branch("photo")
        for tag, delta in [("mean", axes[i]), ("random", rng.permutation(axes[i]))]:
            add(tag, "photo", changed(own, delta))
    save(folder / "readouts.json", readouts)
    forward(base, work, kind, runner, jobs, ideogram_noise_fraction=True)
    for stem, source, slot, check in audits:
        out = work / (stem + ".clean")
        if "-self-" in stem and digest(out) != cache[source]["output"]:
            raise ValueError("Self-patch is not bit exact")
        if check:
            before = activations(ref / (source + ".trace"), kind, rows)
            after = activations(work / (stem + ".trace"), kind, rows)
            if (
                before[:slot].tobytes() != after[:slot].tobytes()
                or after[slot].tobytes() != (work / (stem + ".patch")).read_bytes()
                or np.array_equal(before[slot + 1], after[slot + 1])
            ):
                raise ValueError(f"Patch verification failed at {stem}")
    save(
        work / "checks.json",
        dict(sites=sites, swaps=audits, selection=digest(folder / "selection.json")),
    )


def score(root, kind):
    folder = root / kind
    ref, work = folder / "trace", folder / "patch"
    rows = read(root / "stimuli.json")["rows"]
    if read(work / "checks.json")["selection"] != digest(folder / "selection.json"):
        raise ValueError("Stale patch audit")
    for directory in (ref, work):
        for name, stamps in read(directory / "hashes.json").items():
            if digest(directory / (name + ".clean")) != stamps["output"]:
                raise ValueError("Changed model prediction")

    def clean(bits):
        return field(ref / (key(TEST, *bits) + ".clean")).astype(float)

    readers = read(folder / "readouts.json")
    results = {}
    for i, factor in enumerate(FACTORS):
        outcomes = []
        for bits in PALETTE:
            name = key(TEST, *bits)
            original = clean(bits)
            axes = np.stack([(clean(donor(bits, f)) - original)[rows] for f in (0, 1)])
            case = dict(source=name, target=key(TEST, *donor(bits, i)))
            for tag in ("swap", "shuffled"):
                delta = field(work / f"{factor}-{tag}-{name}.clean") - original
                change = delta[rows]
                coefs = coordinates(axes, change)[0]
                total = np.linalg.norm(delta)
                case[tag] = dict(
                    target=float(coefs[i]),
                    cross=float(coefs[1 - i]),
                    outside_energy=float(1 - (np.linalg.norm(change) / total) ** 2),
                )
            outcomes.append(case)
        reader = readers[factor]
        correct = sum((reader[key(TEST, *b)][i] > 0) == bool(b[i]) for b in PALETTE)
        summary = dict(
            correct=correct,
            photo=reader["photo"][i],
            toward=sum(x["swap"]["target"] > 0 for x in outcomes),
            above_shuffle=sum(x["swap"]["target"] > x["shuffled"]["target"] for x in outcomes),
            selective=sum(x["swap"]["target"] > abs(x["swap"]["cross"]) for x in outcomes),
            mean_target=float(np.mean([x["swap"]["target"] for x in outcomes])),
            mean_abs_cross=float(np.mean([abs(x["swap"]["cross"]) for x in outcomes])),
            mean_shuffle=float(np.mean([x["shuffled"]["target"] for x in outcomes])),
        )
        print(kind, factor, summary, flush=True)
        results[factor] = dict(details=outcomes, summary=summary)
    save(folder / "effects.json", results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fixtures", "trace", "profile", "patch", "score"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--mask", type=Path)
    cli.add_argument("--kind", choices=("qwen", "ideo"))
    cli.add_argument("--base", type=Path, help="neutral conditioning root")
    args = cli.parse_args()
    root, kind = args.root.resolve(), args.kind
    if args.stage == "fixtures":
        if not args.source or not args.mask:
            cli.error("fixtures requires --source and --mask")
        return fixtures(root, args.source, args.mask)
    if not kind or (args.stage in ("trace", "patch") and not args.base):
        cli.error("specify --kind and, for native inference, --base")
    runner = root / (kind + "-probe")
    if args.stage == "trace":
        trace(root, kind, args.base.resolve(), runner, root / (kind + "-lens"))
    elif args.stage == "profile":
        profile(root, kind)
    elif args.stage == "patch":
        patch(root, kind, args.base.resolve(), runner)
    else:
        score(root, kind)


if __name__ == "__main__":
    main()
