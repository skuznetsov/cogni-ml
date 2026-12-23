"""Reverse paired latent directions. Editing never reads a held-out donor."""

import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from scene_dot_probe import BITS, FACTORS, SOURCE, field, key
from scene_pivot_trace import digest, read, save

ARMS = ("mean", "local", "shuffle")


def toggle(bits, factor):
    return tuple(b ^ int(i == factor) for i, b in enumerate(bits))


def occupancy(mask):
    if mask.shape != (512, 512) or mask.dtype != np.bool_:
        raise ValueError("Expected binary 512px silhouette")
    return mask.reshape(32, 16, 32, 16).mean((1, 3)).reshape(1024, 1)


def fit_map(inputs, targets, rank=32):
    """Ridge regression on the first singular directions of centered source cells."""
    x, y = np.asarray(inputs, float), np.asarray(targets, float)
    if x.ndim != 2 or x.shape != y.shape or rank <= 0 or not np.isfinite([x, y]).all():
        raise ValueError("Bad calibration pairs")
    center = x.mean(0)
    d = y - x
    bias = d.mean(0)
    u, s, vt = np.linalg.svd(x - center, full_matrices=False)
    if not s.size or s[0] == 0:
        raise ValueError("No spatial signal")
    inv = s[:rank] / (s[:rank] ** 2 + 0.001 * s[0] ** 2)
    matrix = (vt[:rank].T * inv) @ (u[:, :rank].T @ (d - bias))
    return center, bias, matrix


def predict(source, weights, model, mean, permutation):
    """Keep background cells bit-exact and compare to a norm-matched channel shuffle."""
    center, bias, matrix = model
    local = (bias + (source - center) @ matrix) * weights
    if not np.isfinite(local).all() or sorted(permutation) != list(range(source.shape[1])):
        raise ValueError("Invalid transfer")
    deltas = dict(mean=mean * weights, local=local, shuffle=local[:, permutation])
    result = {}
    for name, delta in deltas.items():
        value = source.copy()
        changed = weights[:, 0] > 0
        value[changed] = (source[changed].astype(float) + delta[changed]).astype("<f4")
        if value[~changed].tobytes() != source[~changed].tobytes() or not np.isfinite(value).all():
            raise ValueError("Invalid masked latent")
        result[name] = value
    norms = [np.linalg.norm(result[n].astype(float) - source) for n in ("local", "shuffle")]
    if not norms[0] or abs(norms[1] / norms[0] - 1) > 1e-5:
        raise ValueError("Unequal control norms")
    return result


def load_mask(root, layout):
    return np.asarray(Image.open(root / "masks" / f"l{layout}.png")).astype(bool)


def train_maps(calibration, weights):
    maps = []
    for i in range(4):
        x, y = [], []
        for layout in (0, 1):
            rows = weights[layout][:, 0] >= 0.98
            for bits in BITS:
                if bits[i] == SOURCE[i]:
                    x.append(calibration[key(layout, bits)][rows])
                    y.append(calibration[key(layout, toggle(bits, i))][rows])
        maps.append(fit_map(np.vstack(x), np.vstack(y)))
    return maps


def emit(root, kind):
    folder = root / kind
    out = folder / "transfer"
    out.mkdir()
    enc = folder / "encode"
    stamps = read(enc / "hashes.json")

    def load(n):
        p = enc / (n + ".f32")
        if digest(p) != stamps[n]:
            raise ValueError("Changed VAE input")
        return field(p)

    weights = [occupancy(load_mask(root, i)) for i in range(4)]
    calibration = {key(i, b): load(key(i, b)) for i in (0, 1) for b in BITS}
    maps = train_maps(calibration, weights)
    arrays = {
        attr + "_" + name: value
        for attr, model in zip(FACTORS, maps)
        for name, value in zip(("center", "bias", "matrix"), model)
    }
    np.savez_compressed(folder / "maps.npz", **arrays)
    axes = np.load(folder / "encoding.npz")["vae_mean_axes"]
    rng = np.random.default_rng(30213)
    hashes = {}

    def write(name, z):
        path = out / (name + ".clean")
        z.astype("<f4").tofile(path)
        hashes[name] = digest(path)

    for layout in (2, 3, None):
        name = key(layout, SOURCE) if layout is not None else "original"
        source = load(name)
        write(name, source)
        for i, attr in enumerate(FACTORS):
            values = predict(
                source,
                weights[layout or 0],
                maps[i],
                axes[i] * (1 - 2 * SOURCE[i]),
                rng.permutation(source.shape[1]),
            )
            for mode, value in values.items():
                write(f"{name}-{attr}-{mode}", value)
    # Only after every prediction is fixed do we load donors for scoring.
    for layout in (2, 3):
        for i in range(4):
            name = key(layout, toggle(SOURCE, i))
            write(name, load(name))
    save(out / "hashes.json", hashes)


def decode(root, kind):
    f = root / kind
    out = f / "transfer"
    paths = []
    for name, stamp in read(out / "hashes.json").items():
        path = out / (name + ".clean")
        if digest(path) != stamp:
            raise ValueError("Stale transfer")
        paths.append(path)
    model = os.environ["QWEN_IMAGE21_MODEL_DIR" if kind == "qwen" else "IDEO"]
    subprocess.run([root / "decode", kind, model, f / "decoded", *paths], check=True)


def projection(contrasts, change):
    """Separate position along each single-factor reference in one joint fit."""
    a = np.asarray(contrasts, dtype=float).reshape(4, -1)
    gram = a @ a.T
    if np.linalg.cond(gram) > 1e6:
        raise ValueError("Ill-conditioned edit references")
    return np.linalg.solve(gram, a @ change.ravel())


def relative_gain(edited, base, target):
    residual = np.linalg.norm(target - base)
    if residual == 0:
        raise ValueError("No target change")
    return float(1 - np.linalg.norm(edited - target) / residual)


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=float)


def spatial_score(edited, source_ink, target_ink, inside):
    """Check actual appearance of white ink. Only valid for the red/white controls."""
    white = np.min(edited, axis=2) >= 140
    result = {}
    for label, region in (
        ("new", target_ink & ~source_ink),
        ("retained", target_ink & source_ink),
        ("removed", source_ink & ~target_ink),
        ("plain", ~source_ink & ~target_ink),
    ):
        selected = region & inside
        if selected.any():
            result[label] = dict(count=int(selected.sum()), white=float(white[selected].mean()))
    return result


def report(root, kind):
    f = root / kind
    for n, stamp in read(f / "transfer/hashes.json").items():
        if digest(f / "transfer" / (n + ".clean")) != stamp:
            raise ValueError("Changed transfer")

    def rgb(n):
        return pixels(f / "decoded" / (n + ".png"))

    def z(n):
        return field(f / "transfer" / (n + ".clean")).astype(float)

    results = {}
    for layout in (2, 3, None):
        mask = load_mask(root, layout or 0)
        rows = occupancy(mask)[:, 0] >= 0.98
        name = key(layout, SOURCE) if layout is not None else "original"
        base, source = rgb(name), z(name)
        if layout is not None:
            donors = [key(layout, toggle(SOURCE, i)) for i in range(4)]
            contrasts = [(rgb(d) - base)[mask] for d in donors]
        results[name] = {}
        for i, attr in enumerate(FACTORS):
            results[name][attr] = {}
            for mode in ARMS:
                stem = f"{name}-{attr}-{mode}"
                edit = rgb(stem)
                change = edit - base
                score = dict(
                    outside_mae=float(abs(change[~mask]).mean()),
                    outside_max=float(abs(change[~mask]).max()),
                    inside_mae=float(abs(change[mask]).mean()),
                )
                if layout is not None:
                    target = rgb(donors[i])
                    raw = pixels(root / "frames" / (donors[i] + ".png"))
                    if attr in ("radius", "density"):
                        a, b = [
                            np.asarray(Image.open(root / "masks" / (n + ".png")), bool)
                            for n in (name, donors[i])
                        ]
                        score["white"] = {
                            key_: spatial_score(value, a, b, mask)
                            for key_, value in (
                                ("before", base),
                                ("edit", edit),
                                ("target", target),
                            )
                        }
                    score.update(
                        rgb_gain=relative_gain(edit[mask], base[mask], target[mask]),
                        raw_gain=relative_gain(edit[mask], base[mask], raw[mask]),
                        latent_gain=relative_gain(z(stem)[rows], source[rows], z(donors[i])[rows]),
                        projections=projection(contrasts, change[mask]).tolist(),
                    )
                results[name][attr][mode] = score
    save(f / "transfer.json", results)
    for i, attr in enumerate(FACTORS):
        for mode in ARMS:
            scores = [results[key(layout, SOURCE)][attr][mode] for layout in (2, 3)]
            print(
                kind,
                attr,
                mode,
                "RGB gains",
                np.round([s["rgb_gain"] for s in scores], 4),
                "raw",
                np.round([s["raw_gain"] for s in scores], 4),
                "projections",
                np.round(np.mean([s["projections"] for s in scores], axis=0), 3),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    cli.add_argument("stage", choices=("emit", "decode", "report"))
    args = cli.parse_args()
    {"emit": emit, "decode": decode, "report": report}[args.stage](args.root, args.kind)
