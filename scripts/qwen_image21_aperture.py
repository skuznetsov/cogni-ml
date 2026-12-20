"""Compose separate opaque layers in a VAE grid with explicit aperture visibility.

ApertureNet operates on the original layer codes and the two plane codes.
Only fitting sees the target encodings, paired mark labels or images.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from scipy import ndimage as ndi

import qwen_image21_aperture_score as evaluation
import qwen_image21_composition as comp
import qwen_image21_composition_svd as svd
import qwen_image21_mixed_cells as mixed
import qwen_image21_pendant_move as move

SEED = 1901


def regions(a, b, order):
    if order not in move.ORDERS:
        raise ValueError("Invalid depth order")
    front, other = (a, b) if order == "ab" else (b, a)
    fixed, moved = mixed.opening(a, b), mixed.opening(b, a)
    rim = ndi.binary_dilation(fixed | moved, iterations=3) & (a | b)

    def band(v):
        return ndi.binary_dilation(v, iterations=3) ^ ndi.binary_erosion(
            v, iterations=3
        )

    return front, other & ~front, rim, fixed, moved, band(a | b) | band(front)


def ownership(front, other, model):
    """Prefer the front layer on each actual decoder site (2x2 in Ideogram)."""
    size = 16 if model == "qwen" else 8
    n = 192 // size

    def pool(mask):
        return mask.reshape(n, size, n, size).mean((1, 3))

    f, r = pool(front), pool(other & ~front)
    # Include the cleared opening in its enclosing layer's patch.
    holes = pool(mixed.opening(front, other))
    ratio = (f + holes) / np.maximum(f + holes + r, 1e-8)
    w = np.where(pool(front & other) > 0, 1 - (1 - ratio) * (1 - f) ** 2, ratio)
    w = np.where(f + r + holes > 0, w, 0.0)
    if size == 16:
        return w[..., None]
    return w.reshape(12, 2, 12, 2).transpose(0, 2, 1, 3).reshape(12, 12, 4)


def features(za, zb, plane, before, a, b, order, model):
    """zb and before are the translated source B and its original backing."""
    front, rear, rim, fixed, moved, edge = regions(a, b, order)
    lead, trail = (za, zb) if order == "ab" else (zb, za)
    fraction = ownership(front, b if order == "ab" else a, model)
    fraction = np.repeat(fraction, za.shape[-1] // fraction.shape[-1], axis=-1)
    routed = trail + fraction * (lead - trail)
    # Outside the objects keep the stationary layer as the initial context.
    routed = np.where(comp.packed(a | b)[..., None], routed, za).astype("f")
    geom = np.stack([front, rear, rim, fixed, moved, edge, a & b], -1)
    parts = geom.reshape(12, 4, 4, 12, 4, 4, 7).mean((2, 5))
    parts = parts.transpose(0, 2, 1, 3, 4).reshape(12, 12, -1)
    x = np.concatenate(
        [
            lead,
            trail,
            plane,
            plane - before,
            parts,
            np.full((12, 12, 1), 1 if order == "ab" else -1),
        ],
        axis=-1,
    )
    candidates = np.stack(
        [lead - routed, trail - routed, plane - routed, plane - before], axis=-2
    )
    active = ndi.binary_dilation(mixed.selection(a, b), comp.EIGHT)
    return x.astype("f"), routed, candidates, active[..., None]


class ApertureNet(nn.Module):
    """A blend of four residual paths per decoder site and a learned channel detail."""

    def __init__(self, model):
        super().__init__()
        c = comp.CHANNELS[model]
        self.sites = 4 if model == "ideogram" else 1
        self.proj = nn.Conv2d(4 * c + 113, 128, 1)
        self.local = nn.Conv2d(128, 128, 3, padding=1)
        self.mix = nn.Conv2d(128, 128, 1)
        self.out = nn.Conv2d(128, c + 4 * self.sites, 1)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)

    def __call__(self, x, base, paths, active):
        h = nn.silu(self.proj(x))
        h = h + self.mix(nn.silu(self.local(h)))
        y = self.out(h)
        k = 4 * self.sites
        w = mx.tanh(y[..., :k]).reshape(*y.shape[:-1], 4, self.sites)
        w = mx.repeat(w, base.shape[-1] // self.sites, axis=-1)
        update = mx.sum(w * paths, axis=-2) + 0.25 * y[..., k:]
        return mx.where(active, base + update, base)


def inputs(root, model, row, order, plain):
    def latent(name):
        return comp.read_z(root / model / "z" / f"{row['key']}_{name}.f32", model)

    a, _, b = move.geometry(root, row)
    za, zb, bg = latent("a"), latent("b0plain" if plain else "b0"), latent("bg")
    dx, dy = row["dx"] // 16, row["dy"] // 16
    before = move.shift(bg, dx, dy)
    return features(za, move.shift(zb, dx, dy), bg, before, a, b, order, model)


def hole_loss(error, mask):
    """Keep source hue and penalize local flashes even when mean bias cancels."""
    intensity = mx.mean(error, axis=-1, keepdims=True)
    bias = mx.sum(intensity * mask, axis=(1, 2)) / mx.maximum(
        mx.sum(mask, axis=(1, 2)), 1
    )
    bright = mx.maximum(intensity - 0.04, 0)
    return mixed.mean_in(mx.abs(error) + 1.5 * bright**2, mask) + 0.4 * mx.mean(
        mx.abs(bias)
    )


def objectives(pixels, reference, plane, mark, front, rear, rim, fixed, moved, edge):
    union = front + rear
    rgb = pixels[..., :3]
    err = rgb - reference[..., :3]
    absolute = mx.abs(err)
    f = mixed.mean_in(absolute, front)
    r = mixed.mean_in(absolute, rear)
    vis = mixed.mean_in(absolute, mark) + mixed.mean_in(mx.abs(err[:1] - err[1:]), mark)
    contour = mixed.mean_in(absolute, rim)
    contour += mixed.mean_in(mx.abs(err[:, 1:] - err[:, :-1]), edge[:, 1:])
    contour += mixed.mean_in(mx.abs(err[:, :, 1:] - err[:, :, :-1]), edge[:, :, 1:])
    aperture = hole_loss(err, moved) + 0.3 * hole_loss(err, fixed)
    direction = plane - reference[..., :3]
    norm = mx.sum(direction**2, axis=-1, keepdims=True)
    drift = mx.sum(direction * err, axis=-1, keepdims=True) / (norm + 0.01)
    opacity = mixed.mean_in(mx.maximum(drift, 0), union * (norm > 0.04))
    if pixels.shape[-1] == 4:
        opacity += 5 * mx.mean(mx.maximum(0.995 - pixels[..., 3:], 0))
    bg = mixed.mean_in(absolute, 1 - union) + mixed.mean_in(
        absolute, (1 - union) * edge
    )
    return f, r, vis, contour, aperture, opacity, bg


def schedule(root):
    rows = json.loads((root / "data/rows.json").read_text())
    if [r["key"] for r in rows] != [f"r{i:02d}" for i in range(64)]:
        raise ValueError("Unexpected training keys")
    for i in range(0, len(rows), 2):
        x, y = rows[i : i + 2]
        if (
            x["background"] == y["background"]
            or abs(x["dy"]) != 16
            or x["dx"] not in (-48, -80)
            or any(x[k] != y[k] for k in ("ax", "ay", "bx", "by", "dx", "dy"))
        ):
            raise ValueError("Unmatched training backgrounds")
    return rows


def examples(root, model):
    for row, order in itertools.product(schedule(root), move.ORDERS):
        key = row["key"]
        a, _, b = move.geometry(root, row)
        mark = move.mask(root, key, "mark")
        if mark.sum() != 85 or np.any(mark & ~(a & b)):
            raise ValueError("Unexpected training mark")
        sides = regions(a, b, order)
        labels = [m[None, ..., None].astype("f") for m in (mark, *sides)]
        pair = [inputs(root, model, row, order, p) for p in (False, True)]
        refs = [order, "baplain" if order == "ba" else order]
        target = np.stack(
            [comp.read_z(root / model / "z" / f"{key}_{s}.f32", model) for s in refs]
        )

        def image(s):
            return comp.png(root / "data/frames" / f"{key}_{s}.png").astype("f") / 255

        yield (
            *map(np.stack, zip(*pair)),
            target,
            np.stack([image(s) for s in refs]),
            image("bg")[None, ..., :3],
            *labels,
        )


def fit(base, model, weights):
    from qwen_image21_finetune_yale import decoder_for

    out = base / "train" / model / "aperture"
    out.mkdir()
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    start = time.monotonic()
    net = ApertureNet(model)
    pairs = list(examples(base / "train", model))
    fields = [mx.array(np.concatenate(col)) for col in list(zip(*pairs))[:5]]
    epochs = 48
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.001, epochs * 16, end=0.00005),
        weight_decay=0.001,
    )

    def warmup(net, x, base, paths, active, target):
        return mixed.latent_loss(net(x, base, paths, active), target, active)

    before = float(warmup(net, *fields))
    grad = nn.value_and_grad(net, warmup)
    for epoch in range(epochs):
        for ids in rng.permutation(256).reshape(16, 16):
            index = mx.array(ids.astype("i"))
            mixed.update(net, opt, grad, [x[index] for x in fields])
    warm = float(warmup(net, *fields))
    if not 0 < warm < before:
        raise ValueError("Warmup failed")
    net.save_weights(str(out / "warm.safetensors"))
    print(model, "warmup", before, warm, time.monotonic() - start, flush=True)
    decoder = decoder_for(model, weights)

    def terms(net, x, base, paths, active, z, *labels):
        pred = net(x, base, paths, active)
        return (*objectives(decoder(pred), *labels), mixed.latent_loss(pred, z, active))

    def objective(net, *batch):
        f, r, v, c, h, o, g, z = terms(net, *batch)
        return f + r + 0.8 * v + 0.5 * c + 1.25 * h + 0.3 * o + 0.8 * g + 0.25 * z

    def check():
        stats = [mx.stack(terms(net, *map(mx.array, p))) for p in pairs[:4]]
        return np.asarray(mx.mean(mx.stack(stats), axis=0)).tolist()

    initial = check()
    steps = len(pairs)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.00008, steps, end=0.000005),
        weight_decay=0.001,
    )
    grad = nn.value_and_grad(net, objective)
    updates = []
    for i, index in enumerate(rng.permutation(steps), 1):
        value, norm = mixed.update(net, opt, grad, map(mx.array, pairs[index]))
        updates.append([int(index), value, norm])
        if i == 1 or i % 16 == 0:
            print(model, i, value, norm, time.monotonic() - start, flush=True)
    final = check()
    net.save_weights(str(out / "net.safetensors"))
    hashes = {s: mixed.digest(out / f"{s}.safetensors") for s in ("warm", "net")}
    if hashes["warm"] == hashes["net"]:
        raise ValueError("No decoder update")
    info = dict(
        seed=SEED,
        model=model,
        epochs=epochs,
        updates=updates,
        sha256=hashes,
        terms=[
            "front",
            "rear",
            "visibility",
            "contour",
            "aperture",
            "opacity",
            "background",
            "latent",
        ],
        diagnostic_indices=[0, 1, 2, 3],
        initial=initial,
        final=final,
        latent_mse=[before, warm, float(warmup(net, *fields))],
        seconds=time.monotonic() - start,
    )
    comp.save_json(out / "fit.json", info)
    print(model, "final", initial, final, info["seconds"], flush=True)


def checkpoint(folder, model):
    report = json.loads((folder / "fit.json").read_text())
    path = folder / "net.safetensors"
    if model != report["model"] or mixed.digest(path) != report["sha256"]["net"]:
        raise ValueError("Aperture checkpoint mismatch")
    net = ApertureNet(model)
    net.load_weights(str(path))
    return net


def controls(folder, model):
    old = folder / "mixer"
    report = json.loads((old / "fit.json").read_text())
    path = old / "net.safetensors"
    if (
        report["model"] != model
        or not report["cross_fit"]
        or mixed.digest(path) != report["sha256"]["net"]
        or mixed.digest(folder / "move.npz") != report["basis"]
    ):
        raise ValueError("Expected the cross-fit mixer and its priority basis")
    net = mixed.Mixer(comp.CHANNELS[model])
    net.load_weights(str(path))
    return mixed.priority(folder), net


def apply(net, values):
    pred = np.asarray(net(*[mx.array(v[None]) for v in values]))[0]
    outside = ~values[-1][..., 0]
    if pred[outside].tobytes() != values[1][outside].tobytes():
        raise ValueError("Inactive latent cells changed")
    return pred


def predict(base, model, previous):
    root = base / "test"
    folder = base / "train" / model / "aperture"
    net = checkpoint(folder, model)
    fitted, old = controls(previous / "train" / model, model)
    out = root / model / "latent"
    out.mkdir()
    for row, order, plain in itertools.product(
        evaluation.test_rows(root), move.ORDERS, (False, True)
    ):
        current = inputs(root, model, row, order, plain)
        v = mixed.inputs(root, model, row, order, plain, fitted)
        arms = {"svd": v[1], "old": apply(old, v), "net": apply(net, current)}
        for arm, z in arms.items():
            key = f"{row['key']}_{order}_{arm}{'twin' if plain else ''}"
            svd.save_z(out / f"{key}.f32", z)
    comp.save_json(out.parent / "locked.json", svd.digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "predict"))
    parser.add_argument("base", type=Path)
    parser.add_argument("model", choices=comp.CHANNELS)
    parser.add_argument(
        "directory",
        type=Path,
        help="Frozen decoder weights for fit, previous cross-fit root for predict",
    )
    args = parser.parse_args()
    (fit if args.action == "fit" else predict)(args.base, args.model, args.directory)
