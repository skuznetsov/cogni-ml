"""Learn depth-aware corrections to packed mixed cells through frozen VAEs.

Training uses known joints and mark masks. Prediction takes one source at a
time, with only two isolated layers, the plane and the commanded geometry.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from scipy import ndimage as ndi

import qwen_image21_composition as comp
import qwen_image21_composition_svd as svd
import qwen_image21_pendant_move as move


ARMS = ("svd", "prewarm", "net")
SEED = 1801


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_rows(root):
    rows = json.loads((root / "data/rows.json").read_text())
    expected = set(itertools.product((-48, -80), (-16, 16), ("flat", "texture")))
    if [r["key"] for r in rows] != [f"m{i:02d}" for i in range(8)] or {
        (r["dx"], r["dy"], r["background"]) for r in rows
    } != expected:
        raise ValueError("Unexpected diagonal test split")
    return rows


def selection(a, b):
    """Two object layers or a partially covered plane, before visibility culling."""
    return (comp.packed(a) & comp.packed(b)) | (
        comp.packed(a | b) & comp.packed(~(a | b))
    )


def subcells(a, b, order):
    front, rear = (a, b) if order == "ab" else (b, a)
    masks = np.stack([front, rear & ~front, a & b], -1)
    small = masks.reshape(12, 4, 4, 12, 4, 4, 3).mean(axis=(2, 5))
    return small.transpose(0, 2, 1, 3, 4).reshape(12, 12, -1)


def priority(folder):
    fit = json.loads((folder / "fit.json").read_text())
    if fit["variant"] != "priority":
        raise ValueError("Expected priority SVD")
    with np.load(folder / "move.npz") as f:
        return fit, dict(f)


def inputs(root, model, row, order, plain, fitted):
    fit, arrays = fitted
    a, _, b = move.geometry(root, row)
    summed, depth, parts = move.source(root, model, row, order, plain, "priority")
    if root.name == "test":
        for i, (_, _, x) in enumerate(parts):
            if svd.fingerprints([x])[0] in fit[f"{order}_{i}"]["sources"]:
                raise ValueError("Duplicate training input")
    _, base = move.apply(depth, parts, order, arrays)
    base = base.astype("f")
    bg, za = (
        comp.read_z(root / model / "z" / f"{row['key']}_{s}.f32", model)
        for s in ("bg", "a")
    )
    zb = bg + (summed - za)
    front, rear = (za, zb) if order == "ab" else (zb, za)
    candidates = np.stack([front - base, rear - base, bg - base], axis=-2)
    x = np.concatenate(
        [
            base - bg,
            front - bg,
            rear - bg,
            subcells(a, b, order),
            np.full((12, 12, 1), 1 if order == "ab" else -1),
        ],
        axis=-1,
    )
    return x.astype("f"), base, candidates, selection(a, b)[..., None]


class Mixer(nn.Module):
    """Shared local network with layer skips and a per-channel residual."""

    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(3 * channels + 49, 96, 1)
        self.local = nn.Conv2d(96, 96, 3, padding=1)
        self.mix = nn.Conv2d(96, 96, 1)
        self.out = nn.Conv2d(96, channels + 3, 1)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)

    def __call__(self, x, base, candidates, active):
        h = nn.silu(self.proj(x))
        h = h + self.mix(nn.silu(self.local(h)))
        out = self.out(h)
        skip = mx.sum(candidates * mx.tanh(out[..., :3, None]), axis=-2)
        delta = skip + 0.25 * out[..., 3:]
        return mx.where(active, base + delta, base)


def mean_in(values, region):
    return mx.sum(mx.mean(values, axis=-1, keepdims=True) * region) / mx.maximum(
        mx.sum(region) * (values.shape[0] // region.shape[0]), 1
    )


def latent_loss(pred, target, active):
    return mean_in(mx.square(pred - target), active)


def losses(pixels, target, plane, obj, overlap, mark, edge):
    """Marked/plain pair, straight colors, primary surface and external silhouette."""
    rgb = pixels[..., :3]
    err = rgb - target[..., :3]
    contrast = err[:1] - err[1:]
    vis = (
        mean_in(mx.abs(err), obj)
        + 0.5 * mean_in(mx.abs(err), overlap)
        + 0.5 * mean_in(mx.abs(err), mark)
        + 0.75 * mean_in(mx.abs(contrast), mark)
    )
    contour = mean_in(mx.abs(err[:, 1:] - err[:, :-1]), edge[:, 1:]) + mean_in(
        mx.abs(err[:, :, 1:] - err[:, :, :-1]), edge[:, :, 1:]
    )
    # Observable RGB drift toward a known backing, not an alpha channel.
    direction = plane - target[..., :3]
    norm2 = mx.sum(mx.square(direction), axis=-1, keepdims=True)
    leak = mx.sum(err * direction, axis=-1, keepdims=True) / (norm2 + 0.01)
    opacity = mean_in(mx.maximum(leak, 0), obj * (norm2 > 0.04))
    if pixels.shape[-1] == 4:
        alpha = pixels[..., 3:]
        opacity = opacity + 5 * mx.mean(mx.maximum(0.995 - alpha, 0))
        opacity = opacity + 0.15 * mx.maximum(0.96 - mx.min(alpha), 0)
    guard = mean_in(mx.abs(err), 1 - obj) + mean_in(mx.abs(err), (1 - obj) * edge)
    return vis, contour, opacity, guard


def fold(row):
    """The second height of the same design must stay in the same fold."""
    return int(row["key"][1:]) % 32 // 8


def examples(root, model, fitted):
    rows = move.schedule(root)
    if any(r.get("dy", 0) or r["dx"] != -64 for r in rows):
        raise ValueError("Training motion must be horizontal")
    if fitted is None:
        folds = [
            move.fit_arrays(root, model, [r for r in rows if fold(r) != i], "priority")
            for i in range(4)
        ]
    for row, order in itertools.product(rows, move.ORDERS):
        k = row["key"]
        a, _, b = move.geometry(root, row)
        obj = a | b
        mark = move.mask(root, k, "mark")
        if mark.sum() != 61 or (mark & ~(a & b)).any():
            raise ValueError("Unexpected training contrast")
        front = a if order == "ab" else b

        def band(mask):
            return ndi.binary_dilation(mask, iterations=3) ^ ndi.binary_erosion(
                mask, iterations=3
            )

        edge = band(obj) | band(front)
        basis = fitted if fitted is not None else folds[fold(row)]
        x = [inputs(root, model, row, order, plain, basis) for plain in (False, True)]
        arms = (order, "baplain" if order == "ba" else order)
        z = [comp.read_z(root / model / "z" / f"{k}_{s}.f32", model) for s in arms]
        rgb = [comp.png(root / model / "png" / f"{k}_{s}.png") for s in arms]
        plane = comp.png(root / "data/frames" / f"{k}_bg.png")[None, ..., :3]
        masks = [v[None, ..., None].astype("f") for v in (obj, a & b, mark, edge)]
        yield (
            *map(np.stack, zip(*x)),
            np.stack(z),
            np.stack(rgb).astype("f") / 255,
            plane.astype("f") / 255,
            *masks,
        )


def update(net, opt, grad, batch):
    loss, g = grad(net, *batch)
    g, norm = optim.clip_grad_norm(g, 0.5)
    opt.update(net, g)
    mx.eval(net.parameters(), opt.state, loss, norm)
    if not np.isfinite(float(loss)) or not 0 < float(norm) < float("inf"):
        raise ValueError("Invalid loss or gradient")
    return float(loss), float(norm)


def fit(base, model, weights, cross_fit=False):
    from qwen_image21_finetune_yale import decoder_for

    root = base / "train"
    folder = root / model
    out = folder / "mixer"
    out.mkdir()
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    began = time.monotonic()
    net = Mixer(comp.CHANNELS[model])
    fitted = priority(folder)
    pairs = list(examples(root, model, None if cross_fit else fitted))
    fields = [mx.array(np.concatenate(field)) for field in list(zip(*pairs))[:5]]
    before = float(latent_loss(fields[1], fields[4], fields[3]))
    epochs = 24
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.001, epochs * 16, end=0.00005),
        weight_decay=0.001,
    )

    def warmup(net, x, base, candidates, active, target):
        return latent_loss(net(x, base, candidates, active), target, active)

    grad = nn.value_and_grad(net, warmup)
    for epoch in range(epochs):
        for indices in rng.permutation(256).reshape(16, 16):
            ids = mx.array(indices.astype("i"))
            update(net, opt, grad, [v[ids] for v in fields])
    warm = float(warmup(net, *fields))
    if not warm < before:
        raise ValueError("Latent warmup failed")
    net.save_weights(str(out / "prewarm.safetensors"))
    elapsed = time.monotonic() - began
    print(model, "warmup", before, warm, elapsed, flush=True)
    decoder = decoder_for(model, weights)

    def terms(net, x, base, candidates, active, z, *labels):
        pred = net(x, base, candidates, active)
        return (*losses(decoder(pred), *labels), latent_loss(pred, z, active))

    def objective(net, *batch):
        vis, contour, opacity, guard, latent = terms(net, *batch)
        return vis + 0.5 * contour + 0.6 * opacity + 0.8 * guard + 0.15 * latent

    def check():
        values = [mx.stack(terms(net, *map(mx.array, pairs[i]))) for i in (0, 1, 2, 3)]
        return np.asarray(mx.mean(mx.stack(values), axis=0)).tolist()

    initial = check()
    print(model, "before", initial, time.monotonic() - began, flush=True)
    steps = len(pairs)
    grad = nn.value_and_grad(net, objective)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.0002, steps, end=0.00002), weight_decay=0.001
    )
    history = []
    for i, index in enumerate(rng.permutation(steps), 1):
        value, norm = update(net, opt, grad, map(mx.array, pairs[index]))
        history.append([int(index), value, norm])
        if i in (1, 2, 4) or i % 16 == 0:
            print(model, i, value, norm, time.monotonic() - began, flush=True)
    final = check()
    after = float(warmup(net, *fields))
    net.save_weights(str(out / "net.safetensors"))
    hashes = {arm: digest(out / f"{arm}.safetensors") for arm in ARMS[1:]}
    if hashes["prewarm"] == hashes["net"]:
        raise ValueError("No decoder update")
    info = dict(
        model=model,
        seed=SEED,
        cross_fit=cross_fit,
        train_pairs=steps,
        epochs=epochs,
        latent_mse=[before, warm, after],
        diagnostic_pair_indices=[0, 1, 2, 3],
        terms=["visibility", "contour", "opacity", "background", "latent"],
        initial=initial,
        final=final,
        updates=history,
        sha256=hashes,
        basis=digest(folder / "move.npz"),
        warmup_seconds=elapsed,
        seconds=time.monotonic() - began,
    )
    comp.save_json(out / "fit.json", info)
    print(model, "after", final, after, info["seconds"], flush=True)


def suffix(order, arm, plain):
    return (
        order
        + "_"
        + ("twin" if arm == "net" and plain else arm + ("twin" if plain else ""))
    )


def predict(base, model):
    folder = base / "train" / model
    root = base / "test"
    info = json.loads((folder / "mixer/fit.json").read_text())
    if info["model"] != model or digest(folder / "move.npz") != info["basis"]:
        raise ValueError("Model or SVD basis mismatch")
    fitted = priority(folder)
    nets = {}
    for arm in ARMS[1:]:
        path = folder / "mixer" / f"{arm}.safetensors"
        if digest(path) != info["sha256"][arm]:
            raise ValueError("Mixer mismatch")
        nets[arm] = Mixer(comp.CHANNELS[model])
        nets[arm].load_weights(str(path))
    out = root / model / "latent"
    out.mkdir()
    for row, order, plain in itertools.product(
        test_rows(root), move.ORDERS, (False, True)
    ):
        values = inputs(root, model, row, order, plain, fitted)
        x = [mx.array(v[None]) for v in values]
        sv = values[1]
        for arm in ARMS:
            z = sv if arm == "svd" else np.asarray(nets[arm](*x))[0]
            off = ~values[-1][..., 0]
            if z[off].tobytes() != sv[off].tobytes():
                raise ValueError("Changed inactive cells")
            svd.save_z(out / f"{row['key']}_{suffix(order, arm, plain)}.f32", z)
    comp.save_json(out.parent / "locked.json", svd.digest(out))


def backing(pred, target, plane, obj):
    """Positive relative drift toward the backing on separated RGB pairs."""
    direction = (plane[..., :3].astype(float) - target[..., :3]) / 255
    err = (pred[..., :3].astype(float) - target[..., :3]) / 255
    norm2 = np.square(direction).sum(-1)
    leak = (err * direction).sum(-1) / (norm2 + 0.01)
    return float(np.maximum(leak[obj & (norm2 > 0.04)], 0).mean())


def opening(layer, other):
    """Background visible through an internal aperture in one isolated layer."""
    return ndi.binary_fill_holes(layer) & ~(layer | other)


def score(base, model):
    root = base / "test"
    d = root / model
    if json.loads((d / "locked.json").read_text()) != svd.digest(d / "latent"):
        raise ValueError("Changed predictions")
    results = {}
    for row in test_rows(root):
        k = row["key"]
        a, b0, b = move.geometry(root, row)
        mark = move.mask(root, k, "mark")
        bg = ~(a | b)
        distance = ndi.distance_transform_edt(bg)
        unchanged = bg & ~b0
        fixed_hole, moved_hole = opening(a, b), opening(b, a)
        if fixed_hole.sum() != 69 or moved_hole.sum() != 69:
            raise ValueError("Unexpected exposed aperture")

        def raw(s):
            return comp.png(root / "data/frames" / f"{k}_{s}.png")

        def native(s):
            return comp.png(d / "png" / f"{k}_{s}.png")

        if (
            mark.sum() != 85
            or (mark & ~(a & b)).any()
            or not np.array_equal(mark, np.any(raw("ba") != raw("baplain"), axis=-1))
        ):
            raise ValueError("Invalid diamond")
        start, visible, plain = map(native, ("start", "ba", "baplain"))
        results[k] = {}
        for order in move.ORDERS:
            target = native(order)
            truth = raw(order)
            if not np.array_equal(truth[unchanged], raw("start")[unchanged]):
                raise ValueError("Background changed in the fixture")
            result = {
                "selected": int(selection(a, b).sum()),
                "floor": move.region_error(target, start, unchanged),
                "raw_floor": move.region_error(target, truth, bg),
                "target_min": int(target[..., 3].min()),
            }
            for arm in ARMS:
                pred, twin = [native(suffix(order, arm, p)) for p in (False, True)]
                stat = move.response(pred, twin, visible, plain, mark)
                for region, mask in {
                    "diamond": mark,
                    "object": ~bg,
                    "background": bg,
                    "vacated": bg & b0,
                    "fixed_hole": fixed_hole,
                    "moved_hole": moved_hole,
                    "exterior": ~ndi.binary_fill_holes(a | b),
                    "edge": bg & (distance <= 3),
                    "far": distance > 3,
                }.items():
                    stat[region] = move.region_error(pred, target, mask)
                stat["unchanged"] = move.region_error(pred, start, unchanged)
                stat["plane"] = move.region_error(pred, truth, bg)
                stat["backing"] = backing(pred, target, raw("bg"), ~bg)
                stat["alpha_min"] = int(pred[..., 3].min())
                stat["alpha_low"] = int((pred[..., 3] < 240).sum())
                stat["passes"] = (
                    stat["ratio"] <= 0.1 and stat["diamond"]["mae"] <= 5
                    if order == "ab"
                    else stat["gain"] >= 0.5
                )
                result[arm] = stat
            results[k][order] = result
    comp.save_json(d / "score.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "predict", "score"))
    p.add_argument("base", type=Path)
    p.add_argument("model", choices=comp.CHANNELS)
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--cross-fit",
        action="store_true",
        help="Exclude each training design from its input SVD",
    )
    args = p.parse_args()
    if args.action != "fit" and (args.cross_fit or args.weights):
        p.error("Only fit accepts training options")
    if args.action == "fit":
        if args.weights is None:
            p.error("Expected --weights for frozen decoder")
        fit(args.base, args.model, args.weights, args.cross_fit)
    elif args.action == "predict":
        predict(args.base, args.model)
    else:
        score(args.base, args.model)
