"""Learn midpoint corrections in the native VAE's normalized pre-SiLU space.

Each scene directory contains 0.f32 to 4.f32 in light order. Only 0, 2 and 4
are visible at inference. Inputs are NHWC float32, one 512-square map per file.
Training is offline. Export folds input normalization and the fixed quadratic
skip into one two-layer ReLU network for the Crystal preview. With --spatial,
eight depthwise taps mix neighboring hidden features before the ReLU.
--multiscale adds a second ring, four pixels away. --detail-loss adds
separate luminance objectives for local glints and wider shadow contrast.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

CHANNELS = {"qwen": 144, "ideogram": 128}
TILE = 8
DILATIONS = (1, 4)


def read_scenes(root, names, c, tiles, rng, seen, halo=0):
    patches = []
    for key in names:
        if Path(key).name != key or key in ("", ".", ".."):
            raise ValueError("invalid scene name")
        arrays = []
        for i in range(5):
            path = root / key / f"{i}.f32"
            if path.stat().st_size != 512 * 512 * c * 4:
                raise ValueError(f"bad feature shape in {path}")
            data = np.memmap(path, mode="r", dtype="<f4", shape=(512, 512, c))
            if not np.isfinite(data).all():
                raise ValueError(f"nonfinite feature in {path}")
            if i == 0:
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen:
                    raise ValueError("duplicate source features")
                seen[digest] = key
            arrays.append(data)
        # Uniform patches, no face, landmark or target-dependent sampling.
        start = rng.integers(0, 513 - TILE, size=(2, tiles, 1, 1))
        # Identical centers for both models. Read adjacent features from the
        # image, replicating only true boundaries, never individual tile edges.
        offsets = np.arange(-halo, TILE + halo)
        iy = np.clip(start[0] + offsets[None, :, None], 0, 511)
        ix = np.clip(start[1] + offsets[None, None, :], 0, 511)
        patches.append(np.concatenate([arrays[i][iy, ix] for i in (0, 2, 4, 1, 3)], axis=-1))
    return np.concatenate(patches)


def normalization(data, c):
    # Use endpoint differences to avoid learning a large common-mode subtraction.
    a, b, d = (data[::4, ..., i*c:(i+1)*c] for i in range(3))
    x = np.concatenate([a-b, b, d-b], axis=-1)
    mu = x.mean(axis=(0, 1, 2), dtype=np.float64).astype("f")
    std = x.std(axis=(0, 1, 2), dtype=np.float64).astype("f").clip(1.e-4)
    scale = np.maximum(std[:c], std[2*c:]) * .15
    # Attenuate scene appearance. Lighting differences carry the main signal.
    std[c:2*c] *= 4
    return mu, std, np.tile(scale, 2)


def fixed_weights(c):
    # At u=1/2 the quadratic through the three equally spaced anchors
    # differs from the chord by (2*b-a-d)/8 on both intervals.
    eye = np.eye(c, dtype="f")
    q = np.vstack([-eye, 2*eye, -eye]) * .125
    return [np.hstack([q, -q]), np.zeros(2*c, "f"),
            np.tile(np.vstack([eye, -eye]), (1, 2)), np.zeros(2*c, "f")]


def export_weights(net, stats, c):
    mu, std, scale = stats
    w = np.asarray(net.hidden.weight).T / std[:, None]
    bias = np.asarray(net.hidden.bias) - mu @ w
    a, b, d = np.split(w, 3)
    first = np.vstack([a, b-a-d, d])
    second = np.asarray(net.delta.weight).T * scale
    q1, qb, q2, _ = fixed_weights(c)
    return [np.hstack([q1, first]), np.concatenate([qb, bias]),
            np.vstack([q2, second]), np.asarray(net.delta.bias) * scale]


def spatial_kernel(net):
    taps = np.asarray(net.neighbors)
    rings = taps.reshape(-1, 8, taps.shape[-1])
    kernel = np.insert(rings, 4, 0., axis=1).reshape(len(rings), 3, 3, -1)
    return kernel[0] if len(rings) == 1 else kernel


def load_pointwise(args, sources):
    path = args.refine
    c = CHANNELS[args.codec]
    h = 2*c + args.width
    meta = json.loads((path / "meta.json").read_text())
    split = json.loads((path / "selection.json").read_text())
    if (meta != dict(version=1, codec=args.codec, channels=c, hidden=h, activation="relu")
            or split["train"] != args.train or split["valid"] != args.valid
            or split["source_sha256"] != sources):
        raise ValueError("pointwise model or split mismatch")
    arrays = []
    for name, shape in (("w1", (3*c, h)), ("b1", (h,)), ("w2", (h, 2*c)), ("b2", (2*c,))):
        file = path / f"{name}.f32"
        if file.stat().st_size != 4 * np.prod(shape):
            raise ValueError(f"invalid pointwise weight size: {name}")
        arr = np.fromfile(file, "<f4").reshape(shape)
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite pointwise weights")
        arrays.append(arr)
    w1, b1, w2, _ = arrays
    shortcut = fixed_weights(c)
    if not all(np.array_equal(a, b) for a, b in zip((w1[:, :2*c], b1[:2*c], w2[:2*c]), shortcut)):
        raise ValueError("expected the fixed quadratic shortcut")
    return arrays


def export_adapter(packed, kernel):
    # h + sum(k * (neighbor - h)) = g * h + sum(k * neighbor).
    # Fold g into the first affine map to keep the same native unit-center ABI.
    gain = 1 - kernel.reshape(-1, kernel.shape[-1]).sum(axis=0)
    if np.any(np.abs(gain) < 1.e-4):
        raise ValueError("unstable spatial center gain")
    w1, b1, w2, b2 = packed
    scales = np.concatenate([np.ones(len(b1)-len(gain), dtype="f"), gain])
    return [w1 * scales, b1 * scales, w2, b2], kernel / gain


def predict_export(anchors, packed, kernel=None):
    # NumPy oracle for a valid tile. The caller provides the physical halo.
    w1, b1, w2, b2 = packed
    h = anchors @ w1 + b1
    if kernel is not None:
        width = kernel.shape[-1]
        rings = kernel.reshape(-1, 3, 3, width)
        halo = DILATIONS[len(rings)-1]
        center = h[:, halo:-halo, halo:-halo].copy()
        for ring, radius in zip(rings, DILATIONS):
            for y, x in np.ndindex(3, 3):
                i, j = halo + (y-1)*radius, halo + (x-1)*radius
                neighbor = h[:, i:i+center.shape[1], j:j+center.shape[2], -width:]
                center[..., -width:] += ring[y, x] * neighbor
        h = center
    return np.maximum(h, 0) @ w2 + b2


def save(path, codec, arrays, kernel=None):
    path.mkdir(parents=True, exist_ok=True)
    meta = dict(version=1, codec=codec, channels=CHANNELS[codec],
                hidden=len(arrays[1]), activation="relu")
    weights = dict(zip(("w1", "b1", "w2", "b2"), arrays))
    if kernel is not None:
        width = meta["hidden"] - 2*meta["channels"]
        if width < 1 or kernel.shape not in ((3, 3, width), (len(DILATIONS), 3, 3, width)):
            raise ValueError("invalid spatial tap layout")
        if kernel[..., 1, 1, :].any():
            raise ValueError("invalid spatial center")
        meta.update(version=2, spatial="depthwise3x3_clamp", context_channels=width)
        if kernel.ndim == 4:
            meta.update(version=3, spatial="depthwise3x3_multiscale_clamp", dilations=list(DILATIONS))
        weights["spatial"] = kernel
    for name, values in weights.items():
        if not np.isfinite(values).all():
            raise ValueError("nonfinite export")
        np.ascontiguousarray(values, dtype="<f4").tofile(path / f"{name}.f32")
    (path / "meta.json").write_text(json.dumps(meta) + "\n")


class Predictor(nn.Module):
    def __init__(self, c, width, spatial=False, multiscale=False):
        super().__init__()
        self.hidden = nn.Linear(3*c, width)
        self.delta = nn.Linear(width, 2*c)
        self.delta.weight = self.delta.weight * .02
        self.delta.bias = mx.zeros((2*c,))
        self.differences = False
        if spatial or multiscale:
            self.neighbors = mx.zeros((8 * (len(DILATIONS) if multiscale else 1), width))

    def freeze_pointwise(self, packed):
        w1, b1, w2, b2 = packed
        start = len(b2)
        self.hidden.weight = mx.array(w1[:, start:].T.copy())
        self.hidden.bias = mx.array(b1[start:])
        self.delta.weight = mx.array(w2[start:].T.copy())
        self.delta.bias = mx.array(b2)
        self.hidden.freeze()
        self.delta.freeze()
        self.differences = True

    def __call__(self, x):
        h = self.hidden(x)
        if "neighbors" in self:
            # Valid depthwise cross-correlation with fixed center coefficient 1.
            # Explicit offsets avoid exposing the quadratic shortcut to mixing.
            radii = DILATIONS[:self.neighbors.shape[0]//8]
            halo = radii[-1]
            center = h[:, halo:-halo, halo:-halo]
            local = center
            for ring, radius in enumerate(radii):
                for i, offset in enumerate((0, 1, 2, 3, 5, 6, 7, 8)):
                    dy, dx = divmod(offset, 3)
                    y, x0 = halo + (dy-1)*radius, halo + (dx-1)*radius
                    neighbor = h[:, y:y+center.shape[1], x0:x0+center.shape[2]]
                    if self.differences:
                        neighbor = neighbor - center
                    local = local + self.neighbors[8*ring+i] * neighbor
            h = local
        return self.delta(nn.relu(h))


def light_losses(pred, target):
    """Two luma errors on projected RGB in [-1, 1], reported in 8-bit units."""
    def luma(rgb):
        return .2126*rgb[..., 0] + .7152*rgb[..., 1] + .0722*rgb[..., 2]

    y = luma(target)
    err = luma(pred) - y
    # Weight bright local peaks more than equally bright, uniform surfaces.
    # The target alone sets the weights, so dimming a prediction cannot hide it.
    center = y[:, 1:-1, 1:-1]
    around = .25*(y[:, 2:, 1:-1] + y[:, :-2, 1:-1] + y[:, 1:-1, 2:] + y[:, 1:-1, :-2])
    weight = .02 + (.5*center + .5)**6 * (1 + 8*mx.maximum(center-around, 0.))
    highlight = mx.mean(weight * mx.abs(err[:, 1:-1, 1:-1])) / mx.mean(weight)
    # Signed contrast of two 2x2 means, four pixels apart. A uniform exposure
    # change cancels. Reversing the sides of a shadow does not.
    pooled = .25*(err[:, 1:, 1:] + err[:, :-1, 1:] + err[:, 1:, :-1] + err[:, :-1, :-1])
    shadow = .5*(mx.mean(mx.abs(pooled[:, 4:] - pooled[:, :-4])) +
                 mx.mean(mx.abs(pooled[:, :, 4:] - pooled[:, :, :-4])))
    return highlight*127.5, shadow*127.5


def train(args):
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    c = CHANNELS[args.codec]
    if len(set(args.train + args.valid)) != len(args.train + args.valid):
        raise ValueError("duplicate or shared scene")
    sources = {}
    halo = DILATIONS[-1] if args.multiscale else int(args.spatial)
    train_data = read_scenes(args.data, args.train, c, args.tiles, rng, sources, halo)
    valid_data = read_scenes(args.data, args.valid, c, 256, rng, sources, halo)
    stats = normalization(train_data[:, halo:halo+TILE, halo:halo+TILE], c)
    mu, std, scale = map(mx.array, stats)
    train_x = mx.array(train_data)
    del train_data
    valid_x = mx.array(valid_data)
    outputs = 4 if args.codec == "qwen" else 3
    kernel = np.fromfile(args.data / "projection.f32", "<f4").reshape(outputs, c, 3, 3)
    weights = mx.array(kernel[:3].transpose(0, 2, 3, 1).copy())
    bias = mx.array(np.fromfile(args.data / "bias.f32", "<f4").reshape(outputs)[:3])
    net = Predictor(c, args.width, args.spatial, args.multiscale)
    output_scale = scale
    if args.refine:
        frozen = load_pointwise(args, sources)
        net.freeze_pointwise(frozen)
        output_scale = 1.

    def components(batch):
        a, b, d, y1, y2 = mx.split(batch, 5, axis=-1)
        # A frozen export already incorporates normalization and output scale.
        x = batch[..., :3*c] if args.refine else (mx.concatenate([a-b, b, d-b], axis=-1) - mu) / std
        if args.spatial:
            a, b, d, y1, y2 = (v[:, halo:-halo, halo:-halo] for v in (a, b, d, y1, y2))
        linear = mx.concatenate([(a+b)*.5, (b+d)*.5], axis=-1)
        q = (2*b-a-d)*.125
        return x, linear, mx.concatenate([q, q], axis=-1), mx.concatenate([y1, y2], axis=-1)

    def project(v):
        # Differentiable approximation to the frozen native tail. The native
        # holdout comparison includes BF16 rounding and the full image border.
        f = mx.concatenate(mx.split(v, 2, axis=-1), axis=0)
        return mx.clip(mx.conv2d(nn.silu(f), weights) + bias, -1., 1.)

    def metrics(pred, target):
        rgb = project(target)
        projected = project(pred)
        err = mx.abs(projected-rgb)
        # Increase the cost of missed bright details without using face labels.
        light = mx.maximum(mx.mean(rgb, axis=-1, keepdims=True), 0.)
        detail = mx.mean(err * (1. + 2. * light**2))
        values = [mx.mean(err)*127.5, detail*127.5,
                  mx.mean(mx.abs(pred-target)), mx.mean(mx.abs(pred-target)/scale)]
        if args.detail_loss:
            values.extend(light_losses(projected, rgb))
        return mx.stack(values)

    def objective(m):
        value = m[1] + .9*m[3]
        return value + .4*(m[4]+m[5]) if args.detail_loss else value

    def loss(model, batch):
        x, base, q, y = components(batch)
        m = metrics(base + q + model(x)*output_scale, y)
        return objective(m)

    def validation(mode):
        rows = []
        for i in range(0, len(valid_x), 64):
            x, base, q, y = components(valid_x[i:i+64])
            pred = base if mode == "linear" else base + q
            if mode == "learned":
                pred = pred + net(x)*output_scale
            rows.append(metrics(pred, y))
        return np.asarray(mx.mean(mx.stack(rows), axis=0)).tolist()

    start = time.monotonic()
    baseline = {k: validation(k) for k in ("linear", "quadratic")}
    if args.refine:
        baseline["pointwise"] = validation("learned")
    print(args.codec, baseline, flush=True)
    if args.control:
        save(args.control, args.codec, fixed_weights(c))
    grad = nn.value_and_grad(net, loss)
    opt = optim.AdamW(learning_rate=optim.cosine_decay(.0015, args.steps, end=.00003),
                      weight_decay=.002)
    best = float("inf")
    for step in range(1, args.steps+1):
        idx = mx.array(rng.integers(len(train_x), size=args.batch, dtype=np.int32))
        value, gradients = grad(net, train_x[idx])
        opt.update(net, gradients)
        mx.eval(net.parameters(), opt.state, value)
        if step % 100 and step != args.steps and step != 1:
            continue
        result = validation("learned")
        criterion = objective(result)
        print(f"{args.codec} step={step} train={value.item():.4f} valid={result} "
              f"sec={time.monotonic()-start:.2f}", flush=True)
        if not np.isfinite(criterion):
            raise ValueError("nonfinite validation")
        if criterion >= best:
            continue
        best = criterion
        kernel = spatial_kernel(net) if args.spatial else None
        if args.refine:
            packed, kernel = export_adapter(frozen, kernel)
        else:
            packed = export_weights(net, stats, c)
        # Check exported row-major inference, including the ReLU shortcut.
        x, _, q, _ = components(valid_x[:2])
        expected = np.asarray(q + net(x)*output_scale)
        actual = predict_export(valid_data[:2, ..., :3*c], packed, kernel)
        np.testing.assert_allclose(actual, expected, atol=2.e-5, rtol=2.e-4)
        save(args.output, args.codec, packed, kernel)
        info = dict(step=step, steps=args.steps, seed=args.seed, batch=args.batch, tiles=args.tiles,
                    width=args.width, spatial=args.spatial, frozen_base=bool(args.refine),
                    train=args.train, valid=args.valid, source_sha256=sources,
                    metrics=["rgb_mae", "bright_weighted_mae", "feature_mae", "scaled_feature_mae"],
                    **baseline, learned=result, export_max_abs=float(abs(actual-expected).max()))
        if args.multiscale:
            info["dilations"] = list(DILATIONS)
        if args.detail_loss:
            info["metrics"].extend(["highlight_mae", "shadow_contrast_mae"])
            info["detail_weights"] = {"highlight": .4, "shadow_contrast": .4}
        (args.output / "selection.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path, help="export quadratic-only control")
    parser.add_argument("--spatial", action="store_true", help="learn depthwise neighbor taps before ReLU")
    parser.add_argument("--multiscale", action="store_true", help="learn two rings with dilation 1 and 4")
    parser.add_argument("--detail-loss", action="store_true", help="penalize glint and shadow contrast errors")
    parser.add_argument("--refine", type=Path, help="freeze a pointwise export and fit only neighbor differences")
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--valid", nargs="+", required=True)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tiles", type=int, default=768)
    parser.add_argument("--seed", type=int, default=1931)
    args = parser.parse_args()
    if args.refine or args.multiscale:
        args.spatial = True
    if args.refine:
        if args.refine.resolve() in (args.output.resolve(), args.control and args.control.resolve()):
            parser.error("keep the frozen pointwise export separate from both outputs")
    if min(args.steps, args.width, args.tiles, args.batch) < 1 or args.width + 2*CHANNELS[args.codec] > 1024:
        parser.error("positive sizes and at most 1024 exported hidden units required")
    if args.control and args.control.resolve() == args.output.resolve():
        parser.error("control and output directories must differ")
    train(args)
