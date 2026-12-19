"""Fine-tune the axis transport heads with a frozen differentiable image VAE."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_finetune_yale import decoder_for, photo
from qwen_image21_phase_fit import (
    CHANNELS,
    TOKEN,
    Transport,
    batched_pull,
    pack,
    pair_indices,
    read_z,
    unpack,
)


def world(normalized, axis, stride, mean, std, affine):
    """Undo the training transpose *before* slot-specific Ideogram packing."""
    h = normalized * std + mean
    if axis == "y":
        h = h.transpose(0, 2, 1, 3)
    return pack(h, affine) if stride == 8 else h


def sample(rows, axis, split, stride, count, seed):
    groups = {}
    for a, b, delta in pair_indices(rows, axis, split):
        if not 0 < abs(delta) < TOKEN:
            raise ValueError("Expected signed subtoken pairs")
        if delta % stride:
            groups.setdefault(rows[a]["identity"], []).append((a, b, delta))
    rng = np.random.default_rng(seed)
    picks = []
    for group in groups.values():
        for sign in (-1, 1):
            pool = [pair for pair in group if sign * pair[2] > 0]
            picks.extend(rng.choice(np.asarray(pool), count // 2, replace=False))
    if not groups or count < 2 or count % 2:
        raise ValueError("Need an even, positive number of pairs for every identity")
    return rng.permutation(np.asarray(picks, np.int32))


def smooth(x):
    return mx.sqrt(x * x + 1e-5) - 1e-5**0.5


def render_loss(decoded, target):
    """Balance the flat plane, fine chromatic detail and signed local slopes.

    The upper left pixel is always exposed in the calibration renderer.
    Masks are derived only from calibration labels and are never model inputs.
    """
    error = decoded[..., :3] - target
    plane = mx.max(mx.abs(target - target[:, :1, :1]), axis=-1, keepdims=True) < 0.01
    color = mx.max(target, axis=-1, keepdims=True) - mx.min(
        target, axis=-1, keepdims=True
    )
    fg = (1.0 - plane.astype(mx.float32)) * (1.0 + 2.0 * color)

    def weighted(diff, weights):
        scale = mx.mean(weights, axis=(1, 2), keepdims=True)
        return mx.mean(smooth(diff) * weights / mx.maximum(scale, 0.01))

    value = weighted(error, fg) + 0.55 * weighted(error, plane.astype(mx.float32))
    for k in (1, 3):
        for axis in (1, 2):
            v = error if axis == 1 else error.transpose(0, 2, 1, 3)
            w = fg if axis == 1 else fg.transpose(0, 2, 1, 3)
            value += 0.35 * weighted(
                v[:, k:] - v[:, :-k], mx.maximum(w[:, k:], w[:, :-k])
            )
    return value


def preflight(decoder, z, label, reference):
    """Check native parity and the actual loss gradient w.r.t. packed tokens."""
    x = mx.array(z[None])
    y = mx.array(label[None])
    rgb = np.asarray(decoder(x))[0, ..., :3].clip(0, 1)
    mae = float(np.abs(rgb - reference[..., :3] / 255.0).mean())

    def loss(v):
        return render_loss(decoder(v), y)

    before, grad = mx.value_and_grad(loss)(x)
    rms = float(mx.sqrt(mx.mean(grad * grad)))
    if not (0 < rms < float("inf") and mae < 0.005):
        raise ValueError(f"Native parity or gradient check failed: {mae} {rms}")
    direction = grad * (0.00005 / rms)
    lo, hi = float(loss(x - direction)), float(loss(x + direction))
    ratio = (hi - lo) / (2 * float(mx.sum(direction * grad)))
    if not (lo < float(before) < hi and 0.8 < ratio < 1.2):
        raise ValueError(f"Bad decoder gradient: {lo}, {float(before)}, {hi}, {ratio}")
    return dict(native_mae=mae, gradient_rms=rms, finite_difference_ratio=ratio)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fit(
    root,
    parent,
    destination,
    codec,
    weights,
    native,
    count=6,
    batch=2,
    lr=0.00012,
    seed=1061,
):
    start = time.monotonic()
    source = parent / codec
    out = destination / codec
    if out.exists() or out.resolve() == source.resolve():
        raise ValueError("Use a new output directory for each run")
    if not (batch > 0 and np.isfinite(lr) and lr > 0):
        raise ValueError("Invalid batch or learning rate")
    rows = json.loads((root / "calibration.json").read_text())
    keys = [r["key"] for r in rows]
    train, val = [
        {r["identity"] for r in rows if r["split"] == s} for s in ("train", "val")
    ]
    if (
        not train
        or not val
        or train & val
        or len(keys) != len(set(keys))
        or any(r["split"] not in ("train", "val") for r in rows)
    ):
        raise ValueError("Expected distinct keys and disjoint calibration identities")
    with np.load(source / "norm.npz", allow_pickle=False) as f:
        stride, width, bias = int(f["stride"]), int(f["width"]), bool(f["bias"])
        mean, std, affine = (f[k] for k in ("mean", "std", "affine"))
    if stride != (8 if codec == "ideogram" else 16):
        raise ValueError("Expected a native-stride parent")
    packed = np.stack(
        [read_z(root / "z" / codec / (k + ".f32"), CHANNELS[codec]) for k in keys]
    )
    lattice = unpack(packed, affine) if stride == 8 else packed
    train_z = lattice[[r["split"] == "train" for r in rows]]
    if not (
        np.array_equal(train_z.mean((0, 1, 2)), mean)
        and np.array_equal(train_z.std((0, 1, 2)).clip(1e-4), std)
    ):
        raise ValueError("Parent normalization does not match training bank")
    z = (lattice - mean) / std
    parent_hashes = {
        f: digest(source / f) for f in ("norm.npz", "x.safetensors", "y.safetensors")
    }
    record = dict(
        codec=codec,
        parent=parent_hashes,
        seed=seed,
        pairs_per_identity=count,
        batch=batch,
        lr=lr,
        arm="decoder" if weights else "latent",
        axes={},
    )
    decoder = None
    if weights:
        decoder = decoder_for(codec, weights)
        images = np.stack([photo(root / (k + ".png"))[..., :3] for k in keys])
        record["preflight"] = preflight(
            decoder,
            packed[keys.index("c000_0")],
            images[keys.index("c000_1")].astype("f") / 255.0,
            photo(native / codec / "c000_0.png"),
        )
        print(json.dumps(record["preflight"]), flush=True)
    out.mkdir(parents=True)
    shutil.copyfile(source / "norm.npz", out / "norm.npz")
    mu, sigma, ab = map(mx.array, (mean, std, affine))
    for axis in ("x", "y"):
        data = z if axis == "x" else z.swapaxes(1, 2)
        schedule = sample(rows, axis, "train", stride, count, seed)
        valid = sample(rows, axis, "val", stride, 2, seed)
        if len(schedule) % batch:
            raise ValueError("Batch must divide the training schedule")
        steps = len(schedule) // batch
        mx.random.seed(seed)
        net = Transport(len(mean), width, stride, bias)
        name = axis + ".safetensors"
        net.load_weights(str(source / name))
        opt = optim.AdamW(
            learning_rate=optim.cosine_decay(lr, steps, end=lr * 0.15),
            weight_decay=0.001,
        )

        def inputs(pairs):
            a, b, delta = pairs.T
            cells, phase = np.divmod(delta, stride)
            target = mx.array(images[b], dtype=mx.float32) / 255 if decoder else None
            return (
                mx.array(batched_pull(data[a], cells)),
                mx.array(phase),
                mx.array(data[b]),
                target,
            )

        def loss(model, x, p, y, target):
            pred = model(x, p)
            pad = TOKEN // stride
            err = mx.square(pred - y)
            value = mx.mean(err[:, pad:-pad, pad:-pad]) + 0.05 * mx.mean(err)
            if decoder:
                rgb = decoder(world(pred, axis, stride, mu, sigma, ab))
                value += 1.5 * render_loss(rgb, target)
            return value

        def validate():
            return float(
                np.mean(
                    [
                        float(loss(net, *inputs(pair)))
                        for pair in np.split(valid, len(valid) // 2)
                    ]
                )
            )

        initial = validate()
        grad = nn.value_and_grad(net, loss)
        for step, sub in enumerate(np.split(schedule, steps), 1):
            value, grads = grad(net, *inputs(sub))
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            opt.update(net, grads)
            mx.eval(net.parameters(), opt.state, value, norm)
            if not np.isfinite([float(value), float(norm)]).all():
                raise ValueError(f"Nonfinite update at {axis} step {step}")
            if step in (1, steps) or step % 30 == 0:
                print(
                    json.dumps(
                        dict(
                            axis=axis,
                            step=step,
                            steps=steps,
                            loss=float(value),
                            seconds=round(time.monotonic() - start, 2),
                            peak_gb=round(mx.get_peak_memory() / 1e9, 3),
                        )
                    ),
                    flush=True,
                )
        final = validate()
        if not np.isfinite([initial, final]).all():
            raise ValueError("Invalid validation")
        net.save_weights(str(out / name))
        if digest(out / name) == parent_hashes[name]:
            raise ValueError("Head weights did not change")
        record["axes"][axis] = dict(
            steps=steps,
            schedule=hashlib.sha256(schedule.tobytes()).hexdigest(),
            val_before=initial,
            val_after=final,
            sha256=digest(out / name),
        )
        print(json.dumps(record["axes"][axis]), flush=True)
    record["elapsed_s"] = time.monotonic() - start
    (out / "tune.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument(
        "--weights", type=Path, help="Omit for the matched latent-only control"
    )
    parser.add_argument(
        "--native", type=Path, help="Native decode directory for the gradient check"
    )
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.00012)
    args = parser.parse_args()
    if args.weights and not args.native:
        parser.error("--weights requires --native")
    fit(
        args.root,
        args.parent,
        args.destination,
        args.codec,
        args.weights,
        args.native,
        args.count,
        args.batch,
        args.lr,
    )
