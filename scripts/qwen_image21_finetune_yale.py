#!/usr/bin/env python3
"""One matched Yale epoch with or without feedback through a frozen VAE."""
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

from qwen_image21_yale_relight import (
    CHANNELS, SCALE, SPLITS, TARGETS, Relight, evaluate, hashes, load, manifest,
)


def pairing(angles, people, seed):
    """Use every training photo as target once, without cross-person transfers."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(people):
        for j, (a, e) in enumerate(angles):
            if (a, e) in TARGETS:
                source = angles.index((-a, e))
            else:
                source = (j + rng.integers(1, len(angles))) % len(angles)
            rows.append((i, source, j))
    return rng.permutation(np.array(rows, dtype=np.int32))


def photo(path):
    import cv2
    frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if frame is None or frame.dtype != np.uint8 or frame.shape[:2] != (192, 192):
        raise ValueError(f"Invalid photo {path}")
    if frame.ndim == 2:
        return frame[..., None]
    return frame[..., [2, 1, 0, 3] if frame.shape[-1] == 4 else [2, 1, 0]]


def smooth_abs(x):
    return mx.mean(mx.sqrt(mx.square(x) + 1e-5)) - np.sqrt(1e-5).item()


def highpass(x):
    c = x[:, 2:-2, 2:-2]
    return c - 0.25 * (x[:, 2:-2, 4:] + x[:, 2:-2, :-4] +
                       x[:, 4:, 2:-2] + x[:, :-4, 2:-2])


def image_loss(decoded, real):
    """Matched target light in the same identity. No clipping in the graph."""
    rgb = decoded[..., :3]
    diff = rgb - real
    reconstruction = smooth_abs(diff[:, :, 12:-12])
    if decoded.shape[-1] == 4:
        reconstruction += 0.15 * smooth_abs(decoded[..., 3] - 1)
    # Separate local contrast from mean exposure. Compare slopes at two scales.
    luminance = mx.mean(rgb, axis=-1)
    target = mx.mean(real, axis=-1)
    error = luminance - target
    nose = error[:, 73:122, 72:120]
    shape = smooth_abs(nose - mx.mean(nose, axis=(1, 2), keepdims=True))
    edge = sum(smooth_abs(nose[:, r:] - nose[:, :-r]) +
               smooth_abs(nose[:, :, r:] - nose[:, :, :-r]) for r in (1, 5)) / 4
    def eyes(x):
        return mx.concatenate([x[:, 32:66, 33:79], x[:, 32:66, 113:159]], axis=0)
    pe, te = eyes(luminance), eyes(target)
    ph, th = highpass(pe), highpass(te)
    # Weight actual local highlights, but also penalize new unmatched responses.
    highlights = smooth_abs((ph - th) * (1 + 8 * mx.maximum(th, 0)))
    return (reconstruction + 0.65 * shape + 0.8 * edge + 0.45 * smooth_abs(pe - te)
            + 1.8 * highlights)


def decoder_for(codec, weights):
    if codec == "qwen":
        from qwen_image21_yale_qwen_decoder import Decoder
    else:
        from qwen_image21_yale_ideogram_decoder import Decoder
    return Decoder(weights)


def preflight(decoder, z, real, reference):
    """Check the actual training loss VJP, not only an isolated convolution."""
    x = mx.array(z[None])
    y = mx.array(real[None], dtype=mx.float32) / 255
    rgb = np.asarray(decoder(x))[0]
    if rgb.shape[:2] != (192, 192) or not np.isfinite(rgb).all():
        raise ValueError("Invalid decoder output")
    mae = float(np.abs(rgb.clip(0, 1) - reference[..., :rgb.shape[-1]] / 255).mean())
    def loss(v):
        return image_loss(decoder(v), y)
    before, g = mx.value_and_grad(loss)(x)
    rms = float(mx.sqrt(mx.mean(mx.square(g))).item())
    if not (0 < rms < float("inf") and mae < 0.005):
        raise ValueError(f"Decoder preflight failed: MAE={mae} gradient RMS={rms}")
    d = g / rms * 0.0001
    less = loss(x - d).item()
    more = loss(x + d).item()
    analytic = mx.sum(g * d).item()
    numeric = (more - less) / 2
    ratio = numeric / analytic
    if not (less < before.item() < more and 0.80 < ratio < 1.2):
        raise ValueError(f"Gradient check failed: {less}, {before.item()}, {more}, {ratio}")
    return dict(native_mae=mae, grad_rms=rms, before=before.item(), after=less,
                finite_difference_ratio=ratio)


def fit(root, destination, codec, weights, batch=2, seed=4081):
    start = time.monotonic()
    parent = root / "runs" / codec
    out = destination / "runs" / codec
    if out.resolve() == parent.resolve() or (out / "selection.json").exists():
        raise ValueError("Use a distinct output directory without an existing checkpoint")
    groups, angles = manifest(root)
    meta = json.loads((parent / "selection.json").read_text())
    if (meta["codec"] != codec or meta["hashes"] != hashes(parent) or
            meta["angles"] != [list(v) for v in angles] or
            meta["train"] != sorted(SPLITS["train"]) or meta["val"] != sorted(SPLITS["val"])):
        raise ValueError("Unexpected parent checkpoint or roster")
    seen = {}
    train, val = [load(root, codec, groups, angles, split, seen) for split in ("train", "val")]
    if seen != meta["digests"]:
        raise ValueError("Latent bank differs from the original fitting set")
    with np.load(parent / "stats.npz", allow_pickle=False) as stats:
        mu, std = stats["mean"], stats["std"]
    schedule = pairing(angles, len(train), seed)
    if batch < 1 or len(schedule) % batch:
        raise ValueError("Batch must divide the full training pass")
    steps = len(schedule) // batch
    decoder = None
    pixels = None
    check = None
    if weights:
        decoder = decoder_for(codec, weights)
        ids = sorted(SPLITS["train"])
        def read(i, j):
            rgb = photo(root / "input/frames" / (groups[ids[i]][angles[j]] + ".png"))
            if not np.array_equal(rgb, np.broadcast_to(rgb[..., :1], rgb.shape)):
                raise ValueError("Expected replicated Yale grayscale")
            return rgb[..., :1]
        pixels = np.stack([read(i, j) for i, _, j in schedule])
        key = groups[ids[0]][0, 0]
        reference = photo(root / "control" / codec / (key + ".png"))
        check = preflight(decoder, train[0, angles.index((0, 0))], read(0, angles.index((35, 15))), reference)
        print(json.dumps(check), flush=True)

    mx.random.seed(seed)
    net = Relight(CHANNELS[codec])
    net.load_weights(str(parent / "net.safetensors"))
    initial, _ = evaluate(net, val, angles, mu, std)
    if abs(initial - meta["val_rrmse"]) > 1e-5:
        raise ValueError("Could not reproduce parent validation score")
    latent = mx.array((train - mu) / std)
    lights = mx.array(np.asarray(angles, np.float32) / SCALE)
    mean, scale = mx.array(mu), mx.array(std)
    w = np.ones((12, 12), np.float32)
    w[4:8, 4:8] += 1.4
    w[2:4, 2:5] += 0.9
    w[2:4, 7:10] += 0.9
    weight = mx.array((w / w.mean())[None, :, :, None])
    opt = optim.AdamW(learning_rate=optim.cosine_decay(0.00005, steps, end=0.000008),
                      weight_decay=0.002)

    def loss(model, x, y, source, target, real):
        delta, direction = model(x + 0.025 * mx.random.normal(x.shape), target)
        err = x + delta - y
        original = (mx.mean(weight * (mx.sqrt(err * err + 0.01) + 0.25 * err * err))
                    + 0.5 * mx.mean((direction - source) ** 2))
        if decoder is None:
            return original
        predicted = (x + delta) * scale + mean
        return original + 2.0 * image_loss(decoder(predicted), real)

    grad = nn.value_and_grad(net, loss)
    out.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        sl = slice((step - 1) * batch, step * batch)
        i, s, t = [mx.array(v.copy()) for v in schedule[sl].T]
        real = mx.array(pixels[sl], dtype=mx.float32) / 255 if pixels is not None else None
        value, grads = grad(net, latent[i, s], latent[i, t], lights[s], lights[t], real)
        grads, norm = optim.clip_grad_norm(grads, 1.0)
        opt.update(net, grads)
        mx.eval(net.parameters(), opt.state, value, norm)
        if not np.isfinite([value.item(), norm.item()]).all():
            raise ValueError(f"Nonfinite training step {step}")
        if step in (1, 5, steps) or step % 25 == 0:
            print(json.dumps(dict(step=step, steps=steps, loss=value.item(), norm=norm.item(),
                                  elapsed=round(time.monotonic()-start, 2),
                                  peak_gb=round(mx.get_peak_memory()/1e9, 2))), flush=True)
    score, errors = evaluate(net, val, angles, mu, std)
    if not np.isfinite([score, *errors]).all():
        raise ValueError("Nonfinite validation result")
    net.save_weights(str(out / "net.safetensors"))
    shutil.copyfile(parent / "stats.npz", out / "stats.npz")
    record = dict(meta, hashes=hashes(out), parent_hashes=meta["hashes"],
                  parent_step=meta["step"], parent_val_rrmse=initial, seed=seed,
                  steps=steps, step=steps, batch=batch, val_rrmse=score, source_angle_mae=errors,
                  decoder_check=check, schedule_sha256=hashlib.sha256(schedule).hexdigest(),
                  arm="decoder" if decoder else "latent")
    if record["hashes"]["net.safetensors"] == meta["hashes"]["net.safetensors"]:
        raise ValueError("No update to relighting head")
    (out / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(dict(codec=codec, arm=record["arm"], val_before=initial, val_after=score)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("--weights", type=Path, help="Frozen VAE directory. Omit for matched latent-only control.")
    p.add_argument("--batch", type=int, default=2)
    args = p.parse_args()
    fit(args.root, args.destination, args.codec, args.weights, args.batch)
