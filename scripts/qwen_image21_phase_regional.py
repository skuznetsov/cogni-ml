"""Compare global and regional supervision of the same frozen-decoder student."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_distill import reorder
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_frequency import bands, errors
from qwen_image21_phase_multi import load_multi
from qwen_image21_phase_student import (
    correction_loss,
    digest,
    parent_hashes,
    training_data,
)
from qwen_image21_phase_tune import smooth


CONTINUATIONS = ("continued", "spectral", "guided")


def shifted_label(image, dx, dy):
    """Only for calibration tiles on known flat planes. No wraparound or RGB inference."""
    h, w, _ = image.shape
    if not (abs(dx) < w and abs(dy) < h) or (dx and dy):
        raise ValueError("Expected overlapping axis translation")
    ref = np.full_like(image, image[0, 0])
    ref[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = image[
        max(-dy, 0) : h - max(dy, 0), max(-dx, 0) : w - max(dx, 0)
    ]
    obj = np.any(ref != image[0, 0], axis=-1).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    inside = cv2.erode(obj, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    outer = cv2.dilate(obj, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    masks = np.stack([inside, outer - inside, 1 - outer], axis=2)
    if not (np.all(masks.sum(axis=-1) == 1) and np.all(masks.sum(axis=(0, 1)) > 0)):
        raise ValueError("Missing or overlapping calibration regions")
    return ref.astype("f") / 255, masks.astype("f")


def visible_errors(rendered, target, masks):
    """Per-image means for interior, edge, background and the global control.

    Anchor each forward difference at its first pixel, including at boundaries.
    A constant offset anywhere receives no fabricated gradient at a frame edge.
    """
    e = rendered - target
    dx = mx.concatenate([e[:, :, 1:], e[:, :, -1:]], axis=2) - e
    dy = mx.concatenate([e[:, 1:], e[:, -1:]], axis=1) - e
    cost = mx.mean(smooth(e) + 0.35 * (smooth(dx) + smooth(dy)), axis=3, keepdims=True)
    regional = mx.sum(cost * masks, axis=(1, 2)) / mx.sum(masks, axis=(1, 2))
    return mx.concatenate([regional, mx.mean(cost, axis=(1, 2))], axis=-1)


def objective(relative, latent, method):
    if method == "multi":
        visible = mx.mean(relative[:, 3])
    elif method == "regional" or method in CONTINUATIONS:
        visible = mx.mean(relative[:, :3] @ mx.array([0.50, 0.35, 0.15]))
    else:
        raise ValueError("Unknown supervision")
    if method in ("spectral", "guided"):
        visible = visible + mx.mean(relative[:, 4:6] @ mx.array([0.35, 0.45]))
    return visible + 0.15 * latent


def teacher_id(bank, codec, method):
    """Bind the intervention to the actual ordered latent labels."""
    logs = [json.loads(s) for s in (bank / "teacher.log").read_text().splitlines()]
    if method == "guided" and codec != "qwen":
        raise ValueError("Only Qwen has a second Teacher")
    h = hashlib.sha256()
    for row in logs:
        if row.get("detail", False) != (method == "guided"):
            raise ValueError("Unexpected Teacher objective")
        h.update((bank / "out" / codec / (row["key"] + "_refined.f32")).read_bytes())
    return h.hexdigest()


def calibration(cal, bank, codec):
    rows = json.loads((bank / "rows.json").read_text())
    data = []
    for r in rows:
        key = r["key"]
        file = cal / (key + ".png")
        image = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if image is None or image.shape != (192, 192, 3):
            raise ValueError(f"Invalid calibration image: {key}")
        base = read_z(bank / "out" / codec / (key + "_gated.f32"), CHANNELS[codec])
        data.append((base, *shifted_label(image[..., ::-1], r["dx"], r["dy"])))
    return [mx.array(np.stack(col)) for col in zip(*data)]


def train(bank, cal, parent, initial, dest, codec, weights, method):
    start = time.monotonic()
    net, stats = load_multi(parent, initial, codec)
    # Check source identities and recorded Teacher support before opening RGB labels.
    train_set, val_set = training_data(bank, codec, stats)
    continuation = method in CONTINUATIONS
    if (
        continuation
        and json.loads((initial / codec / "fit.json").read_text()).get("method")
        != "regional"
    ):
        raise ValueError("Expected regional starting weights")
    teacher = teacher_id(bank, codec, method)
    base, labels, masks = calibration(cal, bank, codec)
    decode = decoder_for(codec, weights)
    output = dest / codec
    output.mkdir(parents=True, exist_ok=False)

    def render(z, label, region):
        rgb = decode(z)[..., :3]
        color = visible_errors(rgb, label, region)
        if not continuation:
            return color
        # The continued arm records the same diagnostics but ignores them in the loss.
        return mx.concatenate([color, errors(bands(rgb), bands(label))], axis=1)

    scales = []
    for i in range(0, 48, 2):
        sl = slice(i, i + 2)
        s = render(base[sl], labels[sl], masks[sl])
        mx.eval(s)
        scales.append(s)
    scale = mx.concatenate(scales)
    if not (np.isfinite(np.asarray(scale)).all() and float(mx.min(scale)) > 0):
        raise ValueError("Expected finite, nonzero parent errors")
    # Limit amplification on near-perfect backgrounds.
    scale = mx.maximum(scale, 1e-4)

    def measure(model, x, y, support, z, label, region, denom):
        update = model(x)
        corrected = z + reorder(update * support)
        return render(corrected, label, region) / denom, correction_loss(
            update, y, support
        )

    def validate():
        values = []
        for i in range(0, 8, 2):
            sl = slice(i + 40, i + 42)
            rel, latent = measure(
                net,
                *(t[i : i + 2] for t in val_set),
                base[sl],
                labels[sl],
                masks[sl],
                scale[sl],
            )
            values.append([*np.asarray(mx.mean(rel, axis=0)).tolist(), float(latent)])
        result = np.mean(values, axis=0)
        if not np.isfinite(result).all():
            raise ValueError("Invalid validation error")
        fields = ["object", "contour", "background", "global"]
        if continuation:
            fields.extend(["amplitude", "phase"])
        return dict(zip([*fields, "latent"], result.tolist(), strict=True))

    def loss(model, *args):
        return objective(*measure(model, *args), method)

    seed, epochs = 719, 4
    before = validate()
    print(codec, method, "initial", before, flush=True)
    grad = nn.value_and_grad(net, loss)
    start_lr, end_lr = (0.00035, 0.00004) if continuation else (0.00055, 0.00005)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(start_lr, epochs * 20, end=end_lr),
        weight_decay=0.002,
    )
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(epochs):
        costs = []
        for pair in np.split(rng.permutation(40), 20):
            i = mx.array(pair)
            val, g = grad(
                net, *(t[i] for t in train_set), base[i], labels[i], masks[i], scale[i]
            )
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state, val)
            if not np.isfinite(float(val)):
                raise ValueError("Nonfinite loss")
            costs.append(float(val))
        history.append(float(np.mean(costs)))
        print(
            codec, method, epoch + 1, history[-1], time.monotonic() - start, flush=True
        )

    after = validate()
    f = output / "student.safetensors"
    net.save_weights(str(f))
    info = dict(
        codec=codec,
        network=type(net).__name__,
        seed=seed,
        epochs=epochs,
        method=method,
        teacher_sha256=teacher,
        parent=parent_hashes(parent, codec),
        initial=digest(initial / codec / "student.safetensors"),
        before=before,
        after=after,
        history=history,
        sha256=digest(f),
        min_pixels=np.asarray(mx.min(mx.sum(masks, axis=(1, 2)), axis=0)).tolist(),
        elapsed_s=time.monotonic() - start,
    )
    (output / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    net, _ = load_multi(parent, dest, codec)
    if not np.allclose(
        list(validate().values()), list(after.values()), rtol=1e-5, atol=1e-6
    ):
        raise ValueError("Saved weights failed replay")
    print(codec, method, "final", after, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "cal", "parent", "initial", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    p.add_argument("method", choices=("multi", "regional", *CONTINUATIONS))
    a = p.parse_args()
    train(a.bank, a.cal, a.parent, a.initial, a.dest, a.codec, a.weights, a.method)
