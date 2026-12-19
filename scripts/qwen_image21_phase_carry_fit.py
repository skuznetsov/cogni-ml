"""Matched 2 x 2 fine-tuning through the frozen VAE on calibration identities."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_distill import reorder
from qwen_image21_phase_fit import CHANNELS
from qwen_image21_phase_frequency import bands, errors
from qwen_image21_phase_local import ARMS, PREVIOUS, archive, examples, frozen, load
from qwen_image21_phase_regional import (
    calibration,
    objective,
    teacher_id,
    visible_errors,
)
from qwen_image21_phase_rgb import rgb_bands, rgb_errors
from qwen_image21_phase_student import correction_loss, training_data


def fit(cal, cache, parent, previous, pre, bank, dest, codec, weights, method):
    start = time.monotonic()
    branch, color = method.split("_")
    net, init = load(pre, codec, cache, previous, branch)
    system = frozen(parent, previous, codec)
    # Check identity order, source hashes and recorded support before loading labels.
    train, val = training_data(bank, codec, system[-1])
    teacher = teacher_id(bank, codec, PREVIOUS[codec])
    origin = json.loads((previous / PREVIOUS[codec] / codec / "fit.json").read_text())
    if teacher != origin["teacher_sha256"]:
        raise ValueError("Expected the same Teacher as the frozen Student")
    rows = json.loads((bank / "rows.json").read_text())
    field, query, residual, mask, old = examples(
        cal, cache, codec, system, rows, branch == "carry", bank=bank
    )
    target = mx.concatenate([train[1], val[1]])
    if not mx.array_equal(mask, mx.concatenate([train[2], val[2]])).item():
        raise ValueError("Packed support changed")
    base, labels, regions = calibration(cal, bank, codec)
    decode = decoder_for(codec, weights)
    transform, compare = (rgb_bands, rgb_errors) if color == "rgb" else (bands, errors)

    def render(z, label, region):
        rgb = decode(z)[..., :3]
        return mx.concatenate(
            [
                visible_errors(rgb, label, region),
                compare(transform(rgb), transform(label)),
            ],
            axis=1,
        )

    scales = []
    for i in range(0, 48, 2):
        sl = slice(i, i + 2)
        item = render(base[sl], labels[sl], regions[sl])
        mx.eval(item)
        scales.append(item)
    scale = mx.maximum(mx.concatenate(scales), 1e-4)
    if not np.isfinite(np.asarray(scale)).all():
        raise ValueError("Nonfinite reference scale")

    def measure(model, idx):
        delta = model(field[idx], query[idx])
        z = old[idx] + reorder(delta * mask[idx])
        relative = render(z, labels[idx], regions[idx]) / scale[idx]
        # Normalize by the original Teacher correction energy, as in v5.
        latent = correction_loss(
            delta - residual[idx] + target[idx], target[idx], mask[idx]
        )
        return relative, latent

    def validate():
        values = []
        for i in range(40, 48, 2):
            rel, latent = measure(net, slice(i, i + 2))
            values.append([*np.asarray(mx.mean(rel, axis=0)), float(latent)])
        means = np.mean(values, axis=0)
        if not np.isfinite(means).all():
            raise ValueError("Nonfinite validation")
        return dict(
            zip(
                (
                    "object",
                    "contour",
                    "background",
                    "global",
                    "amplitude",
                    "phase",
                    "latent",
                ),
                means.tolist(),
                strict=True,
            )
        )

    def loss(model, idx):
        return objective(*measure(model, idx), "spectral")

    seed, epochs = 719, 4
    rng = np.random.default_rng(seed)
    grad = nn.value_and_grad(net, loss)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.00018, epochs * 20, end=0.00001),
        weight_decay=0.002,
    )
    before = validate()
    print(codec, method, "initial", before, flush=True)
    history = []
    for epoch in range(epochs):
        values = []
        for pair in np.split(rng.permutation(40), 20):
            value, g = grad(net, mx.array(pair))
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state, value)
            if not np.isfinite(float(value)):
                raise ValueError("Nonfinite loss")
            values.append(float(value))
        history.append(float(np.mean(values)))
        print(
            codec, method, epoch + 1, history[-1], time.monotonic() - start, flush=True
        )
    after = validate()
    archive(
        dest / method / codec,
        net,
        codec,
        cache,
        previous,
        method=method,
        seed=seed,
        epochs=epochs,
        initial=init["sha256"],
        teacher_sha256=teacher,
        before=before,
        after=after,
        history=history,
        elapsed_s=time.monotonic() - start,
    )
    net, _ = load(dest, codec, cache, previous, method)
    if not np.allclose(
        list(validate().values()), list(after.values()), rtol=1e-5, atol=1e-6
    ):
        raise ValueError("Checkpoint replay failed")
    print(codec, method, "final", after, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cal", "cache", "parent", "previous", "pre", "bank", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("weights", type=Path)
    parser.add_argument("method", choices=ARMS)
    fit(**vars(parser.parse_args()))
