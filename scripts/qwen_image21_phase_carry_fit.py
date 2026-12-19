"""Matched local residual training with optional frozen-decoder feature supervision."""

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
from qwen_image21_phase_feature_targets import targets
from qwen_image21_phase_fit import CHANNELS
from qwen_image21_phase_frequency import bands, errors
from qwen_image21_phase_local import (
    ARMS,
    FOLD_ARMS,
    PREVIOUS,
    archive,
    examples,
    frozen,
    load,
)
from qwen_image21_phase_regional import (
    calibration,
    objective,
    teacher_id,
    visible_errors,
)
from qwen_image21_phase_rgb import rgb_bands, rgb_errors
from qwen_image21_phase_student import correction_loss, training_data


def feature_errors(predicted, expected, regions):
    """Match both decoder stages and their spatial differences inside each region."""
    b, h, w, c = regions.shape
    if c != 3 or h % 2 or w % 2 or len(predicted) != 2 or len(expected) != 2:
        raise ValueError("Expected two taps and three full-resolution masks")
    half = regions.reshape(b, h // 2, 2, w // 2, 2, 3).mean(axis=(2, 4))
    results = []
    for x, y, mask in zip(predicted, expected, (half, regions), strict=True):
        if x.shape != y.shape or x.shape[:3] != mask.shape[:3]:
            raise ValueError("Mismatched decoder activation grids")
        rel = visible_errors(
            x.astype(mx.float32), mx.stop_gradient(y).astype(mx.float32), mask
        )
        results.append(rel[:, :3] @ mx.array([0.50, 0.35, 0.15]))
    return mx.stack(results, axis=1)


def training_loss(relative, latent, method):
    score = objective(relative, latent, "spectral")
    if method == "fold_features":
        if relative.shape[1] != 8:
            raise ValueError("Missing half and full feature losses")
        score = score + mx.mean(relative[:, 6:] @ mx.array([0.30, 0.30]))
    return score


def target_pyramid(decode, z):
    """Build the calibration labels once. The decoder stays frozen."""
    taps = []
    for i in range(0, len(z), 2):
        pair = decode(z[i : i + 2], return_pyramid=True)[1]
        mx.eval(pair)
        taps.append(pair)
    return tuple(
        mx.stop_gradient(mx.concatenate(group)) for group in zip(*taps, strict=True)
    )


def fit(
    cal,
    cache,
    parent,
    previous,
    pre,
    bank,
    dest,
    codec,
    weights,
    method,
    feature_root=None,
):
    start = time.monotonic()
    if method not in (*ARMS, *FOLD_ARMS) or (method in FOLD_ARMS) != (
        feature_root is not None
    ):
        raise ValueError("Only the matched fold arms require a feature target bank")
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
        cal, cache, codec, system, rows, branch in ("carry", "fold"), bank=bank
    )
    target = mx.concatenate([train[1], val[1]])
    if not mx.array_equal(mask, mx.concatenate([train[2], val[2]])).item():
        raise ValueError("Packed support changed")
    base, labels, regions = calibration(cal, bank, codec)
    decode = decoder_for(codec, weights)
    transform, compare = (
        (rgb_bands, rgb_errors) if color in ("rgb", "features") else (bands, errors)
    )
    extra = {}
    taps = None
    if feature_root is not None:
        encoded, sha = targets(feature_root, codec, bank, labels)
        taps = target_pyramid(decode, encoded)
        mx.eval(taps)
        extra["feature_targets_sha256"] = sha

    def render(z, idx):
        label, region = labels[idx], regions[idx]
        if taps is not None:
            image, hidden = decode(z, return_pyramid=True)
        else:
            image = decode(z)
        rgb = image[..., :3]
        terms = [
            visible_errors(rgb, label, region),
            compare(transform(rgb), transform(label)),
        ]
        if taps is not None:
            terms.append(feature_errors(hidden, tuple(t[idx] for t in taps), region))
        return mx.concatenate(terms, axis=1)

    scales = []
    for i in range(0, 48, 2):
        sl = slice(i, i + 2)
        item = render(base[sl], sl)
        mx.eval(item)
        scales.append(item)
    scale = mx.maximum(mx.concatenate(scales), 1e-4)
    if not np.isfinite(np.asarray(scale)).all():
        raise ValueError("Nonfinite reference scale")

    def measure(model, idx):
        delta = model(field[idx], query[idx])
        z = old[idx] + reorder(delta * mask[idx])
        relative = render(z, idx) / scale[idx]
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
                    *(("half", "final") if taps is not None else ()),
                    "latent",
                ),
                means.tolist(),
                strict=True,
            )
        )

    def loss(model, idx):
        return training_loss(*measure(model, idx), method)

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
        **extra,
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
    parser.add_argument("method", choices=(*ARMS, *FOLD_ARMS))
    parser.add_argument("--feature-root", type=Path)
    fit(**vars(parser.parse_args()))
