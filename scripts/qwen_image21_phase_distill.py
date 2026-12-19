"""Secondary one-pass student with additional frozen-teacher image supervision."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_finetune_yale import decoder_for
from qwen_image21_phase_fit import CHANNELS, read_z
from qwen_image21_phase_student import (
    correction_loss,
    digest,
    load_student,
    parent_hashes,
    training_data,
)
from qwen_image21_phase_tune import smooth


def reorder(delta):
    if delta.shape[-1] == 64:
        return delta
    n = delta.shape[0]
    return (
        delta.reshape(n, 12, 2, 12, 2, 32)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(n, 12, 12, 128)
    )


def distance(rendered, teacher):
    """One loss per image. The frozen teacher supplies all image supervision."""
    diff = rendered - teacher

    def mean(x):
        return mx.mean(smooth(x), axis=(1, 2, 3))

    return mean(diff) + 0.35 * (
        mean(diff[:, 1:] - diff[:, :-1]) + mean(diff[:, :, 1:] - diff[:, :, :-1])
    )


def train(bank, parent, initial, dest, codec, weights):
    start = time.monotonic()
    net, stats = load_student(parent, initial, codec)
    sets = training_data(bank, codec, stats)
    target = dest / codec
    target.mkdir(parents=True, exist_ok=False)
    decode = decoder_for(codec, weights)
    records = json.loads((bank / "rows.json").read_text())

    def latents(kind):
        return mx.array(
            np.stack(
                [
                    read_z(
                        bank / "out" / codec / (r["key"] + "_" + kind + ".f32"),
                        CHANNELS[codec],
                    )
                    for r in records
                ]
            )
        )

    bases = latents("gated")

    def images(z):
        return decode(z)[..., :3]

    def batch_render(z):
        items = []
        for batch in mx.split(z, len(records) // 2):
            rgb = images(batch)
            mx.eval(rgb)
            items.append(rgb)
        return mx.concatenate(items)

    labels = batch_render(latents("refined"))
    denom = distance(batch_render(bases), labels)
    mx.eval(denom)
    if not (0 < float(mx.min(denom)) and np.isfinite(np.asarray(denom)).all()):
        raise ValueError("Missing rendered correction")

    def measure(net, x, y, mask, base, label, scale):
        pred = net(x)
        output = base + reorder(pred * mask)
        visible = mx.mean(distance(images(output), label) / scale)
        return visible, correction_loss(pred, y, mask)

    def validate():
        values = []
        for i in range(0, 8, 2):
            sl = slice(i + 40, i + 42)
            pair = measure(
                net, *(t[i : i + 2] for t in sets[1]), bases[sl], labels[sl], denom[sl]
            )
            values.append([float(x) for x in pair])
        return np.mean(values, axis=0).tolist()

    def loss(net, *args):
        visible, latent = measure(net, *args)
        return visible + 0.25 * latent

    initial_score = validate()
    grad = nn.value_and_grad(net, loss)
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.00035, 60, end=0.00005), weight_decay=0.002
    )
    rng = np.random.default_rng(719)
    for epoch in range(3):
        for pair in np.split(rng.permutation(40), 20):
            i = mx.array(pair)
            val, g = grad(net, *(t[i] for t in sets[0]), bases[i], labels[i], denom[i])
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state, val)
            if not np.isfinite(float(val)):
                raise ValueError("Unstable update")
        print(codec, epoch + 1, float(val), flush=True)
    final = validate()
    path = target / "student.safetensors"
    net.save_weights(str(path))
    info = dict(
        codec=codec,
        parent=parent_hashes(parent, codec),
        initial=digest(initial / codec / "student.safetensors"),
        before=initial_score,
        after=final,
        elapsed_s=time.monotonic() - start,
        sha256=digest(path),
    )
    (target / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "parent", "initial", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    train(a.bank, a.parent, a.initial, a.dest, a.codec, a.weights)
