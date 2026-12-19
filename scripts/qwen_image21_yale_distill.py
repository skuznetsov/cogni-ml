#!/usr/bin/env python3
"""Distill a verified multi-view teacher into a standalone single-view Yale model."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from qwen_image21_yale_canonical import group_schedule
from qwen_image21_yale_relight import (
    CHANNELS, SCALE, CanonicalRelight, coordinates, evaluate,
)
from qwen_image21_yale_teacher import RENDERER, dataset, load_teacher, save, spatial_weight


def renderer_digest(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(tree_flatten(model.parameters())):
        if key.split(".")[0] in RENDERER:
            digest.update(key.encode())
            digest.update(np.asarray(tensor).tobytes())
    return digest.hexdigest()


def make_student(teacher, channels, width=256, depth=8):
    net = CanonicalRelight(channels, width=width, depth=depth)
    weights = teacher.parameters()
    net.update({key: weights[key] for key in RENDERER})
    net.apply_to_modules(lambda k, m: m.freeze() if k.split(".")[0] in RENDERER else None)
    return net


def light_basis(labels):
    # Orthogonal projection onto the five centered terms of the renderer's
    # light conditioning. A code constant across a person's lights has zero cost.
    a, e = np.asarray(labels, np.float64).T
    matrix = np.stack([a, e, a*a, a*e, e*e], axis=1)
    matrix -= matrix.mean(axis=0)
    if np.linalg.matrix_rank(matrix) != 5:
        raise ValueError("Degenerate lighting panel")
    return mx.array(np.linalg.qr(matrix)[0].astype(np.float32))


def light_penalty(code, basis, weight):
    flat = code.reshape(len(code), -1)
    projected = (basis.T @ flat).reshape(-1, *code.shape[1:])
    return mx.mean(weight * projected ** 2) * (basis.shape[1] / len(code))


def material(net, code):
    xy = mx.broadcast_to(coordinates(), (*code.shape[:3], 2))
    return nn.silu(net.material(mx.concatenate([code, xy], axis=-1)))


def distill_loss(net, x, lights, order, weight, basis, shared, feature, response):
    code, source = net.analyze(x + 0.025 * mx.random.normal(x.shape))
    hidden = material(net, code)
    pred = code + net.response(hidden, lights[order])
    error = pred - x[order]
    fit = mx.mean(weight * (mx.sqrt(error ** 2 + 0.01) + 0.25 * error ** 2))
    code_loss = mx.mean(weight * (code - shared) ** 2)
    hidden_loss = mx.mean(weight * (hidden - feature) ** 2)
    output_loss = mx.mean(weight * (pred - response[order]) ** 2)
    direction = mx.mean((source - lights) ** 2)
    return (fit + code_loss + hidden_loss + 0.5 * output_loss + 0.5 * direction
            + 0.75 * light_penalty(code, basis, weight))


def fit(root, codec, teacher_root, seed=8461, cycles=2, lr=0.00005):
    train, val, angles, seen, mean, std = dataset(root, codec)
    source = teacher_root / "runs" / codec
    teacher, selection = load_teacher(source, codec, angles, seen)
    with np.load(source / "stats.npz") as stats:
        if not (np.array_equal(mean, stats["mean"]) and np.array_equal(std, stats["std"])):
            raise ValueError("Mismatched teacher normalization")
    z = mx.array((train - mean) / std)
    labels = np.asarray(angles, np.float32) / SCALE
    lights, basis, weight = mx.array(labels), light_basis(labels), spatial_weight()
    # Cache only training-person features. No teacher call occurs inside the
    # student update, checkpoint selection or single-image inference.
    shared = teacher.encode(z, lights)
    features = material(teacher, shared)
    responses = mx.stack([teacher.render(mx.broadcast_to(code, z.shape[1:]), lights)
                          for code in shared])
    mx.eval(shared, features, responses)
    digest = renderer_digest(teacher)
    draws = group_schedule(seed, cycles, len(train))
    meta = dict(codec=codec, architecture="canonical", readout="direct", seed=seed,
                steps=len(draws), cycles=cycles, batch=len(angles), angles=angles,
                digests=seen, learning_rate=lr, schedule_sha256=hashlib.sha256(draws).hexdigest(),
                teacher_hashes=selection["hashes"], teacher_step=selection["step"],
                renderer_sha256=digest, light_penalty=0.75)
    mx.random.seed(seed)
    net = make_student(teacher, CHANNELS[codec])
    gradient = nn.value_and_grad(net, distill_loss)
    schedule = optim.cosine_decay(lr, len(draws), end=0.07 * lr)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.002)
    out = root / "runs" / codec
    out.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for step, row in enumerate(draws, 1):
        i = int(row[0])
        loss, grads = gradient(net, z[i], lights, mx.array(row[1:]), weight, basis,
                               shared[i], features[i], responses[i])
        optimizer.update(net, grads)
        mx.eval(net.parameters(), optimizer.state, loss)
        if step != 1 and step % (2 * len(train)) and step != len(draws):
            continue
        score, error = evaluate(net, val, angles, mean, std)
        if not np.isfinite([loss.item(), score, *error]).all():
            raise ValueError("Nonfinite student score")
        if renderer_digest(net) != digest:
            raise ValueError("Frozen renderer changed")
        print(json.dumps(dict(step=step, loss=loss.item(), val_rrmse=score,
                              source_angle_mae=error, selected=score < best)), flush=True)
        if score < best:
            best = score
            save(net, out, dict(meta, step=step, val_rrmse=score, source_angle_mae=error),
                 train, mean, std)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args()
    fit(args.root, args.codec, args.teacher)
