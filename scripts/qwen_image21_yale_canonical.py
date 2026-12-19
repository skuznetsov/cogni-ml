#!/usr/bin/env python3
"""Train the single-view Yale encoder against each person's full 30-light group."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_yale_relight import (
    CHANNELS, SCALE, SPLITS, CanonicalRelight, evaluate, hashes, load, manifest,
)


def group_schedule(seed, cycles, people):
    """One row per update with the person index and 30 permuted target indices.

    Rotate the same shuffled order by every nonzero offset within a cycle.
    This visits every ordered pair of different lights exactly once per person.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(cycles):
        order = [rng.permutation(30) for _ in range(people)]
        offsets = [rng.permutation(np.arange(1, 30)) for _ in range(people)]
        for epoch in range(29):
            for person in rng.permutation(people):
                target = np.empty(30, np.int32)
                target[order[person]] = np.roll(order[person], offsets[person][epoch])
                rows.append([person, *target])
    return np.asarray(rows, dtype="<i4")


def group_loss(code, predicted, inferred, target, source_angles, weight):
    # Each batch contains exactly one full set of lights for one identity.
    center = mx.mean(target, axis=0, keepdims=True)
    common = mx.mean(weight * (code - center) ** 2)
    err = predicted - target
    reconstruction = mx.mean(weight * (mx.sqrt(err * err + 0.01) + 0.25 * err * err))
    # Supervise the light-dependent component as well as the total prediction.
    response = mx.mean(weight * ((predicted - code) - (target - center)) ** 2)
    direction = mx.mean((inferred - source_angles) ** 2)
    return reconstruction + common + 0.5 * response + 0.5 * direction


def objective(model, x, angles, targets, weight):
    code, inferred = model.analyze(x + 0.025 * mx.random.normal(x.shape))
    predicted = model.render(code, angles[targets])
    return group_loss(code, predicted, inferred, x[targets], angles, weight)


def train(root, codec, seed, cycles, lr):
    groups, angles = manifest(root)
    seen = {}
    xs, val = [load(root, codec, groups, angles, k, seen) for k in ("train", "val")]
    mean = xs.mean((0, 1, 2, 3), dtype=np.float64).astype(np.float32)
    std = xs.std((0, 1, 2, 3), dtype=np.float64).clip(min=1e-3).astype(np.float32)
    z = mx.array((xs - mean) / std)
    lights = mx.array(np.asarray(angles, np.float32) / SCALE)
    w = np.ones((12, 12), np.float32)
    w[4:8, 4:8] += 1.4
    w[2:4, 2:5] += 0.9
    w[2:4, 7:10] += 0.9
    weight = mx.array((w / w.mean())[None, :, :, None])
    draws = group_schedule(seed, cycles, len(xs))
    digest = hashlib.sha256(draws).hexdigest()
    mx.random.seed(seed)
    net = CanonicalRelight(CHANNELS[codec])
    gradient = nn.value_and_grad(net, objective)
    schedule = optim.cosine_decay(lr, len(draws), end=0.07 * lr)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.002)
    out = root / "runs" / codec
    out.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for step, row in enumerate(draws, 1):
        loss, grads = gradient(net, z[int(row[0])], lights, mx.array(row[1:]), weight)
        optimizer.update(net, grads)
        mx.eval(net.parameters(), optimizer.state, loss)
        if step != 1 and step % (2 * len(xs)) and step != len(draws):
            continue
        score, error = evaluate(net, val, angles, mean, std)
        if not np.isfinite([loss.item(), score, *error]).all():
            raise ValueError("Nonfinite score")
        print(json.dumps(dict(step=step, loss=loss.item(), val_rrmse=score,
                              source_angle_mae=error, selected=score < best)), flush=True)
        if score < best:
            best = score
            net.save_weights(str(out / "net.safetensors"))
            np.savez(out / "stats.npz", mean=mean, std=std, population=xs.mean(axis=0))
            meta = dict(codec=codec, architecture="canonical", readout="direct",
                        step=step, val_rrmse=score, source_angle_mae=error, seed=seed,
                        cycles=cycles, steps=len(draws), batch=len(angles), angles=angles,
                        learning_rate=lr, schedule_sha256=digest,
                        train=sorted(SPLITS["train"]), val=sorted(SPLITS["val"]),
                        digests=seen, hashes=hashes(out))
            (out / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--seed", type=int, default=8461)
    parser.add_argument("--learning-rate", type=float, default=0.00005)
    args = parser.parse_args()
    if args.cycles < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("Expected positive cycles and a finite positive learning rate")
    train(args.root, args.codec, args.seed, args.cycles, args.learning_rate)
