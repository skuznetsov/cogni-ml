#!/usr/bin/env python3
"""Fit a set encoder and light renderer on complete and masked training panels."""
import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_yale_code_probe import reference_indices
from qwen_image21_yale_relight import (
    CHANNELS, SCALE, SPLITS, TARGETS, CanonicalRelight, Relight, coordinates,
    hashes, load, manifest, pairs,
)

RENDERER = ("material", "cond", "layers", "output")


class Teacher(nn.Module):
    """Permutation-invariant encoder with a mean skip and learned correction."""

    # Share both the renderer interface and parameter layout with the student.
    response = Relight.response
    render = CanonicalRelight.render

    def __init__(self, channels, width=256, depth=8):
        super().__init__()
        self.pool = nn.Sequential(nn.Linear(4 * channels + 2, width), nn.SiLU(),
                                  nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                  nn.Linear(width, channels))
        self.material = nn.Linear(channels + 2, width)
        self.cond = nn.Linear(5, width)
        self.layers = [nn.Conv2d(width, width, 3, padding=1) for _ in range(depth)]
        self.output = nn.Linear(width, channels, bias=False)

    def encode(self, panel, lights):
        if panel.ndim != 5 or lights.shape != (panel.shape[1], 2) or panel.shape[1] < 2:
            raise ValueError("Expected a batch of panels with matching light directions")
        center = mx.mean(panel, axis=1)
        residual = panel - center[:, None]
        spread = mx.sqrt(mx.mean(residual ** 2, axis=1) + 1e-5)
        cross = [mx.mean(residual * lights[None, :, j, None, None, None], axis=1) for j in range(2)]
        xy = mx.broadcast_to(coordinates(), (*center.shape[:3], 2))
        features = mx.concatenate([center, spread, *cross, xy], axis=-1)
        return center + 0.25 * self.pool(features)


def teacher_schedule(seed, epochs, people):
    rng = np.random.default_rng(seed)
    rows = []
    for epoch in range(epochs):
        for person in rng.permutation(people):
            ref = rng.permutation(30)
            if epoch % 2:
                ref[24:] = -1
            rows.append([person, *ref])
    return np.asarray(rows, dtype="<i4")


def held_predictions(net, z, angles):
    """Use only the other 24 views of each validation or test identity."""
    keep = reference_indices(angles, TARGETS)
    panel = mx.array(z[:, keep])
    labels = mx.array(np.asarray(angles, np.float32)[keep] / SCALE)
    lights = mx.array(np.tile(np.asarray(TARGETS, np.float32) / SCALE, (len(z), 1)))
    code = net.encode(panel, labels)
    return np.asarray(net.render(mx.repeat(code, len(TARGETS), axis=0), lights))


def spatial_weight():
    w = np.ones((12, 12), np.float32)
    w[4:8, 4:8] += 1.4
    w[2:4, 2:5] += 0.9
    w[2:4, 7:10] += 0.9
    return mx.array((w / w.mean())[None, :, :, None])


def teacher_loss(net, x, lights, keep, weight):
    code = net.encode(x[keep][None], lights[keep])
    pred = net.render(mx.broadcast_to(code, x.shape), lights)
    err = pred - x
    fit = mx.mean(weight * (mx.sqrt(err ** 2 + 0.01) + 0.25 * err ** 2))
    anchor = mx.mean(weight * (code - mx.mean(x, axis=0)) ** 2)
    return fit + 0.5 * anchor


def relative(pred, truth, angles):
    source, target = pairs(truth, angles)
    return float(np.sqrt(np.mean((pred - target) ** 2) / np.mean((source - target) ** 2)))


def dataset(root, codec):
    groups, angles = manifest(root)
    seen = {}
    train, val = [load(root, codec, groups, angles, k, seen) for k in ("train", "val")]
    mean = train.mean((0, 1, 2, 3), dtype=np.float64).astype(np.float32)
    std = train.std((0, 1, 2, 3), dtype=np.float64).clip(min=1e-3).astype(np.float32)
    return train, val, angles, seen, mean, std


def save(net, out, meta, train, mean, std):
    net.save_weights(str(out / "net.safetensors"))
    np.savez(out / "stats.npz", mean=mean, std=std, population=train.mean(axis=0))
    meta = dict(meta, train=sorted(SPLITS["train"]), val=sorted(SPLITS["val"]), hashes=hashes(out))
    (out / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")


def fit(root, codec, seed=8461, epochs=32, lr=0.00005):
    train, val, angles, seen, mean, std = dataset(root, codec)
    z = mx.array((train - mean) / std)
    lights = mx.array(np.asarray(angles, np.float32) / SCALE)
    weight = spatial_weight()
    draws = teacher_schedule(seed, epochs, len(train))
    meta = dict(codec=codec, architecture="set_teacher", seed=seed, epochs=epochs,
                steps=len(draws), angles=angles, digests=seen, learning_rate=lr,
                schedule_sha256=hashlib.sha256(draws).hexdigest())
    mx.random.seed(seed)
    teacher = Teacher(CHANNELS[codec])
    gradient = nn.value_and_grad(teacher, teacher_loss)
    schedule = optim.cosine_decay(lr, len(draws), end=0.07 * lr)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.002)
    out = root / "runs" / codec
    out.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for step, row in enumerate(draws, 1):
        keep = mx.array(row[1:][row[1:] >= 0])
        loss, grads = gradient(teacher, z[int(row[0])], lights, keep, weight)
        optimizer.update(teacher, grads)
        mx.eval(teacher.parameters(), optimizer.state, loss)
        if step != 1 and step % (2 * len(train)) and step != len(draws):
            continue
        pred = held_predictions(teacher, (val - mean) / std, angles) * std + mean
        score = relative(pred, val, angles)
        if not np.isfinite([loss.item(), score]).all():
            raise ValueError("Nonfinite teacher score")
        print(json.dumps(dict(step=step, loss=loss.item(), val_rrmse=score, selected=score < best)), flush=True)
        if score < best:
            best = score
            save(teacher, out, dict(meta, step=step, val_rrmse=score), train, mean, std)


def load_teacher(out, codec, angles, digests=None, *, expected_keys=None):
    meta = json.loads((out / "selection.json").read_text())
    # At held-only evaluation the original train/val files may be unavailable.
    # Check their roster here and reject duplicate test content in load().
    if digests is None:
        recorded = meta["digests"]
        if (not expected_keys or len(recorded) != len(expected_keys)
                or set(recorded.values()) != expected_keys):
            raise ValueError("Mismatched teacher training and validation roster")
    if (meta["architecture"] != "set_teacher" or meta["codec"] != codec
            or meta["hashes"] != hashes(out)
            or (digests is not None and meta["digests"] != digests)
            or meta["angles"] != list(map(list, angles))
            or any(meta[k] != sorted(SPLITS[k]) for k in ("train", "val"))):
        raise ValueError("Mismatched teacher data, checkpoint, codec or split")
    teacher = Teacher(CHANNELS[codec])
    teacher.load_weights(str(out / "net.safetensors"))
    teacher.eval()
    teacher.freeze()
    return teacher, meta


def apply_teacher(root, codec):
    """Decode candidates are made from 24 views. Source and goal are controls."""
    groups, angles = manifest(root)
    out = root / "runs" / codec
    known = {key for i in SPLITS["train"] | SPLITS["val"] for key in groups[i].values()}
    teacher, meta = load_teacher(out, codec, angles, expected_keys=known)
    with np.load(out / "stats.npz") as stats:
        mean, std, population = stats["mean"], stats["std"], stats["population"]
    z = load(root, codec, groups, angles, "test", meta["digests"].copy())
    preds = held_predictions(teacher, (z - mean) / std, angles) * std + mean
    if not np.isfinite(preds).all():
        raise ValueError("Nonfinite teacher output")
    refs = [angles[i] for i in reference_indices(angles, TARGETS)]
    source, target = pairs(z, angles)
    folder = out / "test-z"
    folder.mkdir(exist_ok=True)
    rows = []
    for i, pred in enumerate(preds):
        identity = sorted(SPLITS["test"])[i // len(TARGETS)]
        a, e = TARGETS[i % len(TARGETS)]
        key, src = groups[identity][a, e], groups[identity][-a, e]
        change = population[angles.index((a, e))] - population[angles.index((-a, e))]
        for suffix, arr in (("-pred", pred), ("", target[i]), ("-mean", source[i] + change)):
            arr.astype("<f4").tofile(folder / f"{key}{suffix}.f32")
        rows.append(dict(key=key, id=identity, split="test", az=a, el=e, reference_angles=refs,
                         source=f"../../input/frames/{src}.png", target=f"../../input/frames/{key}.png",
                         pred=f"test/{key}-pred.png", mean=f"test/{key}-mean.png",
                         noop=f"test/{src}.png", oracle=f"test/{key}.png"))
    result = dict(test_people=sorted(SPLITS["test"]), transfers=len(rows),
                  model_rrmse=relative(preds, z, angles), reference_angles=refs)
    (out / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("codec", choices=CHANNELS)
    parser.add_argument("--evaluate", action="store_true", help="Apply the selected teacher on test panels")
    args = parser.parse_args()
    if args.evaluate:
        apply_teacher(args.root, args.codec)
    else:
        fit(args.root, args.codec)
