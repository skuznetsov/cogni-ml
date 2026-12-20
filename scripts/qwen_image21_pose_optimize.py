"""Compare Qwen Student weight optimizers and matched source-only distillation."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import shutil
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from qwen_image21_phase_fit import read_z
from qwen_image21_phase_lbfgs import direction
from qwen_image21_phase_student import digest
from qwen_image21_pose_student import Student, build, load, paired_loss, patch
from qwen_image21_pose_teacher import schedule, window


class Weights:
    """One stable parameter order for gradients and both optimizers."""

    def __init__(self, model):
        self.model = model
        self.schema = [
            (k, v.shape, v.size)
            for k, v in sorted(tree_flatten(model.trainable_parameters()))
        ]

    def flat(self, tree):
        values = dict(tree_flatten(tree))
        return mx.concatenate([values[k].reshape(-1) for k, _, _ in self.schema])

    def get(self):
        return np.asarray(self.flat(self.model.trainable_parameters())).astype(float)

    def set(self, vector):
        values = mx.array(vector.astype("f"))
        offset = 0
        fields = []
        for key, shape, size in self.schema:
            fields.append((key, values[offset : offset + size].reshape(shape)))
            offset += size
        if offset != values.size:
            raise ValueError("Parameter count mismatch")
        self.model.update(tree_unflatten(fields))


def optimize(fg, start, method, budget, observe, *, fresh=False):
    """Report the last accepted point after every call, including rejected trials."""
    if method not in ("adamw", "lbfgs") or type(budget) is not int or budget < 1:
        raise ValueError("Invalid method or budget")
    x = start.copy()
    history = deque(maxlen=10)
    updates = 0
    if method == "adamw":
        opt = optim.AdamW(
            learning_rate=optim.cosine_decay(
                0.002 if fresh else 0.0001, budget, end=0.0001 if fresh else 0.00001
            ),
            weight_decay=0.002,
        )
    g = None
    scale = 0.0
    for i in range(budget):
        if method == "lbfgs" and i:
            if not scale:
                if np.linalg.norm(g) < 1e-12:
                    break
                r = direction(g, history, 0.1)
                slope = g @ r
                if slope <= 0 or not np.isfinite(slope):
                    raise ValueError("Non-descent direction")
                scale = 1.0
            trial = x - scale * r
        else:
            trial = x
        loss, grad = fg(trial)
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            raise ValueError("Nonfinite objective or gradient")
        accepted = True
        if method == "adamw":
            clipped = grad / max(1.0, np.linalg.norm(grad))
            params = opt.apply_gradients(
                {"v": mx.array(clipped.astype("f"))}, {"v": mx.array(x.astype("f"))}
            )
            mx.eval(params, opt.state)
            x = np.asarray(params["v"]).astype(float)
            updates += 1
        elif not i:
            value, g = loss, grad
        elif loss <= value - 1e-4 * scale * slope:
            step, delta = trial - x, grad - g
            curvature = step @ delta
            if curvature > 1e-12:
                history.append((step, delta, 1.0 / curvature))
            x, value, g = trial, loss, grad
            updates += 1
            scale = 0.0
        else:
            scale *= 0.5
            accepted = False
        record = dict(calls=i + 1, updates=updates, trial_loss=loss, accepted=accepted)
        if not i:
            record["gradient_sha256"] = hashlib.sha256(
                grad.astype("<f4").tobytes()
            ).hexdigest()
        observe(x, record)
    return x


def teacher_labels(root, path, rows, stats):
    records = [
        json.loads(line) for line in (path / "teacher.jsonl").read_text().splitlines()
    ]
    if [r["key"] for r in records] != [r["key"] for r in rows] or any(
        r["split"] != "train" for r in rows
    ):
        raise ValueError("Training teacher schedule mismatch")
    targets = []
    for row, meta in zip(rows, records, strict=True):
        src = root / "z" / "qwen" / (row["source"] + "_a.f32")
        dest = path / (row["key"] + ".f32")
        if digest(src) != meta["source_sha256"] or digest(dest) != meta["sha256"]:
            raise ValueError("Teacher input or output changed")
        active = window(row)
        z = read_z(dest, 64)
        if z[~active].tobytes() != read_z(src, 64)[~active].tobytes():
            raise ValueError("Teacher changed inactive tokens")
        targets.append(patch(z, row["b"], stats))
    return mx.array(np.stack(targets))


def fit(root, base, out, method, calls, subset, teacher, fresh_seed=None):
    if subset is not None and not 1 <= subset <= 64:
        raise ValueError("Expected 1 to 64 training identities")
    if teacher and not subset:
        raise ValueError("Distillation requires a matched training subset")
    net, stats = load(base, "qwen")
    if fresh_seed is not None:
        mx.random.seed(fresh_seed)
        net = Student(64)
    rows = schedule(root, subset) if subset else []
    keys = [r["key"] for r in rows] or None
    current, z, labels, train, val = build(root, "qwen", stats[2], direct_keys=keys)
    if not all(np.array_equal(a, b) for a, b in zip(current, stats, strict=True)):
        raise ValueError("Training normalization differs from checkpoint")
    a, b, index = train
    target = teacher_labels(root, teacher, rows, stats) if teacher else z[b]
    va, vb, vi = val
    validation = (z[va], z[vb], vi, labels[vb])
    # The ordered batch is fixed across all evaluations, including line searches.
    batch = 32
    batches = []
    for start in range(0, len(a), batch):
        sl = slice(start, start + batch)
        batches.append((z[a[sl]], target[sl], index[sl], labels[b[sl]]))
    mx.eval(batches, validation)
    weights = Weights(net)
    initial = weights.get()
    grad = nn.value_and_grad(net, paired_loss)

    def fg(vector):
        weights.set(vector)
        total = g = 0.0
        for args in batches:
            loss, tree = grad(net, *args)
            ratio = len(args[0]) / len(a)
            total = total + loss * ratio
            g = g + weights.flat(tree) * ratio
            mx.eval(total, g)
        return float(total), np.asarray(g).astype(float)

    def validate(vector):
        weights.set(vector)
        v = float(paired_loss(net, *validation))
        if not np.isfinite(v):
            raise ValueError("Nonfinite validation score")
        return v

    out.mkdir(parents=True, exist_ok=False)
    start_score = validate(initial)
    history = []
    best = float("inf")
    t0 = time.perf_counter()

    def observe(vector, record):
        nonlocal best, selected, chosen
        history.append(record)
        if record["calls"] % 4 == 0 or record["calls"] == calls:
            v = validate(vector)
            record.update(validation=v, seconds=time.perf_counter() - t0)
            if record["updates"] and v < best:
                best, selected, chosen = v, record["calls"], vector.copy()
            print(out.name, record, flush=True)

    chosen = selected = None
    optimize(fg, initial, method, calls, observe, fresh=fresh_seed is not None)
    seconds = time.perf_counter() - t0
    if chosen is None or len(history) != calls or abs(validate(chosen) - best) > 1e-6:
        raise ValueError("Incomplete run or validation replay mismatch")
    path = out / "student.safetensors"
    net.save_weights(str(path))
    shutil.copyfile(base / "norm.npz", out / "norm.npz")
    meta = dict(
        codec="qwen",
        method=method,
        train_pairs=len(a),
        val_pairs=len(va),
        keys=keys,
        base_sha256=digest(base / "student.safetensors")
        if fresh_seed is None
        else None,
        fresh_seed=fresh_seed,
        initial_vector_sha256=hashlib.sha256(
            initial.astype("<f4").tobytes()
        ).hexdigest(),
        norm_sha256=digest(out / "norm.npz"),
        schedule_sha256=digest(root / "rows.json"),
        sha256=digest(path),
        teacher_sha256=digest(teacher / "teacher.jsonl") if teacher else None,
        selected=selected,
        initial_validation=start_score,
        validation=best,
        history=history,
        seconds=seconds,
    )
    (out / "fit.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("method", choices=("adamw", "lbfgs"))
    cli.add_argument("--calls", type=int, default=40)
    cli.add_argument(
        "--subset",
        type=int,
        help="One direct pose for each of the first N training identities",
    )
    cli.add_argument("--teacher", type=Path)
    cli.add_argument(
        "--fresh-seed",
        type=int,
        help="Use a random Student instead of the base weights, with the original training normalization",
    )
    fit(**vars(cli.parse_args()))
