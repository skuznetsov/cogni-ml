"""Learn a residual from a projected decoder field and a frozen Student proposal."""

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from qwen_image21_phase_carry import shift
from qwen_image21_phase_fold import FoldStudent
from qwen_image21_phase_fit import CHANNELS, load_predictor, read_z
from qwen_image21_phase_multi import load_multi
from qwen_image21_phase_student import Source, digest, move, physical

ARMS = ("static_luma", "static_rgb", "carry_luma", "carry_rgb")
FOLD_ARMS = ("fold_rgb", "fold_features")
PREVIOUS = {"qwen": "guided", "ideogram": "spectral"}


class LocalStudent(nn.Module):
    """Learn the inverse from local features at stride 1 to a latent correction."""

    def __init__(self, codec):
        super().__init__()
        if codec not in CHANNELS:
            raise ValueError("Unknown codec")
        widths = [12, 24, 48, 80] + ([112] if codec == "qwen" else [])
        channels = 64 if codec == "qwen" else 32
        self.reduce = [
            nn.Conv2d(a, b, 4, stride=2, padding=1) for a, b in zip(widths, widths[1:])
        ]
        self.join = nn.Linear(widths[-1] + channels + 2, 128)
        self.spatial = nn.Conv2d(128, 128, 3, padding=1, groups=128)
        self.mix = nn.Linear(128, 128)
        self.out = nn.Linear(128, channels)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)

    def __call__(self, field, proposal):
        h = field
        for layer in self.reduce:
            h = nn.silu(layer(h))
        z = self.join(mx.concatenate([h, proposal], axis=-1))
        return self.out(z + self.mix(nn.silu(z + self.spatial(z))))


def proposal(z, dx, dy):
    h = physical(z)
    offset = np.broadcast_to(np.array([dx, dy], dtype="f") / 16, (*h.shape[:2], 2))
    return np.concatenate([h, offset], axis=-1)


def input_width(cache, codec):
    with np.load(cache / codec / "basis.npz") as data:
        n = 144 if codec == "qwen" else 128
        basis = data["basis"]
        if (
            basis.ndim != 2
            or basis.shape[0] != n
            or basis.shape[1] not in (12, 32, 64, n)
        ):
            raise ValueError("Unexpected projection shape")
        return basis.shape[1]


class ShiftedFields:
    """Gather only the requested minibatch, avoiding a 13 GB expanded field."""

    def __init__(self, fields, moves):
        b, h, w, c = fields.shape
        self.fields = fields.reshape(-1, c)
        y, x = np.ogrid[:h, :w]
        indices = np.empty((len(moves), h, w), dtype=np.int32)
        for j, (i, dx, dy) in enumerate(moves):
            if not 0 <= i < b or (dx and dy) or abs(dx) >= w or abs(dy) >= h:
                raise ValueError("Unexpected source or displacement")
            indices[j] = (i * h + (y - dy).clip(0, h - 1)) * w + (x - dx).clip(0, w - 1)
        self.indices = mx.array(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return mx.take(self.fields, self.indices[idx], axis=0)


def load_cache(cal, cache, codec):
    root = cache / codec
    fields = np.load(root / "fields.npy", mmap_mode="r")
    if fields.shape != (80, 192, 192, input_width(cache, codec)):
        raise ValueError("Invalid calibration cache")
    with np.load(root / "basis.npz") as n:
        field = (mx.array(fields) - mx.array(n["mean"])) / mx.array(n["std"])
    hashes = json.loads((root / "sources.json").read_text())
    sources = []
    for i, sha in enumerate(hashes):
        key = f"c{i:03d}_0"
        path = cal / "z" / codec / (key + ".f32")
        if sha != digest(path):
            raise ValueError("Mismatched source cache")
        with np.load(root / (key + ".npz")) as f:
            sources.append(Source(read_z(path, CHANNELS[codec]), f["y"], f["x"]))
    if len(sources) != 80:
        raise ValueError("Incomplete source bank")
    mx.eval(field)
    return sources, field


def frozen(parent, previous, codec):
    return load_predictor(parent, codec), *load_multi(
        parent, previous / PREVIOUS[codec], codec
    )


def examples(cal, cache, codec, system, rows, carry, *, bank=None):
    """Gather inputs once. A paired target enters only after the v5 prediction."""
    sources, fields = load_cache(cal, cache, codec)
    records, shifted = [], []
    lazy = carry and fields.shape[-1] != 12
    stride = 16 if codec == "qwen" else 8
    for row in rows:
        i = row["identity"]
        dx, dy = (row["dx"], row["dy"]) if bank else (row["x"], row["y"])
        if not (dx or dy) % stride:
            if bank:
                raise ValueError("Training bypass in Teacher bank")
            continue
        if (row["split"] == "train") != (i < 72):
            raise ValueError("Identity split mismatch")
        src = sources[i]
        base, old = move(src, dx, dy, *system)
        support = (base != src.z).any(-1)
        key = row["key"]
        if bank:
            path = bank / "out" / codec
            if (path / (key + "_gated.f32")).read_bytes() != base.tobytes():
                raise ValueError("Teacher support mismatch")
            path = path / (key + "_refined.f32")
        else:
            path = cal / "z" / codec / (key + ".f32")
        target = read_z(path, CHANNELS[codec])
        if stride == 8:
            support = support.repeat(2, 0).repeat(2, 1)
        field = fields[i : i + 1]
        shifted.append(
            (i, dx, dy) if lazy else shift(field, dx, dy) if carry else field
        )
        records.append(
            (proposal(old, dx, dy), physical(target - old), support[..., None], old)
        )
    x = ShiftedFields(fields, shifted) if lazy else mx.concatenate(shifted)
    result = [mx.array(np.stack(items)) for items in zip(*records)]
    mx.eval(result, x.indices if lazy else x)
    return [x, *result]


def archive(dest, model, codec, cache, previous, **info):
    dest.mkdir(parents=True, exist_ok=False)
    weights = dest / "student.safetensors"
    model.save_weights(str(weights))
    data = dict(
        codec=codec,
        sha256=digest(weights),
        basis=digest(cache / codec / "basis.npz"),
        previous=digest(previous / PREVIOUS[codec] / codec / "student.safetensors"),
        **info,
    )
    (dest / "fit.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data


def network(codec, method, width=12):
    if method in ("fold", *FOLD_ARMS):
        return FoldStudent(codec, width)
    if width == 12 and method in ("carry", "static", *ARMS):
        return LocalStudent(codec)
    raise ValueError("Unknown residual method")


def load(root, codec, cache, previous, method):
    path = root / method / codec
    info = json.loads((path / "fit.json").read_text())
    weights = path / "student.safetensors"
    if (
        info["method"] != method
        or info["codec"] != codec
        or info["sha256"] != digest(weights)
        or info["basis"] != digest(cache / codec / "basis.npz")
        or info["previous"]
        != digest(previous / PREVIOUS[codec] / codec / "student.safetensors")
    ):
        raise ValueError("Mismatched residual, cache or previous Student")
    net = network(codec, method, input_width(cache, codec))
    net.load_weights(str(weights))
    mx.eval(net.parameters())
    return net, info


def pretrain(cal, cache, parent, previous, dest, codec, method, epochs=40):
    start = time.monotonic()
    rows = json.loads((cal / "calibration.json").read_text())
    if len({r["key"] for r in rows}) != 720 or len(rows) != 720:
        raise ValueError("Expected 80 separate identities with nine poses")
    stride = 16 if codec == "qwen" else 8
    eligible = [r for r in rows if (r["x"] or r["y"]) % stride]
    ntrain = sum(r["split"] == "train" for r in eligible)
    if not all((r["split"] == "train") == (i < ntrain) for i, r in enumerate(eligible)):
        raise ValueError("Unexpected train/validation order")
    system = frozen(parent, previous, codec)
    x, q, target, mask, _ = examples(
        cal, cache, codec, system, rows, method in ("carry", "fold")
    )
    if len(x) != len(eligible):
        raise ValueError("Unexpected data size")
    seed = 913
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = network(codec, method, input_width(cache, codec))
    batch = 16
    steps = (ntrain + batch - 1) // batch
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.0015, steps * epochs, end=0.00008),
        weight_decay=0.002,
    )

    def terms(net, idx):
        y, w = target[idx], mask[idx]
        err = net(x[idx], q[idx]) - y
        return mx.sum(mx.square(err) * w), mx.sum(mx.square(y) * w)

    def loss(net, idx):
        num, den = terms(net, idx)
        return num / mx.maximum(den, 1e-7)

    def validate():
        pairs = [terms(net, slice(i, i + batch)) for i in range(ntrain, len(x), batch)]
        return float(sum(a for a, _ in pairs) / sum(b for _, b in pairs))

    grad = nn.value_and_grad(net, loss)
    initial = validate()
    if abs(initial - 1) > 1e-5:
        raise ValueError("Nonzero starting residual")
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(ntrain)
        for i in range(0, ntrain, batch):
            value, g = grad(net, mx.array(order[i : i + batch]))
            g, _ = optim.clip_grad_norm(g, 1.0)
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state, value)
        score = validate()
        if not np.isfinite(score):
            raise ValueError("Invalid validation result")
        history.append(score)
        if epoch in (1, 5, 10, 20, 30, epochs):
            print(codec, method, epoch, score, time.monotonic() - start, flush=True)
    archive(
        dest / method / codec,
        net,
        codec,
        cache,
        previous,
        method=method,
        seed=seed,
        epochs=epochs,
        initial=initial,
        validation=history,
        train=ntrain,
        val=len(x) - ntrain,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cal", "cache", "parent", "previous", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("codec", choices=CHANNELS)
    p.add_argument("method", choices=("carry", "static", "fold"))
    args = p.parse_args()
    pretrain(**vars(args))
