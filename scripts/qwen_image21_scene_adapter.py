#!/usr/bin/env python3
"""Train a native-latent scene adapter on Apple MLX. Test targets are never read."""
import argparse
import json
from pathlib import Path
import re
import struct

import numpy as np

CHANNELS = {"qwen": 64, "ideogram": 128}
HIDDEN = 64
MAGIC = b"SCNADP01"
OBJECT_HIDDEN = 128
OBJECT_MAGIC = b"SCNOBJ02"


def object_schema(root):
    marker = root / "schema"
    if not marker.exists():
        return False  # Original sphere datasets predate schema markers.
    if marker.read_text().strip() != "objects-v2":
        raise ValueError("Unknown scene feature schema")
    return True


def adapter_path(directory, codec, objects):
    if codec not in CHANNELS:
        raise ValueError("Unknown codec")
    prefix = "scene_objects" if objects else "scene_adapter"
    return Path(directory) / f"{prefix}_{codec}.bin"


def read_tensor(path, shape):
    path = Path(path)
    if path.stat().st_size != int(np.prod(shape)) * 4:
        raise ValueError(f"Wrong tensor size: {path}")
    x = np.fromfile(path, dtype="<f4").reshape(shape)
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite tensor: {path}")
    return x


def patchify(x):
    return x.reshape(-1, 12, 8, 12, 8, 6).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 12, 12, 384)


def rows_for(root, split):
    rows = json.loads((root / "rows.json").read_text())
    keys = set()
    result = []
    for row in rows:
        key = row["key"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in keys:
            raise ValueError("Invalid or duplicate scene key")
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("Invalid split")
        keys.add(key)
        if row["split"] == split:
            result.append(key)
    if not result:
        raise ValueError(f"Empty {split} split")
    return result


def features(root, keys):
    return np.stack([read_tensor(root / "features" / f"{k}.f32", (96, 96, 6)) for k in keys])


def targets(root, keys, codec):
    return np.stack([read_tensor(root / "z" / codec / f"{k}.f32", (12, 12, CHANNELS[codec])) for k in keys])


def forward(x, weights, baseline):
    import mlx.core as mx
    w1, b1, w3, b3, wo, bo = weights
    h = patchify(x) @ w1.T + b1
    h = h * mx.sigmoid(h)
    a = h * mx.sigmoid(h)
    h = h + mx.conv2d(a, w3, padding=1) + b3
    h = h * mx.sigmoid(h)
    return h @ wo.T + bo + baseline


def shapes(codec, *, objects=False):
    c = CHANNELS[codec]
    h = OBJECT_HIDDEN if objects else HIDDEN
    return [(h, 384), (h,), (h, 3, 3, h), (h,), (c, h), (c,), (12, 12, c)]


def export(directory, codec, weights, baseline, *, objects=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(a, dtype="<f4") for a in [*weights, baseline]]
    if [a.shape for a in arrays] != shapes(codec, objects=objects) or not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Invalid weights")
    with adapter_path(directory, codec, objects).open("wb") as f:
        f.write(OBJECT_MAGIC if objects else MAGIC)
        f.write(struct.pack("<I", list(CHANNELS).index(codec)))
        for a in arrays:
            f.write(a.tobytes(order="C"))


def load(directory, codec, *, objects=False):
    import mlx.core as mx
    data = adapter_path(directory, codec, objects).read_bytes()
    layout = shapes(codec, objects=objects)
    if len(data) != 12 + 4 * sum(int(np.prod(s)) for s in layout):
        raise ValueError("Invalid weight size")
    if data[:8] != (OBJECT_MAGIC if objects else MAGIC) or struct.unpack_from("<I", data, 8)[0] != list(CHANNELS).index(codec):
        raise ValueError("Invalid weight header")
    arrays, offset = [], 12
    for shape in layout:
        count = int(np.prod(shape))
        a = np.frombuffer(data, dtype="<f4", count=count, offset=offset).reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite weights")
        arrays.append(mx.array(a.copy()))
        offset += count * 4
    return arrays[:-1], arrays[-1]


def train(args):
    import mlx.core as mx
    import mlx.optimizers as optim
    if args.epochs < 1 or args.batch < 1 or args.lr <= 0:
        raise ValueError("Invalid training parameters")
    rng = np.random.default_rng(args.seed)
    mx.random.seed(args.seed)
    root = Path(args.root)
    train_keys = rows_for(root, "train")
    val_keys = rows_for(root, "val")
    x = mx.array(features(root, train_keys))
    y = mx.array(targets(root, train_keys, args.codec))
    vx = mx.array(features(root, val_keys))
    vy = mx.array(targets(root, val_keys, args.codec))
    baseline = mx.mean(y, axis=0)
    c = CHANNELS[args.codec]
    objects = object_schema(root)
    h = OBJECT_HIDDEN if objects else HIDDEN
    weights = [
        mx.random.normal((h, 384)) * (384 ** -0.5), mx.zeros((h,)),
        mx.random.normal((h, 3, 3, h)) * ((9 * h) ** -0.5), mx.zeros((h,)),
        mx.random.normal((c, h)) * 0.01, mx.zeros((c,)),
    ]
    def loss(w, a, b):
        return mx.mean(mx.square(forward(a, w, baseline) - b))
    grad = mx.value_and_grad(lambda params, a, b: loss(params["weights"], a, b))
    params = {"weights": weights}
    optimizer = optim.Adam(learning_rate=args.lr)
    best = float("inf")
    for epoch in range(args.epochs):
        for idx in np.array_split(rng.permutation(len(train_keys)), max(1, (len(train_keys) + args.batch - 1) // args.batch)):
            ids = mx.array(idx.astype(np.int32))
            value, gradients = grad(params, x[ids], y[ids])
            params = optimizer.apply_gradients(gradients, params)
            weights = params["weights"]
            mx.eval(params, optimizer.state, value)
        score = float(loss(weights, vx, vy).item())
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        print(f"epoch={epoch + 1} val_mse={score:.8g}", flush=True)
        if score < best:
            best = score
            export(args.output, args.codec, weights, baseline, objects=objects)


def predict(args):
    import mlx.core as mx
    root = Path(args.root)
    keys = rows_for(root, args.split)
    weights, baseline = load(args.weights, args.codec, objects=object_schema(root))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for key in keys:
        x = mx.array(features(root, [key]))
        y = np.asarray(forward(x, weights, baseline))[0]
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite prediction")
        y.astype("<f4").tofile(out / f"{key}.f32")


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    t = subs.add_parser("train")
    t.add_argument("--root", required=True)
    t.add_argument("--codec", choices=CHANNELS, required=True)
    t.add_argument("--output", required=True)
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=0.001)
    t.add_argument("--seed", type=int, default=42)
    p = subs.add_parser("predict")
    p.add_argument("--root", required=True)
    p.add_argument("--codec", choices=CHANNELS, required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    (train if args.command == "train" else predict)(args)


if __name__ == "__main__":
    main()
