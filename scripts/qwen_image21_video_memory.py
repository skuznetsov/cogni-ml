"""Cross-clip prediction with two real observations and user-specified view cues.

Each training run uses one clip and one frozen codec. Prediction reads two earlier
latents and geometric annotations only. No RGB, flow or target codes at test time.
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import qwen_image21_composition as comp
from qwen_image21_composition_svd import save_z
from qwen_image21_mixed_cells import digest, update
import qwen_image21_video_data as data

SEED = 2001
VIEWS = 5


def geometry(row):
    q = np.array(row["quad"], float)
    top, right, bottom, left = np.roll(q, -1, axis=0) - q
    w, h, b, left_size = np.linalg.norm([top, right, bottom, left], axis=1)
    angle = (
        np.radians(row["yaw"]) if row["obj"] == "ninja" else np.arctan2(top[1], top[0])
    )
    return [
        np.sin(angle),
        np.cos(angle),
        np.log((w + b) / (left_size + h)),
        np.log(h / left_size),
        np.log((w + b) / 400),
    ]


def choose_memory(rows):
    a, b, c = data.sequence(rows)
    if b["state"] != "clear":
        return True
    if a["obj"] == "box":
        return False

    def distance(r):
        return abs((r["yaw"] - c["yaw"] + 180) % 360 - 180)

    return distance(a) < distance(b)


def cues(rows):
    a, b, c = rows
    geom = geometry(a) + geometry(b) + geometry(c)
    geom.extend(
        [
            float(a["obj"] == "box"),
            float(b["state"] == "partial"),
            float(b["state"] == "hidden"),
            float(choose_memory(rows)),
        ]
    )
    return np.asarray(geom, dtype="f")


class Memory(nn.Module):
    """Learn a local correction to the closest available aligned view."""

    def __init__(self, channels):
        super().__init__()
        width = 80
        self.input = nn.Conv2d(2 * channels + 3 * VIEWS + 4 + 2, width, 1)
        self.block = nn.Conv2d(width, width, 3, padding=1)
        self.fuse = nn.Conv2d(width, width, 3, padding=1)
        self.out = nn.Conv2d(width, channels + 1, 1)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.out.bias = mx.zeros_like(self.out.bias)

    def __call__(self, a, b, context):
        context = mx.broadcast_to(
            context[:, None, None, :], (*a.shape[:3], context.shape[-1])
        )
        xy = mx.arange(12, dtype=mx.float32) / 5.5 - 1
        grid = mx.stack(mx.meshgrid(xy, xy), axis=-1)
        inp = mx.concatenate(
            [a, b, context, mx.broadcast_to(grid, (*a.shape[:3], 2))], axis=-1
        )
        h = nn.silu(self.input(inp))
        h = h + self.fuse(nn.silu(self.block(h)))
        out = self.out(h)
        base = mx.where(context[..., -1:] > 0.5, a, b)
        return base + mx.tanh(out[..., :1]) * (b - a) + 0.25 * out[..., 1:]


def latent(root, model, row):
    return comp.read_z(root / model / "z" / (data.name(row) + ".f32"), model)


def train(root, model, clip, weights):
    from qwen_image21_finetune_yale import decoder_for

    start = time.monotonic()
    groups = data.training(clip)
    rng = np.random.default_rng(SEED)
    mx.random.seed(SEED)
    folder = root / model / f"from{clip}"
    folder.mkdir()
    keys = sorted(groups)

    # Fixed-size stratified sampling. A small group may be revisited.
    def draw(i):
        group = groups[keys[i % len(keys)]]
        return group[rng.integers(len(group))]

    samples = [draw(i) for i in range(640)]
    frames = {data.name(r): r for rows in samples for r in rows}
    if not all(r["clip"] == clip for r in frames.values()):
        raise ValueError("Cross-clip training input")
    z = {k: latent(root, model, r) for k, r in frames.items()}
    gallery = np.stack(list(z.values()))
    mean = gallery.mean((0, 1, 2))
    scale = np.maximum(gallery.std((0, 1, 2)), 1e-4)
    np.savez(folder / "norm.npz", mean=mean, scale=scale)

    def pack(j):
        return mx.array(
            np.stack([(z[data.name(rows[j])] - mean) / scale for rows in samples])
        )

    fields = [pack(0), pack(1), mx.array(np.stack([cues(r) for r in samples])), pack(2)]
    net = Memory(comp.CHANNELS[model])

    def error(net, a, b, g, target):
        diff = net(a, b, g) - target
        return mx.mean(mx.sqrt(diff**2 + 0.001))

    def loss_on_train():
        return float(
            mx.mean(
                mx.stack(
                    [
                        error(net, *[x[i : i + 32] for x in fields])
                        for i in range(0, len(samples), 32)
                    ]
                )
            )
        )

    before = loss_on_train()
    steps = 480
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.001, steps, end=0.00005), weight_decay=0.002
    )
    grad = nn.value_and_grad(net, error)
    for i in range(steps):
        ids = mx.array(rng.integers(len(samples), size=16, dtype="i"))
        update(net, opt, grad, [x[ids] for x in fields])
    warm = loss_on_train()
    print(model, clip, "train", before, warm, time.monotonic() - start, flush=True)
    if not 0 < warm < before:
        raise ValueError("No warmup improvement")
    net.save_weights(str(folder / "warm.safetensors"))
    decoder = decoder_for(model, weights)
    mu, sigma = mx.array(mean), mx.array(scale)

    def objective(net, a, b, g, target, photo):
        pred = net(a, b, g)
        e = decoder(pred * sigma + mu)[..., :3] - photo
        edges = mx.mean(mx.abs(e[:, 1:] - e[:, :-1])) + mx.mean(
            mx.abs(e[:, :, 1:] - e[:, :, :-1])
        )
        return mx.mean(mx.abs(e)) + 0.6 * edges + 0.12 * mx.mean(mx.abs(pred - target))

    grad = nn.value_and_grad(net, objective)
    refine = 32
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(0.00008, refine, end=0.000005),
        weight_decay=0.002,
    )
    log = []
    for t in range(refine):
        i = int(rng.integers(len(samples) // len(keys))) * len(keys) + t % len(keys)
        photo = comp.png(root / "crops" / (data.name(samples[i][2]) + ".png"))
        target = mx.array(photo[None, ..., :3].astype("f") / 255)
        value, norm = update(net, opt, grad, [*[x[i : i + 1] for x in fields], target])
        log.append([i, value, norm])
        if (t + 1) % 8 == 0:
            print(
                model,
                clip,
                "decoder",
                t + 1,
                value,
                time.monotonic() - start,
                flush=True,
            )
    net.save_weights(str(folder / "net.safetensors"))
    hashes = {
        f: digest(folder / f)
        for f in ("norm.npz", "warm.safetensors", "net.safetensors")
    }
    if hashes["warm.safetensors"] == hashes["net.safetensors"]:
        raise ValueError("No decoder update")
    report = dict(
        model=model,
        clip=clip,
        seed=SEED,
        groups={str(k): len(groups[k]) for k in keys},
        observations=sorted(frames),
        samples=[[data.name(r) for r in s] for s in samples],
        latent_steps=steps,
        train_error=[before, warm, loss_on_train()],
        updates=log,
        hashes=hashes,
        seconds=time.monotonic() - start,
    )
    comp.save_json(folder / "fit.json", report)
    print(model, clip, "finished", report["train_error"], report["seconds"], flush=True)


def load(root, model, clip):
    folder = root / model / f"from{clip}"
    report = json.loads((folder / "fit.json").read_text())
    if (
        report["model"] != model
        or report["clip"] != clip
        or any(
            digest(folder / f) != report["hashes"][f]
            for f in ("net.safetensors", "norm.npz")
        )
    ):
        raise ValueError("Wrong training split or corrupted checkpoint")
    net = Memory(comp.CHANNELS[model])
    net.load_weights(str(folder / "net.safetensors"))
    with np.load(folder / "norm.npz") as z:
        return net, z["mean"], z["scale"]


def run(net, mean, scale, rows, reader, ablate=False):
    a, b, _ = data.sequence(rows)
    last = reader(b)
    first = last if ablate else reader(a)
    args = [(first - mean) / scale, (last - mean) / scale, cues(rows)]
    return np.asarray(net(*[mx.array(x[None]) for x in args]))[0] * scale + mean


def predict(root, model, clip):
    net, mean, scale = load(root, model, clip)
    path = root / model / "pred"
    path.mkdir(exist_ok=True)
    for case, rows in data.events(43 - clip).items():

        def read(r):
            return latent(root, model, r)

        for suffix, ablate in [("net", False), ("off", True)]:
            pred = run(net, mean, scale, rows, read, ablate)
            save_z(path / f"{case}_{suffix}.f32", pred)
        if case in data.TURNS:
            hold = data.hold_angle(rows)
            if choose_memory(hold) != choose_memory(rows):
                raise ValueError("Skip changed")
            save_z(path / f"{case}_hold.f32", run(net, mean, scale, hold, read))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "predict"])
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=comp.CHANNELS)
    p.add_argument("train_clip", type=int, choices=data.CLIPS)
    p.add_argument("--weights", type=Path)
    args = p.parse_args()
    if args.mode == "fit":
        if args.weights is None:
            p.error("fit requires --weights")
        train(args.root, args.model, args.train_clip, args.weights)
    else:
        predict(args.root, args.model, args.train_clip)
