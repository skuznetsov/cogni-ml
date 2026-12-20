"""Learn a bounded dense correction to a geometry-only wrist proposal.

Only training calls read cuff labels and Qwen FFN tensors. Preview takes an
already registered source, the command and one network without the FFN head.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from qwen_image21_scene_draft import TRAIN, View, poses, smooth

LAYERS = (15, 28, 29, 30)
SEEDS = (1729, 2903, 4211)
VARIANTS = ("plain", "ffn", "shuffled")
STEPS = 360


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.SiLU(),
    )


class Draft(nn.Module):
    def __init__(self, training_head=True):
        super().__init__()
        self.fine = block(13, 12)
        self.mid = block(12, 16)
        self.low = block(16, 24)
        self.up = block(40, 16)
        self.flow = nn.Sequential(block(28, 12), nn.Conv2d(12, 2, 1))
        self.teacher = nn.Conv2d(16, 256, 1) if training_head else None

    def forward(self, x):
        a = self.fine(x)
        b = self.mid(F.avg_pool2d(a, 2))
        c = self.low(F.avg_pool2d(b, 2))
        u = self.up(
            torch.cat(
                (
                    b,
                    F.interpolate(
                        c, scale_factor=2, mode="bilinear", align_corners=False
                    ),
                ),
                1,
            )
        )
        y = self.flow(
            torch.cat(
                (
                    a,
                    F.interpolate(
                        u, scale_factor=2, mode="bilinear", align_corners=False
                    ),
                ),
                1,
            )
        )
        return torch.tanh(y), self.teacher(u) if self.teacher is not None else None


def canonical(a, side):
    return a[:, ::side].copy()


def encode_command(view, angle):
    side = view.side
    sign = np.array([side, 1], np.float32)
    t = np.deg2rad(np.float32(angle * side))
    coarse = view.field(angle)
    rel = (view.grid - view.guess) * sign
    palm = (view.grid - view.palm) * sign
    # A zero gesture is exactly a no-op. Corrections cannot move the sleeve
    # outside the cuff interval or divert a finger without a command.
    strength = (np.sin(t) * 14 * smooth((rel[..., 0] + 19) / 12))[..., None]
    data = np.concatenate(
        (
            view.features,
            view.mask[view.y, view.x, None],
            rel / 32,
            palm / 32,
            coarse * sign / 24,
            np.broadcast_to([np.sin(t), np.cos(t)], (64, 64, 2)),
        ),
        axis=2,
    )
    low = canonical(data, side).reshape(32, 2, 32, 2, -1).mean(axis=(1, 3))
    return torch.from_numpy(low.transpose(2, 0, 1).copy()), coarse, strength * sign


def load_teacher(folder, key):
    record = json.loads((folder / f"{key}.json").read_text())
    if (
        record["shape"] != [16, 16, 64]
        or record["layout"] != "HWC"
        or record["dtype"] != "float32-le"
        or record["duplicate"] != (key == "identity")
        or record["sigma"] != 0.35
        or [m["layer"] for m in record["layers"]] != list(LAYERS)
    ):
        raise ValueError("unexpected FFN capture")
    data = np.concatenate(
        [
            np.fromfile(folder / f"{key}.layer{i}.f32", "<f4").reshape(16, 16, 64)
            for i in LAYERS
        ],
        axis=-1,
    )
    nonzero = np.any(data.reshape(16, 16, len(LAYERS), 64), axis=(0, 1, 3))
    if not np.isfinite(data).all() or (nonzero != (key != "identity")).any():
        raise ValueError(f"invalid teacher {key}")
    return torch.from_numpy(data.transpose(2, 0, 1).copy())


def samples(cache, rows):
    data = []
    current = None
    for row in rows:
        if row["split"] != "train" or not row["id"].startswith("ninja21_"):
            raise ValueError("held-out example in training")
        if current != row["id"]:
            current = row["id"]
            view = View(cache, current, row["elbow"], row["palm"])
        x, coarse, scale = encode_command(view, row["angle"])
        target = view.field(row["angle"], row["pivot"])
        # The flow loss sees dense inverse maps, including off-object context.
        # Give visible hand support more weight than empty background.
        weight = 0.15 + view.region[view.y, view.x].astype(np.float32)
        loss_fields = [
            torch.from_numpy(canonical(z, view.side).transpose(2, 0, 1).copy())
            for z in (scale, target - coarse, weight[..., None])
        ]
        data.append((x, *loss_fields))
    return tuple(torch.stack(s) for s in zip(*data))


def teacher_batch(folder, rows):
    load_teacher(folder, "identity")
    y = torch.stack([load_teacher(folder, r["key"]) for r in rows])
    rms = y.square().mean((0, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
    return y / rms


def shuffle_order(n):
    """Derange commands inside each view, keeping appearance and energy."""
    rng = torch.Generator().manual_seed(911)
    order = torch.arange(n).reshape(-1, len(TRAIN))
    for block in order:
        perm = torch.randperm(len(TRAIN), generator=rng)
        block[perm] = block[perm.roll(1)]
    return order.flatten()


def fit(data, teacher, variant, seed, steps=STEPS):
    torch.manual_seed(seed)
    model = Draft()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    gen = torch.Generator().manual_seed(seed + 1)
    n = len(data[0])
    if variant == "shuffled":
        teacher = teacher[shuffle_order(n)]
    trace = []
    for step in range(steps):
        idx = torch.randperm(n, generator=gen)[:8]
        x, scale, delta, w = (a[idx] for a in data)
        pred, aux = model(x)
        residual = (
            F.interpolate(pred, size=64, mode="bilinear", align_corners=False) * scale
        )
        flow_loss = (
            F.smooth_l1_loss(residual, delta, reduction="none") * w
        ).mean() / w.mean()
        ffn_loss = (
            F.mse_loss(aux, teacher[idx])
            if variant != "plain"
            else flow_loss.new_zeros(())
        )
        loss = flow_loss + 0.35 * ffn_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (0, steps // 2, steps - 1):
            trace.append(
                dict(
                    step=step + 1,
                    flow=float(flow_loss.detach()),
                    aux=float(ffn_loss.detach()),
                )
            )
    # Quantify how much of the target the discarded head actually fit.
    # A useful pose retrieval signal in the teacher can still be missed here.
    if variant != "plain":
        with torch.inference_mode():
            _, output = model(data[0])
            trace[-1]["full_train_aux_mse"] = F.mse_loss(output, teacher).item()
            trace[-1]["zero_aux_mse"] = teacher.square().mean().item()
    return {
        k: v for k, v in model.state_dict().items() if not k.startswith("teacher.")
    }, trace


def train(cache, root, rows, variants):
    data = samples(cache, rows)
    teacher = None
    folder = root / "nets"
    folder.mkdir(exist_ok=True)
    for variant in variants:
        if variant != "plain" and teacher is None:
            teacher = teacher_batch(root / "teacher" / "deltas", rows)
        for seed in SEEDS:
            t = time.perf_counter()
            weights, trace = fit(data, teacher, variant, seed)
            stats = dict(
                seed=seed,
                variant=variant,
                steps=STEPS,
                trace=trace,
                seconds=time.perf_counter() - t,
                parameters=sum(v.numel() for v in weights.values()),
            )
            print(stats, flush=True)
            save_file(weights, str(folder / f"{variant}-{seed}.safetensors"))
            (folder / f"{variant}-{seed}.json").write_text(
                json.dumps(stats, indent=2) + "\n"
            )


@torch.inference_mode()
def predict(model, view, angle):
    x, coarse, scale = encode_command(view, angle)
    start = time.perf_counter()
    y, _ = model(x[None])
    y = F.interpolate(y, size=64, mode="bilinear", align_corners=False)
    residual = y[0].numpy().transpose(1, 2, 0)
    ms = (time.perf_counter() - start) * 1000
    return coarse + canonical(residual, view.side) * scale, ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = [r for r in poses() if r["split"] == "train"]
    train(args.cache, args.root, rows, args.variants)


if __name__ == "__main__":
    main()
