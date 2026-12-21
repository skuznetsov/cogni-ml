"""Train typed graph and matched self-only control on new synthetic scenes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from qwen4_drag_field import drag_field, masked_mean
from qwen4_drag_graph import edge_loss
from qwen4_drag_graph_data import edges
from qwen4_drag_kin import ACTIVE, JointGraph, joint_targets
from qwen4_drag_kin_data import masses
from qwen4_drag_kin_solver import solve

SEED = 1926


def training_data(root, device):
    rows = json.loads((root / "images.json").read_text())
    with np.load(root / "labels.npz") as z:
        kind, points, ids, joints = (
            z[k] for k in ("kind", "point", "part_ids", "joints")
        )
    mobile = (ids == 1) | (ids == 2)
    anchor = ids == 20
    edge, cut = edges(ids, mobile | anchor, anchor)
    rng = np.random.default_rng(SEED)
    theta = rng.uniform(0, np.pi * 2, (len(kind), 2, 2))
    drag = (
        np.stack((np.cos(theta), np.sin(theta)), -1)
        * rng.uniform(36, 81, theta.shape + (1,))
    ).astype(np.float32)
    flow = np.stack(
        [
            [[solve(k, j, w, p, d) for d in ds] for p, ds in zip(ps, v)]
            for k, j, w, ps, v in zip(kind, joints, masses(ids), points, drag)
        ]
    )
    parts = np.where(mobile, ids, 0)
    arrays = (
        np.load(root / "features.npy"),
        points,
        kind,
        parts,
        anchor,
        edge,
        cut,
        joint_targets(joints),
        ACTIVE[kind],
        drag,
        flow.transpose(0, 1, 2, 5, 3, 4),
    )
    data = tuple(
        torch.as_tensor(
            np.ascontiguousarray(x),
            device=device,
            dtype=torch.long if i in (2, 3) else torch.float32,
        )
        for i, x in enumerate(arrays)
    )
    splits = [
        np.flatnonzero([row["split"] == s for row in rows]) for s in ("train", "val")
    ]
    if [len(x) for x in splits] not in ([768, 96], [1536, 192]) or len(rows) != len(
        kind
    ):
        raise ValueError("invalid split")
    return data, splits


def losses(net, mode, d, i, j):
    x, points, kind, parts, anchor, edge, cut, heat, active, drag, flow = d
    cache = net.encode(x[i])
    cls, mask, landmarks, direct = net.click(cache, points[i, j], mode)
    cls_loss = F.cross_entropy(cls, kind[i])
    target = parts[i]
    mobile = (target > 0).float()
    fixed = anchor[i]
    bg = 1 - mobile - fixed
    ce = F.cross_entropy(mask, target, reduction="none")
    assignment = (
        masked_mean(ce, mobile) + 0.5 * masked_mean(ce, fixed) + masked_mean(ce, bg)
    ).mean()
    nll = -(landmarks.flatten(2).log_softmax(-1) * heat[i].flatten(2)).sum(-1)
    joint = ((nll * active[i]).sum(1) / active[i].sum(1).clamp_min(1)).mean()
    pred = drag_field(net.direct(mask, direct), drag[i, j])
    err = ((pred - flow[i, j]) / 64).square().sum(2).mean(1)
    motion = (
        masked_mean(err, mobile)
        + 2 * masked_mean(err, fixed)
        + 3 * masked_mean(err, bg)
    ).mean()
    edges = edge_loss(cache[1], edge[i], cut[i])
    return torch.stack((cls_loss, assignment, joint, motion, edges))


def fit(root, output, data, splits, mode, epochs, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = JointGraph().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    weights = torch.tensor([0.6, 1.0, 0.75, 1.0, 0.08], device=device)
    signature = (root / "representation.txt").read_text()
    start = perf_counter()
    best = np.inf
    with (output / (mode + ".jsonl")).open("w") as fp:
        for epoch in range(1, epochs + 1):
            for train, subset in zip((True, False), splits):
                net.train(train)
                samples = (subset[:, None] * 2 + np.arange(2)).ravel()
                if train:
                    rng.shuffle(samples)
                values = []
                with torch.set_grad_enabled(train):
                    for batch in samples.reshape(-1, 48):
                        i = torch.as_tensor(batch // 2, device=device)
                        j = torch.as_tensor(batch % 2, device=device)
                        if train:
                            opt.zero_grad(set_to_none=True)
                        terms = losses(net, mode, data, i, j)
                        if train:
                            (terms * weights).sum().backward()
                            opt.step()
                        values.append(terms.detach())
                avg = torch.stack(values).mean(0)
                if train:
                    train_loss = float((avg * weights).sum())
            schedule.step()
            score = float((avg * weights).sum())
            if not np.isfinite(score):
                raise ValueError("nonfinite validation loss")
            if score < best:
                best = score
                torch.save(
                    dict(
                        weights=net.state_dict(),
                        mode=mode,
                        epoch=epoch,
                        validation=score,
                        seed=seed,
                        representation=signature,
                    ),
                    output / (mode + ".pt"),
                )
            line = json.dumps(
                dict(
                    mode=mode,
                    epoch=epoch,
                    seconds=round(perf_counter() - start, 3),
                    train=train_loss,
                    val=score,
                    best=best,
                    terms=avg.cpu().tolist(),
                )
            )
            print(line, file=fp, flush=True)
            print(line, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--device", default="mps")
    parser.add_argument(
        "--modes", nargs="+", choices=("graph", "self"), default=["graph", "self"]
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    dataset, indices = training_data(args.root, args.device)
    output = args.output or args.root
    output.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        fit(
            args.root,
            output,
            dataset,
            indices,
            mode,
            args.epochs,
            args.device,
            args.seed,
        )
