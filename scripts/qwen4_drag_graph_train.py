"""Train matched graph and self-only drag heads, selecting only on validation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from qwen4_drag_eval import subset
from qwen4_drag_field import drag_field, masked_mean, objective
from qwen4_drag_graph import GraphField, edge_loss
from qwen4_drag_graph_data import edges, original_parts
from qwen4_drag_train import SEED, representation


def data(base, root, split, device):
    _, d = subset(base, split)
    ids = original_parts(base, root, split)
    obj, anchor = d["object_mask"], d["anchor_mask"]
    label, cut = edges(ids, obj, anchor)
    if not np.array_equal(d["point"][:, ::2], d["point"][:, 1::2]):
        raise ValueError("expected paired clicks")
    return tuple(
        torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device)
        for v in (
            d["features"],
            d["point"][:, ::2],
            d["drag"].reshape(-1, 2, 2, 2),
            d["flow"].reshape(-1, 2, 2, 32, 32, 2).transpose(0, 1, 2, 5, 3, 4),
            obj,
            anchor,
            label,
            cut,
        )
    )


def fit(base, root, name, mode, epochs, device, seed=SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GraphField().to(device)
    signature = representation(base)
    train, val = [data(base, root, split, device) for split in ("train", "val")]

    def batches(dataset):
        features, points, drag, flow, obj, anchor, label, cut = dataset
        items = np.arange(2 * len(features))
        if net.training:
            rng.shuffle(items)
        for start in range(0, len(items), 32):
            idx = torch.as_tensor(items[start : start + 32], device=device)
            i, j = idx // 2, idx % 2
            coeff, logits, edge = net(features[i], points[i, j], mode)
            yield (
                (drag_field(coeff, drag[i, j]), logits, flow[i, j], obj[i], anchor[i]),
                (edge, label[i], cut[i]),
            )

    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    best = float("inf")
    start = perf_counter()
    with (root / (name + ".jsonl")).open("w") as log:
        for epoch in range(1, epochs + 1):
            net.train()
            losses = []
            for field, edge in batches(train):
                opt.zero_grad(set_to_none=True)
                loss = objective(*field) + 0.06 * edge_loss(*edge)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            schedule.step()
            net.eval()
            with torch.inference_mode():
                metrics = []
                for (pred, _, truth, obj, anchor), _ in batches(val):
                    error = torch.linalg.vector_norm(pred - truth, dim=2).mean(1)
                    metrics.append(
                        torch.stack(
                            [
                                masked_mean(error, m)
                                for m in (obj - anchor, anchor, 1 - obj)
                            ],
                            dim=-1,
                        )
                    )
                errors = torch.cat(metrics).mean(0).cpu().numpy()
                score = float(errors @ [1, 0.5, 2])
                if not np.isfinite(score):
                    raise ValueError("nonfinite validation error")
                if score < best:
                    best = score
                    torch.save(
                        dict(
                            epoch=epoch,
                            mode=mode,
                            seed=seed,
                            representation=signature,
                            state={k: v.cpu() for k, v in net.state_dict().items()},
                        ),
                        root / (name + ".pt"),
                    )
                row = dict(
                    name=name,
                    epoch=epoch,
                    loss=float(torch.stack(losses).mean()),
                    val_px=errors.tolist(),
                    score=score,
                    best=best,
                    seconds=perf_counter() - start,
                )
                print(json.dumps(row), file=log, flush=True)
                if epoch == 1 or epoch % 6 == 0 or epoch == epochs:
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--prefix", default="")
    p.add_argument(
        "--variants",
        nargs="+",
        choices=["graph", "self", "rel_graph", "rel_self"],
        default=["graph", "self", "rel_graph", "rel_self"],
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    for variant in args.variants:
        base = args.base / "relations" if variant.startswith("rel_") else args.base
        fit(
            base,
            args.root,
            args.prefix + variant,
            variant.split("_")[-1],
            args.epochs,
            args.device,
            args.seed,
        )
