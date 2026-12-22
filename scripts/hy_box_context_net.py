"""Fit CPU context and pointwise predictors of projected appearance contamination."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import hy_box_marked_svd as svd
import hy_box_marked_transfer as transfer

GRID = (30, 9, 16)
RANK = 128
PAIRS = (
    ("blue-ring", "red-plus-flip", "red-plus"),
    ("opposite", "red-plus", "red-plus-flip"),
)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def neighbors(grid=GRID):
    """Clamped 3x3 spatial neighborhoods at previous, current and next time."""
    ids = np.arange(np.prod(grid)).reshape(grid)
    t, y, x = np.indices(grid)
    return np.stack(
        [
            ids[
                np.clip(t + dt, 0, grid[0] - 1),
                np.clip(y + dy, 0, grid[1] - 1),
                np.clip(x + dx, 0, grid[2] - 1),
            ].ravel()
            for dt in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ],
        axis=1,
    )


def pairs(states, basis):
    # Project before forming contrasts so inference uses the same representation.
    keys = {key for triple in PAIRS for key in triple}
    projected = {key: np.asarray(states[key] @ basis, dtype=np.float32) for key in keys}
    return [
        (projected[d], projected[x], projected[d] - projected[t]) for d, x, t in PAIRS
    ]


class ContextNet(nn.Module):
    def __init__(self, rank=RANK, width=32, hidden=64, pointwise=False):
        super().__init__()
        self.pointwise = pointwise
        self.embed = nn.Linear(2 * rank, width)
        self.hidden = nn.Linear(width * 27, hidden)
        self.output = nn.Linear(hidden, rank)
        self.skip = nn.Linear(2 * rank, rank)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, x, indices):
        center = x[indices[:, 13]]
        if self.pointwise:
            # Keep the same architecture and optimizer, with neighbors masked.
            local = torch.zeros(
                (len(indices), 27, self.embed.out_features), dtype=x.dtype
            )
            local[:, 13] = torch.nn.functional.silu(self.embed(center))
        else:
            local = torch.nn.functional.silu(self.embed(x[indices]))
        hidden = torch.nn.functional.silu(self.hidden(local.flatten(1)))
        return self.skip(center) + self.output(hidden)


def checked_inputs(d, x, rank=RANK, grid=GRID):
    expected = (int(np.prod(grid)), rank)
    if any(
        a.shape != expected or a.dtype != np.float32 or not np.isfinite(a).all()
        for a in (d, x)
    ):
        raise ValueError(f"Expected finite float32 arrays of shape {expected}")


def metrics(pred, truth):
    p, t = pred.astype(np.float64), truth.astype(np.float64)
    err = float(np.sum((p - t) ** 2))
    zero = float(np.sum(t**2))
    dot = float(np.sum(p * t))
    pe = float(np.sum(p**2))
    return dict(
        mse=err / t.size,
        zero_mse=zero / t.size,
        r2_vs_zero=1 - err / zero if zero else None,
        cosine=dot / (pe * zero) ** 0.5 if pe and zero else None,
    )


def fit(examples, *, pointwise=False, epochs=60, seed=0, grid=GRID, rank=RANK):
    if not examples or epochs < 1:
        raise ValueError("Expected training examples and positive epochs")
    for d, x, y in examples:
        checked_inputs(d, x, rank, grid)
        if y.shape != d.shape or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError("Invalid target")
    features = np.stack([np.concatenate((d, x), axis=1) for d, x, _ in examples])
    target = np.stack([y for _, _, y in examples])
    mean = features.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = features.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = np.maximum(scale, 1e-6)
    target_scale = max(float(np.sqrt(np.mean(target.astype(np.float64) ** 2))), 1e-6)
    features = torch.from_numpy((features - mean) / scale)
    target = torch.from_numpy(target / np.float32(target_scale))
    idx = torch.from_numpy(neighbors(grid))
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = ContextNet(rank=rank, pointwise=pointwise)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    n = len(examples) * len(idx)
    for _ in range(epochs):
        for batch in torch.randperm(n, generator=rng).split(256):
            example_ids = batch // len(idx)
            token_ids = batch % len(idx)
            # Gather from the same example without crossing scene boundaries.
            flat = features.flatten(0, 1)
            index = idx[token_ids] + example_ids[:, None] * len(idx)
            pred = net(flat, index)
            loss = (pred - target[example_ids, token_ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    arrays = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    arrays.update(
        mean=mean,
        scale=scale,
        target_scale=np.asarray(target_scale, dtype=np.float32),
        pointwise=np.asarray(pointwise),
    )
    return arrays


def predictor(arrays, *, grid=GRID, rank=RANK):
    pointwise = bool(arrays["pointwise"])
    net = ContextNet(rank=rank, pointwise=pointwise)
    net.load_state_dict(
        {k: torch.from_numpy(arrays[k].copy()) for k in net.state_dict()}, strict=True
    )
    net.eval()
    idx = torch.from_numpy(neighbors(grid))
    mean, scale = arrays["mean"], arrays["scale"]
    target_scale = float(arrays["target_scale"])

    def predict(d, x):
        checked_inputs(d, x, rank, grid)
        features = torch.from_numpy((np.concatenate((d, x), axis=1) - mean) / scale)
        with torch.no_grad():
            result = torch.cat(
                [net(features, indices) for indices in idx.split(256)], dim=0
            )
        return (result.numpy() * np.float32(target_scale)).astype(np.float32)

    return predict


def load_predictor(output_root, seed, basis, *, kind="context"):
    root = Path(output_root)
    meta = json.loads((root / f"{seed}.json").read_text())
    if (
        meta["seed"] != seed
        or meta["training"] != list(transfer.split(seed))
        or basis.shape != (2048, RANK)
        or basis.dtype != np.float32
        or digest(basis) != meta["basis_sha256"]
    ):
        raise ValueError("Predictor basis or fold mismatch")
    if kind not in ("context", "pointwise"):
        raise ValueError("Unknown predictor kind")
    path = root / f"{seed}-{kind}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["models"][kind]["sha256"]:
        raise ValueError("Predictor checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        return predictor(dict(data))


def run(basis_root, capture_root, output_root, seeds, epochs):
    output_root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    for seed in seeds:
        basis, record = transfer.load_basis(basis_root, seed)
        train = transfer.split(seed)
        examples = []
        sources = {}
        for s in train:
            folder = capture_root / f"seed{s}"
            factors = transfer.read(folder / "factors.json")
            original = transfer.read(basis_root / "blue" / folder.name / "run.json")
            red = transfer.read(basis_root / "red" / folder.name / "run.json")
            if (
                factors["sigma"] != original["sigmas"][2]
                or factors["x_sha256"]
                != original["arms"]["donor"]["steps"][1]["sha256"]
                or factors["history"]["blue-ring"] != original["history"]
                or factors["history"]["red-plus"] != red["history"]
            ):
                raise ValueError(
                    "Training examples must use the centered donor x3 and T0 histories"
                )
            states = svd.load_states(capture_root, s)
            examples.extend(pairs(states, basis))
            sources[s] = {
                key: factors["states"][key]
                for key in sorted({k for p in PAIRS for k in p})
            }
            del states
        meta = dict(
            seed=seed,
            training=list(train),
            basis_sha256=record["sha256"],
            training_states=sources,
            optimizer_seed=3903,
            epochs=epochs,
            models={},
        )
        for name in ("context", "pointwise"):
            arrays = fit(
                examples,
                pointwise=name == "pointwise",
                epochs=epochs,
                seed=meta["optimizer_seed"],
            )
            path = output_root / f"{seed}-{name}.npz"
            np.savez(path, **arrays)
            predict = predictor(arrays)
            meta["models"][name] = dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                training=[metrics(predict(d, x), y) for d, x, y in examples],
            )
        # The held-out seed is loaded only after both models have been fitted.
        states = svd.load_states(capture_root, seed)
        test = pairs(states, basis)
        del states
        for name in ("context", "pointwise"):
            predict = load_predictor_for_arrays(output_root / f"{seed}-{name}.npz")
            meta["models"][name]["held_out"] = [
                metrics(predict(d, x), y) for d, x, y in test
            ]
        (output_root / f"{seed}.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )
        print(seed, "context and pointwise evaluated", flush=True)


def load_predictor_for_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return predictor(dict(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basis_root", type=Path)
    parser.add_argument("capture_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        choices=transfer.model.SEEDS,
        default=transfer.model.SEEDS,
    )
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    run(args.basis_root, args.capture_root, args.output_root, args.seeds, args.epochs)
