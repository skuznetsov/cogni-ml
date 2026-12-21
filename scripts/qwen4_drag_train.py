"""Offline, click-conditioned motion fields from frozen native Qwen 4 Vision taps."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from qwen4_drag_scenes import CATEGORIES, make_scene

LABELS = ("point", "drag", "flow", "object_mask", "anchor_mask")
SEED = 1926


def load_tap(path):
    if path.stat().st_size != 1024 * 1152 * 4:
        raise ValueError(f"unexpected tap length {path}")
    x = np.fromfile(path, dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError(f"nonfinite tap {path}")
    return x.reshape(16, 16, 2, 2, 1152).transpose(0, 2, 1, 3, 4).reshape(1024, 1152)


def prepare(root, vision, model):
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    labels = {key: [] for key in LABELS}
    rows = []
    families = {s: set() for s in ("train", "val", "test")}
    for split, count in (("train", 144), ("val", 18), ("test", 24)):
        for index in range(count):
            for category in CATEGORIES:
                case = make_scene(category, split, index)
                name = f"{split}-{category}-{index:03}"
                path = images / f"{name}.png"
                if not cv2.imwrite(str(path), case["image"][:, :, ::-1]):
                    raise OSError(path)
                for key in LABELS:
                    labels[key].append(case[key])
                rows.append(
                    dict(
                        id=name,
                        pose=str(path),
                        template=case["template"],
                        category=category,
                        split=split,
                    )
                )
                families[split].add((category, case["template"]))
    if (families["train"] | families["val"]) & families["test"]:
        raise ValueError("test template leakage")
    np.savez(root / "labels.npz", **labels)
    inputs = root / "images.json"
    inputs.write_text(json.dumps(rows, indent=2))
    print(
        f"Prepared {len(rows)} images, {len(families['test'])} unseen families",
        flush=True,
    )
    with (root / "vision.jsonl").open("w") as out:
        subprocess.run(
            [vision, model, inputs, root / "taps", "--stop-at", "5"],
            stdout=out,
            check=True,
        )
    timings = [json.loads(s) for s in (root / "vision.jsonl").read_text().splitlines()][
        1:
    ]
    if [t["id"] for t in timings] != [r["id"] for r in rows] or any(
        t["grid"] != [32, 32] for t in timings
    ):
        raise ValueError("vision extraction incomplete or unexpected grid")


def unit_tokens(x):
    x = x - x.mean(0)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def compact(x, basis):
    tokens = unit_tokens(x)
    y = (tokens @ basis).reshape(32, 32, -1)
    z = tokens.reshape(32, 32, -1)
    # Local contrast across patch boundaries. Never wrap opposite edges.
    vertical = np.einsum("ijk,ijk->ij", z[1:], z[:-1])
    horizontal = np.einsum("ijk,ijk->ij", z[:, 1:], z[:, :-1])
    neighbors = np.stack(
        [
            np.pad(vertical, ((1, 0), (0, 0))),
            np.pad(vertical, ((0, 1), (0, 0))),
            np.pad(horizontal, ((0, 0), (1, 0))),
            np.pad(horizontal, ((0, 0), (0, 1))),
        ],
        axis=-1,
    )
    return np.concatenate((y * 4, neighbors), axis=-1).transpose(2, 0, 1).copy()


def stats(ms):
    return dict(
        min_ms=float(np.min(ms)),
        median_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        count=len(ms),
    )


def relative(x):
    """Replace absolute channels by local cosine similarities at two scales."""
    z = unit_tokens(x).reshape(32, 32, -1)
    padded = np.pad(z, ((4, 4), (4, 4), (0, 0)))
    shifts = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if i or j]
    shifts.extend([(4, 0), (-4, 0), (0, 4), (0, -4)])
    return np.stack(
        [
            np.einsum("ijk,ijk->ij", z, padded[4 + i : 36 + i, 4 + j : 36 + j])
            for i, j in shifts
        ]
    )


def project(root, relations=False):
    rows = json.loads((root / "images.json").read_text())

    def read(row):
        return load_tap(root / "taps" / (row["id"] + ".layer5.f32"))

    if not relations:
        rng = np.random.default_rng(SEED)
        sample = np.concatenate(
            [
                unit_tokens(read(r))[rng.choice(1024, 24, replace=False)]
                for r in rows
                if r["split"] == "train"
            ]
        )
        eig, vec = np.linalg.eigh(sample.T @ sample)
        basis = vec[:, -24:].copy()
        np.save(root / "basis.npy", basis)
    data, ms = [], []
    for row in rows:
        x = read(row)
        start = perf_counter()
        data.append(relative(x) if relations else compact(x, basis))
        ms.append(1000 * (perf_counter() - start))
    np.save(root / "features.npy", np.stack(data))
    report = {
        "relations": relations,
        "energy_retained": None if relations else float(eig[-24:].sum() / eig.sum()),
        "compact": stats(ms[4:]),
    }
    (root / "project.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


def representation(root):
    """The same 28-channel tensor shape can denote incompatible feature spaces."""
    if json.loads((root / "project.json").read_text())["relations"]:
        return "relative-28"
    return "pca-24-" + hashlib.sha256((root / "basis.npy").read_bytes()).hexdigest()


def fit(root, epochs, device):
    import torch
    from qwen4_drag_field import MotionField, drag_field, masked_mean, objective

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = MotionField().to(device)
    mode = representation(root)
    rows = json.loads((root / "images.json").read_text())
    labels = np.load(root / "labels.npz")
    # Two gestures use the same cached click, both contribute to each update.
    if not np.array_equal(labels["point"][:, ::2], labels["point"][:, 1::2]):
        raise ValueError("expected paired clicks")

    def tensor(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=device
        )

    def data(split):
        choose = np.array([r["split"] == split for r in rows])
        features = np.load(root / "features.npy", mmap_mode="r")[choose]
        return (
            tensor(features),
            tensor(labels["point"][choose, ::2]),
            tensor(labels["drag"][choose].reshape(-1, 2, 2, 2)),
            tensor(
                labels["flow"][choose]
                .reshape(-1, 2, 2, 32, 32, 2)
                .transpose(0, 1, 2, 5, 3, 4)
            ),
            tensor(labels["object_mask"][choose]),
            tensor(labels["anchor_mask"][choose]),
        )

    def batches(dataset, training):
        features, points, drag, flow, obj, anchor = dataset
        items = np.arange(2 * len(features))
        if training:
            rng.shuffle(items)
        for start in range(0, len(items), 32):
            idx = torch.as_tensor(items[start : start + 32], device=device)
            frame, k = idx // 2, idx % 2
            coeff, logits = net(features[frame], points[frame, k])
            yield (
                drag_field(coeff, drag[frame, k]),
                logits,
                flow[frame, k],
                obj[frame],
                anchor[frame],
            )

    train, val = data("train"), data("val")
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00012
    )
    best = float("inf")
    start = perf_counter()
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for batch in batches(train, True):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(*batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        net.eval()
        with torch.inference_mode():
            metrics = []
            for pred, _, truth, obj, anchor in batches(val, False):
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
            if score < best:
                best = score
                torch.save(
                    {
                        "epoch": epoch,
                        "representation": mode,
                        "state": {k: v.cpu() for k, v in net.state_dict().items()},
                    },
                    root / "motion.pt",
                )
            row = dict(
                epoch=epoch,
                train_loss=float(torch.stack(losses).mean()),
                val_px=errors.tolist(),
                score=score,
                best=best,
                seconds=perf_counter() - start,
            )
            history.append(row)
            print(json.dumps(row), flush=True)
    (root / "history.json").write_text(json.dumps(history, indent=2))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    scan = actions.add_parser("prepare")
    scan.add_argument("vision", type=Path)
    scan.add_argument("model", type=Path)
    actions.add_parser("project").add_argument("--relations", action="store_true")
    train = actions.add_parser("fit")
    train.add_argument("--epochs", type=int, default=36)
    train.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root, args.vision.resolve(), args.model.resolve())
    elif args.action == "project":
        project(root, args.relations)
    else:
        if args.epochs < 1:
            parser.error("epochs must be positive")
        fit(root, args.epochs, args.device)


if __name__ == "__main__":
    cli()
