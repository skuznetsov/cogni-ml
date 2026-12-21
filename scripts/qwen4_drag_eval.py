"""Evaluate frozen motion readout on unseen templates and optional Scene Lab views."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from qwen4_drag_field import MotionField, drag_field
from qwen4_drag_train import LABELS, compact, load_tap, relative, representation, stats
from qwen4_drag_transfer import transfer_cases


def subset(root, split):
    rows = json.loads((root / "images.json").read_text())
    indices = [i for i, row in enumerate(rows) if row["split"] == split]
    with np.load(root / "labels.npz") as z:
        data = {k: z[k][indices] for k in LABELS}
    data["features"] = np.load(root / "features.npy", mmap_mode="r")[indices]
    return [rows[i] for i in indices], data


def transfer(root, previous):
    cases = list(transfer_cases(previous))
    relations = json.loads((root / "project.json").read_text()).get("relations", False)
    basis = None if relations else np.load(root / "basis.npy")
    taps = {c["tap_path"] for c in cases}
    features = {
        p: relative(load_tap(p)) if relations else compact(load_tap(p), basis)
        for p in taps
    }
    data = {k: np.stack([c[k] for c in cases]) for k in LABELS}
    data["features"] = np.stack([features[c["tap_path"]] for c in cases])
    return [
        dict(
            id=c["id"],
            category=c["category"],
            template=c["template"],
            pose=str(c["image_path"]),
        )
        for c in cases
    ], data


def gaussian(d, sigma):
    xy = np.stack(
        np.meshgrid(np.arange(32) * 16 + 7.5, np.arange(32) * 16 + 7.5), axis=-1
    )
    dist2 = np.square(xy - d["point"][:, :, None, None, :]).sum(-1, keepdims=True)
    return np.exp(-dist2 / (2 * sigma**2)) * d["drag"][:, :, None, None, :]


def errors(d, pred):
    """Equal weight per gesture, regardless of the area of the grabbed object."""
    if pred.shape != d["flow"].shape or not np.isfinite(pred).all():
        raise ValueError("invalid field")
    err = np.linalg.norm(pred - d["flow"], axis=-1)
    obj, anchor = d["object_mask"], d["anchor_mask"]

    def avg(values, mask):
        return (values * mask[:, None]).sum((2, 3)) / np.maximum(1, mask.sum((1, 2)))[
            :, None
        ]

    x, y = (d["point"] // 16).astype(int).transpose(2, 0, 1)
    return dict(
        mobile=avg(err, obj & ~anchor),
        anchor=avg(err, anchor),
        background=avg(err, ~obj),
        bg_over_1=avg(err > 1, ~obj),
        click=err[np.arange(len(x))[:, None], np.arange(x.shape[1]), y, x],
    )


def val_width(val):
    def score(sigma):
        e = errors(val, gaussian(val, sigma))
        return float((e["mobile"] + 0.5 * e["anchor"] + 2 * e["background"]).mean())

    return min([16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256], key=score)


def predict(net, features, points, drags):
    outputs, gates, predicted = [], [], []
    for j in range(points.shape[1]):
        raw, logits = net.response(features, points[:, j])
        outputs.append(drag_field(raw, drags[:, j : j + 1])[:, 0].permute(0, 2, 3, 1))
        gate = logits.sigmoid()
        gates.append(gate)
        cached = raw * gate[:, None, None]
        predicted.append(
            drag_field(cached, drags[:, j : j + 1])[:, 0].permute(0, 2, 3, 1)
        )
    response = torch.stack(outputs, dim=1).numpy()
    gate = torch.stack(gates, dim=1).numpy()[..., None]
    return torch.stack(predicted, dim=1).numpy(), response, gate


def compare(net, rows, d, sigma):
    features, points, drags = (
        torch.from_numpy(d[k]) for k in ("features", "point", "drag")
    )
    cat = np.array([r["category"] for r in rows])
    shuffled = np.empty(len(rows), dtype=int)
    for name in np.unique(cat):
        idx = np.flatnonzero(cat == name)
        shuffled[idx] = np.roll(idx, 1)
    pred, raw, gate = predict(net, features, points, drags)
    mobile = (d["object_mask"] & ~d["anchor_mask"])[:, None, :, :, None]
    # Oracle controls change one signal at a time, never the deployed readout.
    overlap = ((gate > 0.5) & mobile).sum((2, 3, 4)) / ((gate > 0.5) | mobile).sum(
        (2, 3, 4)
    )
    fields = {
        "network": pred,
        "no_motion": np.zeros_like(pred),
        "gaussian": gaussian(d, sigma),
        "oracle_mask_rigid": mobile * d["drag"][:, :, None, None, :],
        "other_image": predict(net, features[shuffled], points, drags)[0],
        "other_point": predict(net, features, points.roll(2, 1), drags)[0],
        "oracle_mask_response": mobile * raw,
        "learned_mask_rigid": gate * d["drag"][:, :, None, None, :],
    }
    metrics = {name: errors(d, field) for name, field in fields.items()}
    summary = {}
    for name in ["all", *np.unique(cat)]:
        use = cat == name if name != "all" else np.ones(len(cat), dtype=bool)
        stats_by_method = {}
        for method, values in metrics.items():
            m = {k: float(v[use].mean()) for k, v in values.items()}
            anchored = use & d["anchor_mask"].any((1, 2))
            m["anchor"] = (
                float(values["anchor"][anchored].mean()) if anchored.any() else None
            )
            m["p95_mobile"] = float(np.percentile(values["mobile"][use], 95))
            stats_by_method[method] = m
        summary[name] = dict(
            gate_iou=float(overlap[use].mean()),
            gestures=int(use.sum() * points.shape[1]),
            methods=stats_by_method,
        )
    return summary, pred, metrics


def benchmark(net, test):
    features, points, drags = (
        torch.from_numpy(test[k]) for k in ("features", "point", "drag")
    )
    clicks, updates = [], []
    for i in range(-16, len(features) * 4):
        frame, gesture = divmod(i % (len(features) * 4), 4)
        f, p, d = (
            features[frame : frame + 1],
            points[frame : frame + 1, gesture],
            drags[frame : frame + 1, gesture : gesture + 1],
        )
        t0 = perf_counter_ns()
        coeff, _ = net(f, p)
        t1 = perf_counter_ns()
        drag_field(coeff, d)
        t2 = perf_counter_ns()
        if i >= 0:
            clicks.append((t1 - t0) / 1e6)
            updates.append((t2 - t1) / 1e6)
    return {
        "new_click": stats(clicks),
        "cached_drag": stats(updates),
        "click_plus_drag": stats(np.add(clicks, updates)),
    }


def examples(net, rows, d, pred):
    used = set()
    for i, row in enumerate(rows):
        key = (row["category"], row["template"])
        if key in used:
            continue
        used.add(key)
        transfer_view = key[0].startswith("transfer_")
        for j in (0, 1):
            coeff, _ = net(
                torch.from_numpy(d["features"][i : i + 1]),
                torch.from_numpy(d["point"][i : i + 1, j]),
            )
            # The browser evaluates the same response as the one-click CPU path.
            cached = (
                drag_field(coeff, torch.from_numpy(d["drag"][i : i + 1, j : j + 1]))[
                    0, 0
                ]
                .permute(1, 2, 0)
                .numpy()
            )
            np.testing.assert_allclose(cached, pred[i, j], atol=0.002, rtol=1e-4)
            yield dict(
                id=f"{row['id']}-{j}",
                category="transfer" if transfer_view else key[0],
                template=key[1],
                image=row["pose"],
                description="Only visible cells are scored."
                if transfer_view
                else "Held-out shape. Two drag directions from the same point.",
                **{k: d[k][i, j].tolist() for k in ("point", "drag", "flow")},
                **{
                    k: d[k][i].astype(int).tolist()
                    for k in ("object_mask", "anchor_mask")
                },
                coefficients=coeff[0].permute(0, 2, 3, 1).tolist(),
                predicted=cached.tolist(),
            )


@torch.inference_mode()
def evaluate(root, previous=None):
    torch.set_num_threads(1)
    ckpt = torch.load(root / "motion.pt", map_location="cpu", weights_only=True)
    if ckpt["representation"] != representation(root):
        raise ValueError("checkpoint and feature representation do not match")
    net = MotionField().eval()
    net.load_state_dict(ckpt["state"])
    sigma = val_width(subset(root, "val")[1])
    timings = [json.loads(s) for s in (root / "vision.jsonl").read_text().splitlines()]
    warm = timings[5:]
    rows, test = subset(root, "test")
    result = dict(
        epoch=ckpt["epoch"],
        parameters=sum(p.numel() for p in net.parameters()),
        sigma=sigma,
        load=timings[0],
        vision=stats([r["png_ms"] + r["encode_ms"] for r in warm]),
        gpu=stats([r["gpu_ms"] for r in warm]),
        projection=json.loads((root / "project.json").read_text()),
        cpu_one_thread=benchmark(net, test),
    )
    views = []
    for section in ("test", "transfer"):
        if section == "transfer":
            if previous is None:
                break
            rows, test = transfer(root, previous)
        result[section], pred, metrics = compare(net, rows, test, sigma)
        np.savez(
            root / f"{section}-results.npz",
            ids=[r["id"] for r in rows],
            pred=pred,
            **{
                f"{k}_{m}": v
                for k, method in metrics.items()
                for m, v in method.items()
            },
        )
        views.extend(examples(net, rows, test, pred))
    (root / "gallery.json").write_text(
        json.dumps(dict(examples=views), allow_nan=False)
    )
    (root / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result["cpu_one_thread"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--transfer", type=Path)
    args = cli.parse_args()
    evaluate(args.root, args.transfer)
