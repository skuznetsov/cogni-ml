"""Compare frozen graph checkpoints, U-Nets and controls on identical gestures."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from qwen4_drag_eval import errors, gaussian, predict, subset, transfer, val_width
from qwen4_drag_field import MotionField, drag_field
from qwen4_drag_graph import GraphField
from qwen4_drag_graph_data import edges, original_parts
from qwen4_drag_transfer import transfer_cases
from qwen4_drag_train import LABELS, compact, load_tap, relative, representation, stats


def checkpoint(base, root, name):
    rel = name.startswith("rel_")
    source = base / "relations" if rel else base
    old = name in ("motion", "rel_motion")
    path = source / "motion.pt" if old else root / (name + ".pt")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["representation"] != representation(source):
        raise ValueError(f"incorrect token representation for {name}")
    net = MotionField() if old else GraphField()
    if not old and ck["mode"] != name.split("_")[-1]:
        raise ValueError(f"incorrect graph mode for {name}")
    net.load_state_dict(ck["state"])
    return net.eval(), dict(
        epoch=ck["epoch"],
        parameters=sum(p.numel() for p in net.parameters()),
        seed=ck.get("seed"),
    )


def dataset(base, root, previous, split):
    if split == "mechanisms":
        rows, d = subset(root, split)
        d["relative"] = np.load(root / "relative.npy")
        with np.load(root / "labels.npz") as z:
            part = z["part_ids"]
    else:

        def read(path):
            return (
                transfer(path, previous) if split == "transfer" else subset(path, split)
            )

        rows, d = read(base)
        alt_rows, alt = read(base / "relations")
        if rows != alt_rows or any(not np.array_equal(d[k], alt[k]) for k in LABELS):
            raise ValueError("mismatched examples across representations")
        d["relative"] = alt["features"]
        part = (
            d["object_mask"].astype(int)
            if split == "transfer"
            else original_parts(base, root, split)
        )
    return rows, d, part


def links(prob, label, cuts, threshold=0.5):
    yes = prob >= threshold
    pos, neg = label == 1, label == 0
    tp = int((yes & pos).sum())

    def rate(val, mask):
        return float(val[mask].mean()) if mask.any() else None

    recall = rate(yes, pos)
    spec = rate(~yes, neg)
    return dict(
        positive=int(pos.sum()),
        negative=int(neg.sum()),
        sensitivity=recall,
        specificity=spec,
        balanced=(recall + spec) / 2
        if recall is not None and spec is not None
        else None,
        f1=2 * tp / max(1, int(pos.sum() + (yes & (pos | neg)).sum())),
        cuts=int(cuts.sum()),
        cut_recall=rate(~yes, cuts),
    )


def cosine(d):
    return d["features"][:, [-1, -3]]


def calibration(base, root):
    _, d, ids = dataset(base, root, None, "val")
    label, cuts = edges(ids, d["object_mask"], d["anchor_mask"])
    sim = cosine(d)
    threshold = max(
        np.linspace(-1, 1, 201), key=lambda t: links(sim, label, cuts, t)["balanced"]
    )
    return float(threshold), val_width(d)


def graph_predict(net, f, points, drags, mode="graph"):
    cache = net.encode(f)
    raw, gates, fields = [], [], []
    for j in range(points.shape[1]):
        coeff, logits = net.raw(cache, points[:, j], mode)
        gates.append(logits.sigmoid())
        delta = drags[:, j : j + 1]
        raw.append(drag_field(coeff, delta)[:, 0].permute(0, 2, 3, 1))
        fields.append(
            drag_field(coeff * gates[-1][:, None, None], delta)[:, 0].permute(
                0, 2, 3, 1
            )
        )
    return (
        torch.stack(fields, 1).numpy(),
        cache[1].sigmoid().numpy(),
        torch.stack(raw, 1).numpy(),
        torch.stack(gates, 1).numpy()[..., None],
    )


def other_masks(rows, d):
    masks = np.zeros_like(d["object_mask"])
    for i, r in enumerate(rows):
        for j, s in enumerate(rows):
            if i != j and r["pose"] == s["pose"]:
                masks[i] |= d["object_mask"][j]
    return masks & ~d["object_mask"]


def summarize(idx, metrics, links_by_method, targets, cut, threshold):
    out = dict(gestures=int(idx.sum() * 4), motion={}, connectivity={})
    for name, scores in metrics.items():
        record = {}
        for key, values in scores.items():
            v = values[idx]
            record[key] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        record["mobile_p95"] = float(np.percentile(scores["mobile"][idx], 95))
        out["motion"][name] = record
    for name, prob in links_by_method.items():
        out["connectivity"][name] = links(
            prob[idx], targets[idx], cut[idx], threshold if name == "cosine" else 0.5
        )
    return out


def components(prob, point, threshold):
    """Flood from each click on an expanded grid. No reference mask is used."""
    n = len(prob)
    grids = np.zeros((n, 63, 63), np.uint8)
    grids[:, ::2, ::2] = 1
    grids[:, ::2, 1::2] = prob[:, 0, :, :-1] >= threshold
    grids[:, 1::2, ::2] = prob[:, 1, :-1, :] >= threshold
    ids = np.stack(
        [cv2.connectedComponents(g, connectivity=4)[1][::2, ::2] for g in grids]
    )
    x, y = (point // 16).astype(int).transpose(2, 0, 1)
    chosen = ids[np.arange(n)[:, None], y, x]
    return ids[:, None] == chosen[:, :, None, None]


def part_target(parts, d):
    x, y = (d["point"] // 16).astype(int).transpose(2, 0, 1)
    clicked = parts[np.arange(len(parts))[:, None], y, x]
    mobile = d["object_mask"] & ~d["anchor_mask"]
    if not mobile[np.arange(len(parts))[:, None], y, x].all():
        raise ValueError("click off mobile part")
    return mobile[:, None] & (parts[:, None] == clicked[:, :, None, None])


def overlap(mask, target):
    return (mask & target).sum((2, 3)) / (mask | target).sum((2, 3))


def part_thresholds(base, root, models):
    _, d, parts = dataset(base, root, None, "val")
    target = part_target(parts, d)

    def pick(prob, lo):
        def score(t):
            return overlap(components(prob, d["point"], t), target).mean()

        return float(max(np.linspace(lo, 1, 41), key=score))

    thresholds = {"cosine": pick(cosine(d), -1)}
    for key, channel in (("graph", "features"), ("rel_graph", "relative")):
        prob = models[key].encode(torch.from_numpy(d[channel]))[1].sigmoid().numpy()
        thresholds["pred" if key == "graph" else key] = pick(prob, 0)
    return thresholds


def comparison(base, root, previous, split, models, threshold, sigma, examples, flood):
    rows, d, parts = dataset(base, root, previous, split)
    p, v, f, r = [
        torch.from_numpy(d[k]) for k in ("point", "drag", "features", "relative")
    ]
    ids = np.array([x["id"] for x in rows])
    cat = np.array([x["category"] for x in rows])
    obj, anchor = d["object_mask"], d["anchor_mask"]
    mobile = (obj & ~anchor)[:, None, :, :, None]
    label, cut = edges(parts, obj, anchor)
    fields = {
        "gaussian": gaussian(d, sigma).astype(np.float32),
        "still": np.zeros_like(d["flow"]),
    }
    for name, source, features, key in (
        ("motion", base, f, "baseline"),
        ("rel_motion", base / "relations", r, "relative"),
    ):
        fields[key] = predict(models[name], features, p, v)[0]
        if split != "mechanisms":
            with np.load(source / (split + "-results.npz")) as prev:
                np.testing.assert_array_equal(ids, prev["ids"])
                np.testing.assert_array_equal(fields[key], prev["pred"])
    scores = {"cosine": cosine(d)}
    for name, net in models.items():
        if name.endswith("motion"):
            continue
        key = {"graph": "pred", "self": "ablated"}.get(name, name)
        feature = r if name.startswith("rel_") else f
        mode = name.split("_")[-1]
        fields[key], scores[key], raw, gate = graph_predict(net, feature, p, v, mode)
        if mode == "graph" and name in ("graph", "rel_graph"):
            fields[key + "_oracle_gate"] = mobile * raw
            fields[key + "_rigid"] = gate * d["drag"][:, :, None, None, :]
            for switch in ("uniform", "self"):
                fields[key + "_" + switch] = graph_predict(net, feature, p, v, switch)[
                    0
                ]
            shuffle = np.arange(len(rows))
            for c in np.unique(cat):
                where = np.flatnonzero(cat == c)
                shuffle[where] = np.roll(where, 1)
            fields[key + "_wrong_frame"] = graph_predict(net, feature[shuffle], p, v)[0]
    target = part_target(parts, d)
    regions = {key: components(scores[key], d["point"], t) for key, t in flood.items()}
    regions["oracle_partition"] = components(label, d["point"], 0.5)
    for key, region in regions.items():
        fields[key + "_component"] = region[..., None] * d["drag"][:, :, None, None, :]
    metrics = {}
    other = other_masks(rows, d)
    for key, pred in fields.items():
        m = errors(d, pred)
        m["anchor"][~anchor.any((1, 2))] = np.nan
        count = other.sum((1, 2))[:, None]
        m["other"] = (np.linalg.norm(pred, axis=-1) * other[:, None]).sum(
            (2, 3)
        ) / np.where(count > 0, count, np.nan)
        if key.endswith("_component"):
            m["part_iou"] = overlap(regions[key.removesuffix("_component")], target)
        metrics[key] = m
    np.savez(
        root / (split + ".npz"),
        ids=ids,
        category=cat,
        **{k: d[k] for k in LABELS},
        part_ids=parts,
        edge_prob=scores["pred"],
        rel_edge_prob=scores["rel_graph"],
        edge_label=label,
        **fields,
    )
    groups = {"all": np.ones(len(rows), bool), **{c: cat == c for c in np.unique(cat)}}
    if split == "transfer":
        for codec in ("qwen", "ideogram"):
            groups[codec] = np.char.startswith(ids, codec + "-")
    for c in np.unique(cat):
        indices = np.flatnonzero(cat == c)
        if split == "transfer":
            chosen = [
                next(i for i in indices if ids[i].startswith(codec + "-"))
                for codec in ("qwen", "ideogram")
            ]
        else:
            chosen = indices[:2]
        for i in chosen:
            for j in (0, 1):
                examples.append(
                    dict(
                        id=f"{ids[i]} / {j + 1}",
                        category=str(c),
                        image=rows[i]["pose"],
                        point=d["point"][i, j].tolist(),
                        drag=d["drag"][i, j].tolist(),
                        flow=d["flow"][i, j].tolist(),
                        object_mask=obj[i].astype(int).tolist(),
                        anchor_mask=anchor[i].astype(int).tolist(),
                        baseline=fields["baseline"][i, j].tolist(),
                        predicted=fields["pred"][i, j].tolist(),
                        edge_prob=scores["pred"][i].tolist(),
                        edge_label=label[i].tolist(),
                        variants={
                            name: dict(
                                baseline=fields["relative"][i, j].tolist(),
                                predicted=fields[key][i, j].tolist(),
                                edge_prob=scores["rel_graph"][i].tolist(),
                            )
                            for name, key in (
                                ("B · relative", "rel_graph"),
                                ("B · move connected part", "rel_graph_component"),
                            )
                        },
                        description="Hypothetical rigid drag of a visible cutout. No observed motion or joint labels."
                        if split == "transfer"
                        else "Analytic forward motion sampled at source cell centers.",
                    )
                )
    return {
        key: summarize(idx, metrics, scores, label, cut, threshold)
        for key, idx in groups.items()
        if idx.any()
    }


def benchmark(base, root, models, previous):
    """Alternate one-thread CPU requests. The PNG-to-block-5 prefix runs separately."""
    rows, d = subset(root, "mechanisms")
    timings = [json.loads(s) for s in (root / "vision.jsonl").read_text().splitlines()]
    if [x["id"] for x in timings[1:]] != [r["id"] for r in rows]:
        raise ValueError("mismatched prefix timings")
    warm = timings[5:]
    out = dict(
        load=timings[0],
        vision=stats([t["png_ms"] + t["encode_ms"] for t in warm]),
        gpu=stats([t["gpu_ms"] for t in warm]),
    )
    taps = [root / "taps" / (r["id"] + ".layer5.f32") for r in rows]
    out["cpu"] = time_requests(base, models, rows, d, taps)
    cases = list(transfer_cases(previous))
    inputs = {k: np.stack([c[k] for c in cases]) for k in ("point", "drag")}
    out["transfer_cpu"] = time_requests(
        base, models, cases, inputs, [c["tap_path"] for c in cases]
    )
    return out


def time_requests(base, models, rows, d, taps):
    basis = np.load(base / "basis.npy")
    order = ["motion", "graph", "rel_motion", "rel_graph"]
    measurements = {
        k: {
            phase: []
            for phase in (
                "projection",
                "encode",
                "click_and_drag",
                "drag",
                "fresh_head",
            )
        }
        for k in order
    }
    for i in range(-4, len(rows)):
        tap = load_tap(taps[i])
        for name in order[i % 4 :] + order[: i % 4]:
            net = models[name]
            rel = name.startswith("rel_")
            graph = name.endswith("graph")
            times = measurements[name]
            start = perf_counter_ns()
            features = torch.from_numpy(relative(tap) if rel else compact(tap, basis))[
                None
            ]
            mid = perf_counter_ns()
            cache = net.encode(features) if graph else features
            end = perf_counter_ns()
            if i >= 0:
                times["projection"].append((mid - start) / 1e6)
                times["encode"].append((end - mid) / 1e6 if graph else 0.0)
            for j in range(4):
                point = torch.from_numpy(d["point"][i, j])[None]
                delta = torch.from_numpy(d["drag"][i, j])[None, None]
                t0 = perf_counter_ns()
                coeff, _ = net.click(cache, point) if graph else net(cache, point)
                field = drag_field(coeff, delta)
                t1 = perf_counter_ns()
                update = drag_field(coeff, delta)
                t2 = perf_counter_ns()
                if not torch.equal(field, update):
                    raise ValueError("cached drag changed output")
                if i >= 0:
                    times["click_and_drag"].append((t1 - t0) / 1e6)
                    times["drag"].append((t2 - t1) / 1e6)
                    if j == 0:
                        times["fresh_head"].append((t1 - t0 + end - start) / 1e6)
    summaries = {
        k: {phase: stats(t) for phase, t in phases.items()}
        for k, phases in measurements.items()
    }
    cat = np.repeat([r["category"] for r in rows], 4)
    for key, times in measurements.items():
        summaries[key]["by_category"] = {
            str(c): stats(np.array(times["click_and_drag"])[cat == c])
            for c in np.unique(cat)
        }
    return summaries


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "root", "previous"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--repeat", type=int, nargs="*", default=[])
    args = parser.parse_args()
    base, root, previous = args.base, args.root, args.previous
    torch.set_num_threads(1)
    models, config = {}, {}
    names = ["motion", "rel_motion", "graph", "self", "rel_graph", "rel_self"]
    for seed in args.repeat:
        names.extend([f"s{seed}_graph", f"s{seed}_self"])
    for name in names:
        models[name], config[name] = checkpoint(base, root, name)
        if (
            name.startswith("s")
            and name != "self"
            and name != f"s{config[name]['seed']}_{name.split('_')[-1]}"
        ):
            raise ValueError("incorrect replication seed")
    threshold, sigma = calibration(base, root)
    flood = part_thresholds(base, root, models)
    report = dict(
        checkpoints=config,
        cosine_threshold=threshold,
        component_thresholds=flood,
        sigma=sigma,
    )
    examples = []
    for split in ("mechanisms", "test", "transfer"):
        report[split] = comparison(
            base, root, previous, split, models, threshold, sigma, examples, flood
        )
        print(
            split,
            {
                k: round(v["mobile"], 2)
                for k, v in report[split]["all"]["motion"].items()
            },
            flush=True,
        )
    (root / "gallery.json").write_text(
        json.dumps(dict(examples=examples), allow_nan=False)
    )
    report["timing"] = benchmark(base, root, models, previous)
    (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
