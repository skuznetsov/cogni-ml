"""Evaluate learned planar joints and the solver on the v27 witnesses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qwen4_drag_eval import errors
from qwen4_drag_field import drag_field
from qwen4_drag_graph_audit import audit
from qwen4_drag_graph_eval import dataset, other_masks
from qwen4_drag_kin import JointGraph, decode_joints, readout
from qwen4_drag_kin_data import masses, verify_previous
from qwen4_drag_kin_solver import solve
from qwen4_drag_mechanisms import MECHANISMS
from qwen4_drag_train import LABELS, representation


def load_model(base, root, mode):
    ck = torch.load(root / (mode + ".pt"), map_location="cpu", weights_only=True)
    if (
        ck["mode"] != mode
        or ck["representation"] != representation(base) + "+relative-28"
    ):
        raise ValueError("incompatible checkpoint")
    net = JointGraph()
    net.load_state_dict(ck.pop("weights"))
    ck["parameters"] = sum(p.numel() for p in net.parameters())
    return net.eval(), ck


def predict(net, mode, x, point, drag):
    """Inference has no access to categories, masks, targets or true geometry."""
    batches = []
    for start in range(0, len(x), 16):
        sel = slice(start, start + 16)
        cache = net.encode(torch.from_numpy(x[sel]))
        fields = []
        for j in range(point.shape[1]):
            out = net.click(cache, torch.from_numpy(point[sel, j]), mode)
            probs, weights, heat = readout(out)
            coeff = net.direct(out[1], out[3])
            direct = (
                drag_field(coeff, torch.from_numpy(drag[sel, j : j + 1]))[:, 0]
                .permute(0, 2, 3, 1)
                .numpy()
            )
            fields.append((probs, weights, heat, direct))
        batches.append(
            [np.stack(parts, 1) for parts in zip(*fields)]
            + [cache[1].sigmoid().numpy()]
        )
    probs, weights, heat, direct, edge = [np.concatenate(a) for a in zip(*batches)]
    kind = probs.argmax(-1)
    joints = decode_batch(kind, heat)
    pred = simulate(kind, joints, weights, point, drag)
    return dict(
        pred=pred,
        kind=kind,
        joints=joints,
        probs=probs,
        weights=weights,
        heat=heat,
        direct=direct,
        edge=edge,
    )


def decode_batch(kinds, heats):
    return np.stack(
        [[decode_joints(k, h) for k, h in zip(ks, hs)] for ks, hs in zip(kinds, heats)]
    )


def simulate(kind, joints, w, p, v):
    return np.stack(
        [
            [solve(k, j, m, c, d) for k, j, m, c, d in zip(*row)]
            for row in zip(kind, joints, w, p, v)
        ]
    )


def axis_error(a, b):
    """Unoriented rail angle. A collapsed prediction is scored at 90 degrees."""
    cosine = (a * b).sum(-1) / np.maximum(
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12
    )
    return np.rad2deg(np.arccos(np.clip(np.abs(cosine), 0, 1)))


def geometry(gt, kind, pred, joints):
    matches = gt == kind
    metrics = {}
    for k, labels in enumerate(
        (
            (),
            ("pivot_px",),
            ("rail_degrees", "center_px"),
            ("root_px", "elbow_px", "tip_px"),
        )
    ):
        idx = matches & (gt == k)
        if not idx.any() or not labels:
            continue
        a, b = pred[idx], joints[idx]
        delta = np.linalg.norm(a - b, axis=-1)
        if k == 2:
            delta = np.stack(
                (axis_error(a[:, 1] - a[:, 0], b[:, 1] - b[:, 0]), delta[:, 2]), 1
            )
        for name, val in zip(labels, delta.T):
            metrics[name] = dict(
                count=len(val),
                mean=float(val.mean()),
                median=float(np.median(val)),
                p95=float(np.percentile(val, 95)),
            )
    return metrics


def summarize(idx, truth, result, stats, point):
    table = {}
    for key, scores in stats.items():
        table[key] = {
            k: float(np.nanmean(v[idx])) if np.isfinite(v[idx]).any() else None
            for k, v in scores.items()
        }
        table[key]["p95"] = float(np.percentile(scores["mobile"][idx], 95))
    y = truth[idx]
    k = result["kind"][idx]
    unique = np.array([len(np.unique(p, axis=0)) for p in point[idx]]).sum()
    confusion = np.bincount((4 * y + k).ravel(), minlength=16).reshape(4, 4)
    return dict(
        gestures=int(y.size),
        distinct_clicks=int(unique),
        type_matches=int((y == k).sum()),
        confusion=confusion.tolist(),
        motion=table,
        source_wins_vs_previous=int(
            (
                stats["pred"]["mobile"][idx].mean(1)
                < stats["baseline"]["mobile"][idx].mean(1)
            ).sum()
        ),
    )


def samples(rows, d, old, out, control, gt, joints, scores):
    examples = []
    for category in dict.fromkeys(r["category"] for r in rows):
        candidates = np.array(
            [i for i, r in enumerate(rows) if r["category"] == category]
        )
        e = scores[candidates].mean(1)
        choices = [
            ("Median example", candidates[e.argsort()[len(e) // 2]]),
            ("Lowest mean error", candidates[e.argmin()]),
            ("Highest mean error", candidates[e.argmax()]),
        ]
        if category.startswith("transfer_"):
            for codec in ("qwen", "ideogram"):
                choices.append(
                    (
                        codec + " example",
                        next(
                            i
                            for i in candidates
                            if rows[i]["id"].startswith(codec + "-")
                        ),
                    )
                )
        seen = set()
        for title, i in choices:
            if i in seen:
                continue
            seen.add(i)
            for j in (0, 2):
                ref = rows[i]
                examples.append(
                    dict(
                        id=f"{ref['id']}-drag-{j}",
                        category=category,
                        image=ref["pose"],
                        point=d["point"][i, j].tolist(),
                        drag=d["drag"][i, j].tolist(),
                        flow=d["flow"][i, j].tolist(),
                        baseline=old["pred"][i, j].tolist(),
                        predicted=out["pred"][i, j].tolist(),
                        control=dict(
                            predicted=control["pred"][i, j].tolist(),
                            predicted_kind=int(control["kind"][i, j]),
                            probs=control["probs"][i, j].tolist(),
                            predicted_joints=control["joints"][i, j].tolist(),
                        ),
                        object_mask=d["object_mask"][i].astype(int).tolist(),
                        anchor_mask=d["anchor_mask"][i].astype(int).tolist(),
                        kind=int(gt[i, j]),
                        predicted_kind=int(out["kind"][i, j]),
                        probs=out["probs"][i, j].tolist(),
                        joints=joints[i, j].tolist(),
                        predicted_joints=out["joints"][i, j].tolist(),
                        description=title
                        + " · ranked by graph + solver mobile error across four drags."
                        if title[0].isupper()
                        else title,
                    )
                )
    return examples


def evaluate(base, previous, transfer, root, split, models, geometry_truth):
    rows, d, part = dataset(base, previous, transfer, split)
    with np.load(previous / (split + ".npz")) as z:
        old = {
            k: z[k]
            for k in (
                *LABELS,
                "ids",
                "category",
                "part_ids",
                "edge_label",
                "pred",
                "rel_graph",
                "gaussian",
                "still",
            )
        }
    for k in LABELS:
        np.testing.assert_array_equal(old[k], d[k])
    np.testing.assert_array_equal(old["ids"], [r["id"] for r in rows])
    np.testing.assert_array_equal(old["category"], [r["category"] for r in rows])
    np.testing.assert_array_equal(old["part_ids"], part)
    x = np.concatenate((d["features"], d["relative"]), 1)
    p, v = d["point"], d["drag"]
    out, control = [predict(net, mode, x, p, v) for mode, net in models.items()]

    def repeat(a):
        return np.repeat(a[:, None], p.shape[1], axis=1)

    if split == "mechanisms":
        gt = repeat(np.array([MECHANISMS.index(r["category"]) + 1 for r in rows]))
        joints = repeat(geometry_truth)
    else:
        gt = np.zeros(p.shape[:2], dtype=int)
        joints = np.zeros((*gt.shape, 3, 2), np.float32)
    w = repeat(masses(part))
    truth = simulate(gt, joints, w, p, v)
    np.testing.assert_allclose(truth, d["flow"], atol=0.002, rtol=0)
    typed = decode_batch(gt, out["heat"])
    fields = dict(
        pred=out["pred"],
        baseline=old["pred"],
        previous_relative=old["rel_graph"],
        ablated=control["pred"],
        direct=out["direct"],
        gaussian=old["gaussian"],
        still=old["still"],
        true_geometry=simulate(gt, joints, out["weights"], p, v),
        true_parts=simulate(out["kind"], out["joints"], w, p, v),
        true_kind=simulate(gt, typed, out["weights"], p, v),
    )
    stats = {}
    other = other_masks(rows, d)
    count = other.sum((1, 2))[:, None]
    for name, pred in fields.items():
        region = errors(d, pred)
        region["anchor"][~d["anchor_mask"].any((1, 2))] = np.nan
        region["other"] = (np.linalg.norm(pred, axis=-1) * other[:, None]).sum(
            (2, 3)
        ) / np.where(count > 0, count, np.nan)
        stats[name] = region
    groups = {"all": np.ones(len(rows), bool)}
    for c in np.unique(old["category"]):
        groups[c] = old["category"] == c
        if split == "transfer":
            for codec in ("qwen", "ideogram"):
                groups[c + "_" + codec] = groups[c] & np.char.startswith(
                    old["ids"], codec + "-"
                )
    summary = {k: summarize(idx, gt, out, stats, p) for k, idx in groups.items()}
    summary["geometry_correct_type"] = geometry(gt, out["kind"], out["joints"], joints)
    summary["geometry_given_type"] = geometry(gt, gt, typed, joints)
    summary["self_geometry_correct_type"] = geometry(
        gt, control["kind"], control["joints"], joints
    )
    summary["self_type_matches"] = int((gt == control["kind"]).sum())
    path = root / (split + ".npz")
    np.savez(
        path,
        **{k: old[k] for k in (*LABELS, "ids", "category", "part_ids", "edge_label")},
        edge_prob=out["edge"],
        self_kind=control["kind"],
        self_joints=control["joints"],
        true_kind_ids=gt,
        true_joints=joints,
        kind=out["kind"],
        joints=out["joints"],
        probs=out["probs"],
        weights=out["weights"],
        **fields,
    )
    with np.load(path) as z:
        check = audit(dict(z))
    for k in check:
        for method in check[k]["methods"]:
            np.testing.assert_allclose(
                summary[k]["motion"][method]["mobile"],
                check[k]["methods"][method]["mobile_mean_vector_error"],
                atol=1.0e-4,
            )
    (root / (split + "-audit.json")).write_text(
        json.dumps(check, indent=2, allow_nan=False)
    )
    return summary, samples(
        rows, d, old, out, control, gt, joints, stats["pred"]["mobile"]
    )


@torch.inference_mode()
def main(base, previous, transfer, root):
    torch.set_num_threads(1)
    geometry_truth, _ = verify_previous(previous)
    models = {}
    results = {"models": {}}
    for mode in ("graph", "self"):
        models[mode], results["models"][mode] = load_model(base, root, mode)
    examples = []
    for split in ("mechanisms", "transfer"):
        results[split], gallery = evaluate(
            base, previous, transfer, root, split, models, geometry_truth
        )
        examples.extend(gallery)
        for c, group in results[split].items():
            if isinstance(group, dict) and "motion" in group:
                print(
                    c,
                    group["type_matches"],
                    "/",
                    group["gestures"],
                    {k: round(v["mobile"], 2) for k, v in group["motion"].items()},
                    flush=True,
                )
    (root / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    (root / "gallery.json").write_text(
        json.dumps(dict(examples=examples), allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "previous", "transfer", "root"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
