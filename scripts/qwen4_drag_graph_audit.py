"""Independent NumPy audit of saved drag fields and right/down graph links."""

import argparse
import json
from pathlib import Path

import numpy as np


def edge_labels(mobile, parts):
    """Return right/down labels, with -1 for invalid or irrelevant links."""
    labels = np.full((len(mobile), 2, 32, 32), -1, dtype=np.int8)
    for direction, a, b in (
        (
            0,
            (slice(None), slice(None), slice(None, -1)),
            (slice(None), slice(None), slice(1, None)),
        ),
        (
            1,
            (slice(None), slice(None, -1), slice(None)),
            (slice(None), slice(1, None), slice(None)),
        ),
    ):
        ma, mb = mobile[a], mobile[b]
        valid = ma | mb
        same = ma & mb & (parts[a] == parts[b])
        view = labels[:, direction]
        dest = view[:, :, :-1] if direction == 0 else view[:, :-1, :]
        dest[valid] = same[valid].astype(np.int8)
    return labels


def audit(data, k=64):
    if k < 1:
        raise ValueError("k must be positive")
    ids, cat = data["ids"], data["category"]
    n = len(ids)
    shapes = {
        "ids": (n,),
        "category": (n,),
        "point": (n, 4, 2),
        "drag": (n, 4, 2),
        "flow": (n, 4, 32, 32, 2),
        "object_mask": (n, 32, 32),
        "anchor_mask": (n, 32, 32),
        "part_ids": (n, 32, 32),
        "edge_prob": (n, 2, 32, 32),
        "edge_label": (n, 2, 32, 32),
    }
    methods = ("pred", "baseline", "ablated", "gaussian")
    shapes.update({m: shapes["flow"] for m in methods})
    for name, shape in shapes.items():
        x = data[name]
        if x.shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {x.shape}")
        if x.dtype.kind in "fci" and not np.isfinite(x).all():
            raise ValueError(f"{name}: nonfinite values")
    if cat.dtype.kind != "U" or ids.dtype.kind not in "Ui":
        raise ValueError("category must be Unicode and ids Unicode or integer")
    for name in ("object_mask", "anchor_mask"):
        if not np.isin(data[name], [0, 1]).all():
            raise ValueError(f"{name}: expected binary mask")
    obj, anchor = (data[name].astype(bool) for name in ("object_mask", "anchor_mask"))
    if (anchor & ~obj).any():
        raise ValueError("anchor outside object")
    mobile = obj & ~anchor
    expected = edge_labels(mobile, data["part_ids"])
    if not np.array_equal(expected, data["edge_label"]):
        where = tuple(np.argwhere(expected != data["edge_label"])[0])
        raise ValueError(f"edge_label mismatch at {where}")
    if ((data["edge_prob"] < 0) | (data["edge_prob"] > 1)).any():
        raise ValueError("edge_prob outside [0,1]")
    if "all" in cat:
        raise ValueError("category name 'all' is reserved")

    def summarize(idx):
        mask = mobile[idx]
        flow = data["flow"][idx]
        drag = data["drag"][idx]
        norm = np.linalg.norm(drag, axis=-1)
        unit = np.divide(
            drag,
            norm[..., None],
            out=np.zeros_like(drag, dtype=float),
            where=norm[..., None] > 0,
        )
        projection = np.sum(flow * unit[:, :, None, None, :], axis=-1)
        opposed = (projection < -4) & mask[:, None]
        count = mask.sum((1, 2))
        valid = count > 0
        links = []
        for d in range(2):
            for scene, y, x in np.argwhere(expected[idx, d] == 1):
                links.append((scene, y, x, d))
        # Stable ranking per scene over true same-part edges.
        if links:
            links = np.asarray(links, dtype=int)
            s, y, x, d = links.T
            confidence = data["edge_prob"][idx][s, d, y, x]
            top = np.zeros(len(s), bool)
            for scene in range(len(idx)):
                candidates = np.flatnonzero(s == scene)
                top[
                    candidates[np.argsort(-confidence[candidates], kind="stable")[:k]]
                ] = True
            yy, xx = y + (d == 1), x + (d == 0)
            reference_delta = flow[s, :, yy, xx] - flow[s, :, y, x]
        else:
            top = np.zeros(0, bool)
        slider = np.all(cat[idx] == "slider")
        if slider:
            # The reference axis is privileged and is only used after inference.
            # Use the longest reference displacement to avoid division by zero.
            field = flow.reshape(len(idx), -1, 2)
            longest = np.linalg.norm(field, axis=-1).argmax(axis=1)
            axis = field[np.arange(len(idx)), longest]
            length = np.linalg.norm(axis, axis=-1, keepdims=True)
            if (length < 1e-5).any():
                raise ValueError("no visible slider axis")
            axis = (axis / length)[:, None, None, None]
            if not np.allclose(
                flow, (flow * axis).sum(-1, keepdims=True) * axis, atol=1e-4
            ):
                raise ValueError("inconsistent slider axis")
        results = {}
        for method in methods:
            pred = data[method][idx]
            errors = np.linalg.norm(pred - flow, axis=-1)
            per = (errors * mask[:, None]).sum((2, 3)) / np.maximum(count[:, None], 1)
            pred_projection = np.sum(pred * unit[:, :, None, None, :], axis=-1)
            if len(links):
                delta = pred[s, :, yy, xx] - pred[s, :, y, x]
                continuity = np.linalg.norm(delta - reference_delta, axis=-1)
            else:
                continuity = np.empty((0, 4))

            def mean_or_none(values):
                return float(values.mean()) if values.size else None

            results[method] = {
                "mobile_mean_vector_error": mean_or_none(per[valid]),
                "mobile_error_per_gesture": per.tolist(),
                "continuity_all_links": mean_or_none(continuity),
                "continuity_top_k_links": mean_or_none(continuity[top]),
                "opposed_predicted_negative": int(
                    ((pred_projection < 0) & opposed).sum()
                ),
                "opposed_predicted_below_minus_4": int(
                    ((pred_projection < -4) & opposed).sum()
                ),
            }
            if slider:
                projected = (pred * axis).sum(-1, keepdims=True) * axis
                for key, delta in (
                    ("cross_rail", pred - projected),
                    ("oracle_axis_error", projected - flow),
                ):
                    per_axis = (np.linalg.norm(delta, axis=-1) * mask[:, None]).sum(
                        (2, 3)
                    ) / count[:, None]
                    results[method][key] = float(per_axis.mean())
        return {
            "scenes": len(idx),
            "gestures_with_mobile": int(valid.sum() * 4),
            "mobile_cell_gestures": int(count.sum() * 4),
            "true_links": int(len(top)),
            "top_k_links": int(top.sum()),
            "opposed_cell_gestures": int(opposed.sum()),
            "methods": results,
        }

    return {
        "all": summarize(np.arange(n)),
        **{str(c): summarize(np.flatnonzero(cat == c)) for c in np.unique(cat)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--k", type=int, default=64)
    args = parser.parse_args()
    results = {}
    for path in args.files:
        if path.stem in results:
            parser.error(f"duplicate dataset stem: {path.stem}")
        with np.load(path, allow_pickle=False) as data:
            results[path.stem] = audit(data, args.k)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
