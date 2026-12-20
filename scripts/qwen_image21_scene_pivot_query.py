"""Cross-view cuff retrieval with Qwen image queries and keys.

Fit only on unshifted training crops. Use the same global candidate grid on
the two test crops. A grid-locked detector should follow the crop offset.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from qwen_image21_scene_draft import CUFFS
from qwen_image21_scene_pivot import registrations, mirror_inputs

LAYERS = (3, 10, 18, 28)
GRID = np.indices((8, 8), dtype=np.int32)[::-1].transpose(1, 2, 0).reshape(-1, 2) + 4
OFFSETS = (4 * GRID - 30.5).astype(np.float32)


def original_id(record):
    return record["id"].removesuffix("_mirror").removesuffix("_shift")


def tokens(folder, record, center, layer, kind):
    # Four original pixels per token. A rendered 64px patch starts at center-32.
    delta = np.array(center) - record["center"]
    if (delta % 4).any() or (abs(delta) > 16).any():
        raise ValueError("misaligned crop")
    x, y = (GRID + delta // 4).T
    if record.get("mirror"):
        x = 15 - x
    path = folder / f"{record['id']}.layer{layer}.{kind}.f32"
    if path.stat().st_size != 256 * 4096 * 4:
        raise ValueError(f"bad shape {path.name}")
    tensor = np.memmap(path, mode="r", dtype="<f4", shape=(16, 16, 32, 128))[y, x]
    if not np.isfinite(tensor).all():
        raise ValueError("nonfinite attention")
    if kind in ("q", "k"):
        # Equally weight each head for pre-normalization content probes.
        tensor /= np.maximum(np.linalg.norm(tensor, axis=-1, keepdims=True), 1e-8)
    return tensor.reshape(64, 4096)


def labels(ids, centers, offset=0):
    train = {f"ninja21_{k:03}": point for k, point in CUFFS[21].items()}
    if set(ids) != set(train) or len(ids) != len(train):
        raise ValueError("unexpected training views")
    delta = np.array([train[i] for i in ids]) - centers + [offset, 0]
    return softmax(
        -np.sum((OFFSETS[None] - delta[:, None]) ** 2, axis=2) / (2 * 3.0**2), axis=1
    ).astype(np.float32)


def readout(train, y):
    """One discriminative query fitted to centered token features by dual ridge."""
    flat = (train - train.mean(1, keepdims=True)).reshape(-1, train.shape[-1])
    g = flat @ flat.T
    g.flat[:: len(g) + 1] += 0.5 * np.diag(g).mean()
    return flat.T @ np.linalg.solve(g, (y - y.mean(1, keepdims=True)).ravel())


def standardize(scores):
    return (scores - scores.mean(-1, keepdims=True)) / np.maximum(
        scores.std(-1, keepdims=True), 1e-8
    )


def response(queries, keys, n, y):
    q = queries[:n]
    proto = np.einsum("bt,btd->d", y - y.mean(1, keepdims=True), q) / n
    return standardize(keys @ proto)


def attention(q, k, n, y):
    # A true wrist Q averaged over source examples, projected on just the
    # 64 spatial candidates per head. Text and other tokens are excluded.
    proto = (np.einsum("bt,btd->d", y, q[:n]) / n).reshape(32, 128)
    logits = np.einsum("bh,ntbh->ntb", proto, k.reshape(-1, 64, 32, 128)) / np.sqrt(
        128.0
    )
    return standardize(softmax(logits, axis=1).mean(2))


def point(scores, center):
    # Subtoken localization within one cell of the peak. Do not regress all
    # low-score background cells to the center of the search window.
    if (
        scores.shape != (len(GRID),)
        or not np.isfinite(scores).all()
        or np.ptp(scores) < 1e-8
    ):
        raise ValueError("uninformative wrist map")
    peak = int(np.argmax(scores))
    near = (abs(GRID - GRID[peak]) <= 1).all(1)
    return np.asarray(center) + softmax(2 * scores[near]) @ OFFSETS[near]


def run(root):
    records = json.loads((root / "queries.json").read_text())
    refs = {r["id"]: r for r in records}
    train = [r["id"] for r in registrations() if r["split"] == "train"]
    test = [r["id"] for r in registrations() if r["split"] == "test"]
    ids = train + test + [i + "_shift" for i in test]
    expected = train + test
    if len(refs) != len(records) or set(refs) != set(
        expected + [i + "_shift" for i in expected]
    ):
        raise ValueError("missing or duplicate source crops")
    mirrors = json.loads((root / "mirror.json").read_text())
    if mirrors != mirror_inputs(records):
        raise ValueError("invalid mirror control")
    for r in mirrors:
        refs[r["id"]] = r
        ids.append(r["id"])
    n = len(train)
    centers = np.array([refs[original_id(refs[i])]["center"] for i in ids])
    y = labels(train, centers[:n])
    decoy = labels(train, centers[:n], offset=8)
    data = {}
    for layer in LAYERS:

        def batch(kind):
            return np.stack(
                [
                    tokens(root / "taps", refs[i], c, layer, kind)
                    for i, c in zip(ids, centers)
                ]
            )

        q, k = batch("q"), batch("k")
        for name, a in (("qq", q), ("raw_qk", k)):
            data.setdefault(name, []).append(response(q, a, n, y))
            w = readout(a[:n], y)
            data.setdefault("learned_q" if name == "qq" else "learned_k", []).append(
                standardize(a @ w)
            )
        data.setdefault("decoy", []).append(standardize(q @ readout(q[:n], decoy)))
        del q, k, a
        qr, kr = batch("qr"), batch("kr")
        for name, a in (("post_qq", qr), ("qk", kr)):
            data.setdefault(name, []).append(response(qr, a, n, y))
        data.setdefault("attention", []).append(attention(qr, kr, n, y))
        del qr, kr, a
    maps = {k: np.mean(v, axis=0) for k, v in data.items()}
    result = {}
    for j, ident in enumerate(ids[n:], n):
        row = {}
        for method, values in maps.items():
            scores = values[j]
            row[method] = point(scores, centers[j]).tolist()
        result[ident] = row
    arms = {r["id"]: r for r in registrations()}
    for ident in ids[n:]:
        if ident.endswith("_mirror"):
            continue
        r = arms[original_id(refs[ident])]
        midpoint = np.mean([r["palm"], r["elbow"]], axis=0)
        row = result[ident]
        selected = result[ident + "_mirror"] if refs[ident]["side"] < 0 else row
        row["oriented"] = selected["learned_q"]
        row["blend"] = ((midpoint + row["oriented"]) * 0.5).tolist()
    result = {k: v for k, v in result.items() if not k.endswith("_mirror")}
    controls = {i: r.pop("decoy") for i, r in result.items()}
    (root / "decoy.json").write_text(
        json.dumps(controls, indent=2, allow_nan=False) + "\n"
    )
    (root / "query_points.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "query_maps.npz", ids=ids, centers=centers, **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
