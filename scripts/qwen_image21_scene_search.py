"""Test Qwen attention depth on full frames without registration at inference."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from qwen_image21_scene_pivot import registrations
from qwen_image21_scene_pivot_gallery import read_size


def fixtures():
    file = (
        Path(__file__).resolve().parents[1]
        / "spec/fixtures/qwen_image21_scene_arms.json"
    )
    subjects = json.loads(file.read_text())
    train = [r["id"] for r in registrations() if r["split"] == "train"]
    test = [
        i
        for i, r in subjects.items()
        if i not in train and any(a["clear"] for a in r["arms"])
    ]
    if len(train) != 7 or len(test) != 31 or set(train) & set(test):
        raise ValueError("unexpected source partition")
    return subjects, train, test


def prepare(cache, root):
    subjects, train, test = fixtures()
    folder = root / "frames"
    folder.mkdir(parents=True)
    records = []
    for j, ident in enumerate(train + test):
        src = cache / "source" / (ident + ".png")
        if read_size(src) != (192, 192):
            raise ValueError("expected registered 192 px frame")
        dst = folder / src.name
        subprocess.run(
            ["sips", "-z", "256", "256", str(src), "--out", str(dst)],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        if read_size(dst) != (256, 256):
            raise ValueError("input resize failed")
        records.append(dict(id=ident, pose=str(dst.resolve()), noise_number=j))
    records.extend(
        [dict(r, id=r["id"] + "_flip", mirror=True) for r in records if r["id"] in test]
    )
    (root / "frames.json").write_text(json.dumps(records, indent=2) + "\n")


PARTS = ("palm", "elbow", "shoulder", "body")
LAYERS = (3, 10, 18, 28)
GRID = np.indices((16, 16))[::-1].transpose(1, 2, 0).reshape(-1, 2)
XY = (GRID * 12 + 5.5).astype(np.float32)


def targets(row, flip):
    arms = [a for a in row["arms"] if a["clear"]]
    out = {p: [a[p] for a in arms] for p in PARTS[:-1]}
    out["body"] = [row["body"]]
    if flip:
        return {p: [[191 - x, y] for x, y in values] for p, values in out.items()}
    return out


def train_labels(rows):
    from scipy.special import softmax

    def heat(points):
        d = XY[None] - np.asarray(points, np.float32)[:, None]
        return softmax(-np.sum(d * d, axis=-1) / (2 * 9.0**2), axis=1).mean(0)

    return np.stack([[heat(t[p]) for p in PARTS] for t in rows]).transpose(0, 2, 1)


def linear(x, y, save=None):
    # Fit all parts with one centered dual ridge solve, using training rows only.
    n = len(y)
    flat = (x[:n] - x[:n].mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    gram = flat @ flat.T
    scale = np.diag(gram).mean()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("uninformative features")
    gram.flat[:: len(gram) + 1] += 0.5 * scale
    rhs = (y - y.mean(1, keepdims=True)).reshape(len(gram), -1)
    w = flat.T @ np.linalg.solve(gram, rhs)
    if save:
        w.astype("<f4").tofile(save)
    return (x[n:] @ w).transpose(0, 2, 1)


def spatial(q, k, y):
    from scipy.special import softmax

    proto = np.einsum("ntp,ntd->pd", y, q, optimize=True) / len(y)
    logits = np.einsum(
        "phd,nthd->npht", proto.reshape(-1, 32, 128), k.reshape(len(k), 256, 32, 128)
    )
    return softmax(logits / np.sqrt(128.0), axis=-1).mean(2)


def peak(scores):
    from scipy.special import softmax

    if not np.isfinite(scores).all() or np.ptp(scores) < 1e-8:
        raise ValueError("uninformative search map")
    idx = int(np.argmax(scores))
    local = (abs(GRID - GRID[idx]) <= 1).all(axis=1)
    return softmax(2 * scores[local]) @ XY[local]


def load(root, ids, layer, kind, prefix="layer"):
    buf = np.empty((len(ids), 256, 4096), dtype=np.float32)
    for dest, i in zip(buf, ids):
        src = root / "taps" / f"{i}.{prefix}{layer}.{kind}.f32"
        if src.stat().st_size != dest.nbytes:
            raise ValueError(f"bad shape {src}")
        with src.open("rb") as fp:
            if fp.readinto(dest) != dest.nbytes or not np.isfinite(dest).all():
                raise ValueError(f"bad capture {src}")
    if kind in ("q", "k"):
        heads = buf.reshape(-1, 128)
        heads /= np.maximum(np.linalg.norm(heads, axis=1, keepdims=True), 1e-8)
    return buf


def validate(root, train, test):
    entries = json.loads((root / "frames.json").read_text())
    log = [
        json.loads(x)
        for x in (root / "capture.log").read_text().splitlines()
        if x.startswith("{")
    ]
    expected = [(i, j, False) for j, i in enumerate(train + test)]
    expected.extend((i + "_flip", j, True) for j, i in enumerate(test, len(train)))
    if [
        (r["id"], r["noise_number"], r.get("mirror", False)) for r in entries
    ] != expected:
        raise ValueError("wrong frame split or mirror order")
    if [(r["id"], r["noise_number"]) for r in log] != [
        (i, j) for i, j, _ in expected
    ] or not log[0]["duplicate_checked"]:
        raise ValueError("missing captures, wrong noise offsets or duplicate control")
    if any(
        Path(r["pose"]).name != i.removesuffix("_flip") + ".png"
        for r, (i, _, _) in zip(entries, expected)
    ):
        raise ValueError("wrong source image")
    return [i for i, _, _ in expected]


def fit(root, ids, labels):
    from qwen_image21_scene_pivot_query import standardize

    n = len(labels)
    prior = standardize(labels.mean(0).T)
    maps = {"prior": np.broadcast_to(prior, (len(ids) - n, *prior.shape))}
    latent = np.stack(
        [
            np.fromfile(root / "vae" / f"{i}.latent.f32", "<f4").reshape(256, 64)
            for i in ids
        ]
    )
    latent /= np.maximum(np.linalg.norm(latent, axis=-1, keepdims=True), 1e-8)
    maps["vae"] = standardize(linear(latent, labels))
    for layer in LAYERS:
        for k in ("q", "k"):
            maps[k + str(layer)] = standardize(
                linear(
                    load(root, ids, layer, k),
                    labels,
                    root / f"q{layer}.f32" if k == "q" else None,
                )
            )
        maps["attn" + str(layer)] = standardize(
            spatial(
                load(root, ids[:n], layer, "qr"),
                load(root, ids[n:], layer, "kr"),
                labels,
            )
        )
    for k in ("q", "k", "attn"):
        for name, layers in (("mid", (10, 18)), ("all", LAYERS)):
            maps[k + name] = np.mean([maps[k + str(j)] for j in layers], axis=0)
    for layer in (0, 3, 10):
        features = load(root, ids, layer, "q", "isolated")
        name = f"iso{layer}"
        maps[name] = standardize(linear(features, labels, root / f"{name}.f32"))
        if layer:
            frozen = np.fromfile(root / f"q{layer}.f32", "<f4").reshape(4096, 4)
            maps[f"frozen{layer}"] = standardize(
                (features[n:] @ frozen).transpose(0, 2, 1)
            )
    return maps


def arm_scale(training):
    # One scalar length prior, invariant to side, estimated on training frames.
    lengths = [
        np.linalg.norm(np.subtract(p, e))
        for row in training
        for p, e in zip(row["palm"], row["elbow"])
    ]
    radius = np.median(lengths)
    return radius, max(6.0, 1.4826 * np.median(np.abs(lengths - radius)))


def condition(scores, radius, sigma):
    # Keep the palm peak fixed and rerank elbow candidates only.
    palm = peak(scores[0])
    gap = np.linalg.norm(XY - palm, axis=1) - radius
    out = scores.copy()
    out[1] -= 0.5 * (gap / sigma) ** 2
    return out


def same_arm(target, pred, method):
    return any(
        all(
            np.linalg.norm(np.subtract(target[p][j], pred[p][method])) <= 12
            for p in ("palm", "elbow")
        )
        for j in range(len(target["palm"]))
    )


def paired(rows):
    return {
        name: {
            group: sum(
                same_arm(r["targets"], r["pred"], name)
                for r in rows
                if r["flip"] == flip
            )
            for group, flip in (("normal", False), ("mirror", True))
        }
        for name in rows[0]["pred"]["palm"]
    }


def mirror_consistency(rows):
    # Nearest labelled hand can change even when both peaks count as hits.
    by_id = {(r["id"], r["flip"]): r for r in rows}

    def match(r, method):
        d = np.linalg.norm(
            np.subtract(r["targets"]["palm"], r["pred"]["palm"][method]), axis=1
        )
        return int(d.argmin()) if d.min() <= 12 else None

    report = {}
    for m in rows[0]["pred"]["palm"]:
        pairs = [
            (match(r, m), match(by_id[i, True], m))
            for (i, flip), r in by_id.items()
            if not flip
        ]
        hits = [(a, b) for a, b in pairs if a is not None and b is not None]
        report[m] = dict(both=len(hits), same=sum(a == b for a, b in hits))
    return report


def summarize(rows):
    summary = {}
    for part in PARTS:
        out = {}
        for name in rows[0]["pred"][part]:
            err = [
                min(
                    np.linalg.norm(np.subtract(pt, r["pred"][part][name]))
                    for pt in r["targets"][part]
                )
                for r in rows
            ]
            stats = {}
            for group, selected in (
                ("normal", [not r["flip"] for r in rows]),
                ("mirror", [r["flip"] for r in rows]),
            ):
                e = np.asarray(err)[selected]
                stats[group] = dict(
                    n=len(e),
                    hits=int((e <= 12).sum()),
                    median=float(np.median(e)),
                    mean=float(np.mean(e)),
                )
            out[name] = stats
        summary[part] = out
    return summary


def run(root):
    subjects, train, test = fixtures()
    ids = validate(root, train, test)
    training = [targets(subjects[i], False) for i in train]
    labels = train_labels(training)
    maps = fit(root, ids, labels)
    for layer in (3, 10):
        maps[f"linked{layer}"] = np.stack(
            [condition(a, *arm_scale(training)) for a in maps[f"q{layer}"]]
        )
    for name in ("vae", "iso0", "iso3", "iso10"):
        maps[f"linked_{name}"] = np.stack(
            [condition(a, *arm_scale(training)) for a in maps[name]]
        )
    rows = []
    for j, key in enumerate(ids[len(train) :]):
        ident = key.removesuffix("_flip")
        flip = key != ident
        pred = {
            p: {k: peak(m[j, b]).tolist() for k, m in maps.items()}
            for b, p in enumerate(PARTS)
        }
        rows.append(
            dict(id=ident, flip=flip, pred=pred, targets=targets(subjects[ident], flip))
        )
    result = dict(
        rows=rows,
        summary=summarize(rows),
        paired=paired(rows),
        mirror_consistency=mirror_consistency(rows),
    )
    (root / "search.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    for k in maps:
        print(
            k,
            *[
                tuple(result["summary"][p][k][g]["hits"] for g in ("normal", "mirror"))
                for p in PARTS
            ],
            flush=True,
        )


def log_rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.startswith("{")]


def verify_native(lines, ids, rows, layer, isolated):
    if [r["id"] for r in lines] != ids or any(
        r["layer"] != layer or r["isolated"] != isolated or not r["parity_checked"]
        for r in lines
    ):
        raise ValueError("wrong native route or missing raw query parity")
    method = ("iso" if isolated else "q") + str(layer)
    by_id = {r["id"]: r["points"] for r in lines}
    errors = []
    for row in rows:
        ident = row["id"] + ("_flip" if row["flip"] else "")
        points = np.array(by_id[ident])
        ref = np.array([row["pred"][p][method] for p in PARTS])
        if points.shape != (4, 2) or not np.allclose(points, ref, atol=0.001, rtol=0):
            raise ValueError(f"native coordinate mismatch {ident}")
        errors.append(np.abs(points - ref).max())
        for p, got, expected in zip(PARTS, points, ref):
            target = np.array(row["targets"][p])
            if not np.array_equal(
                np.linalg.norm(target - got, axis=1) <= 12,
                np.linalg.norm(target - expected, axis=1) <= 12,
            ):
                raise ValueError("hit changed")
    timings = {}
    for k in ("encode_ms", "prefix_ms", "readout_ms", "total_ms"):
        t = np.array([r[k] for r in lines[1:]])
        if not np.isfinite(t).all() or t.min() <= 0:
            raise ValueError("bad timing")
        timings[k] = float(np.median(t))
    return dict(
        n=len(ids),
        max_abs_px=float(max(errors)),
        median=timings,
        first_ms=lines[0]["total_ms"],
    )


def verify(root):
    _, train, test = fixtures()
    ids = validate(root, train, test)
    rows = json.loads((root / "search.json").read_text())["rows"]
    if [r["id"] + ("_flip" if r["flip"] else "") for r in rows] != ids[len(train) :]:
        raise ValueError("incomplete evaluation partition")
    result = {}
    for name in ("q3", "q10", "iso0", "iso3", "iso10"):
        layer = int(name.removeprefix("iso").removeprefix("q"))
        lines = log_rows(root / f"native-{name}.log")
        result[name] = verify_native(lines, ids, rows, layer, name.startswith("iso"))
    (root / "timing.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, metavar="CACHE")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.prepare:
        prepare(args.prepare, args.root)
    elif args.verify:
        verify(args.root)
    else:
        run(args.root)
