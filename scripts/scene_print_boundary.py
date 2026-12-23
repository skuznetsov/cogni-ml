"""Compare pixelwise boundary readouts on decoder features and RGB controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import scene_print_packed as packed
from scene_fabric_probe import field
from scene_print_probe import TRAIN, TEST, mask, silhouette

CLASSES = ("other", "garment", "dots", "bag")


def labels(dress, dots, bag):
    if np.any(dots & ~dress) or np.any(dress & bag):
        raise ValueError("Overlapping labels")
    out = np.zeros(dress.shape, np.uint8)
    out[dress], out[dots], out[bag] = 1, 2, 3
    return out


def rgb_array(path):
    x = np.asarray(Image.open(path).convert("RGB"))
    if x.shape != (512, 512, 3):
        raise ValueError("Expected 512x512 RGB")
    return x


def truth(root, name):
    if name == "challenge":
        return labels(
            mask(root / "masks/challenge.png"),
            mask(root / "masks/challenge-ink.png"),
            mask(root / "masks/challenge-bag.png"),
        )
    bag = mask(root / "masks/bag.png")
    if name == "original":
        dress = mask(root / "masks/original.png")
        rgb = rgb_array(root / "frames/original.png")
        # RGB print proxy within the SAM garment.
        dots = (
            dress & (rgb.min(axis=2) > 145) & ((rgb.max(axis=2).astype(int) - rgb.min(axis=2)) < 65)
        )
    else:
        dress = silhouette(root, name)
        dots = mask(root / "masks" / (name + ".png"))
        rgb = rgb_array(root / "frames" / (name + ".png"))
        color_bag = (rgb[:, :, 0] < 60) & (rgb[:, :, 2] > 60)
        bag = color_bag & ~dress
    return labels(dress, dots, bag)


def features(root, kind, name, arm):
    if arm == "packed":
        path = (
            root / "stress" / kind / "challenge.clean"
            if name == "challenge"
            else root / kind / "latent" / (name + ".clean")
        )
        return field(path)
    if arm == "rgb":
        return rgb_array(root / "frames" / (name + ".png"))
    if arm != "features" or kind not in ("qwen", "ideo"):
        raise ValueError("Unknown input")
    channels = 144 if kind == "qwen" else 128
    path = root / kind / "features" / (name + ".f32")
    if path.stat().st_size != 512 * 512 * channels * 4:
        raise ValueError("Unexpected decoder feature size")
    return np.memmap(path, dtype="<f4", mode="r", shape=(512, 512, channels))


def _basis(x, center, scale, projection):
    x = (x - center) / scale
    return np.concatenate((x, np.maximum(x @ projection, 0)), axis=1)


def fit(samples):
    """Fit the same balanced random-feature ridge on either input arm."""
    rng = np.random.default_rng(72411)
    xs, ys = [], []
    for x, y in samples:
        x = np.asarray(x).reshape(512 * 512, -1)
        y = np.asarray(y).reshape(-1)
        for c in range(4):
            ix = np.flatnonzero(y == c)
            if len(ix):
                ix = rng.choice(ix, min(4096, len(ix)), replace=False)
                xs.append(np.asarray(x[ix], dtype=np.float32))
                ys.append(np.full(len(ix), c))
    if not xs:
        raise ValueError("Empty training set")
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not np.isfinite(x).all() or len(np.unique(y)) != 4:
        raise ValueError("Invalid training data")
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-5)
    projection = (rng.standard_normal((x.shape[1], 128)) / np.sqrt(x.shape[1])).astype(np.float32)
    b = _basis(x, center, scale, projection).astype(np.float64)
    b = np.column_stack((b, np.ones(len(b))))
    gram = b.T @ b / len(b)
    gram.flat[:: len(gram) + 1] += 0.01
    weights = np.linalg.solve(gram, b.T @ np.eye(4)[y] / len(b))
    return center, scale, projection, weights


def predict(model, x):
    center, scale, projection, weights = model
    flat = np.asarray(x).reshape(512 * 512, -1)
    out = np.empty(len(flat), np.uint8)
    for start in range(0, len(flat), 4096):
        b = _basis(
            np.asarray(flat[start : start + 4096], dtype=np.float32), center, scale, projection
        )
        scores = b @ weights[:-1] + weights[-1]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite prediction")
        out[start : start + len(b)] = scores.argmax(axis=1)
    return out.reshape(512, 512)


def edge(a):
    p = np.pad(a, 1)
    return a & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


def dilate(a):
    p = np.pad(a, 1)
    return np.logical_or.reduce(
        [p[i : i + a.shape[0], j : j + a.shape[1]] for i in range(3) for j in range(3)]
    )


def measure(y, pred):
    confusion = np.bincount((4 * y.astype(int) + pred).ravel(), minlength=16).reshape(4, 4)
    metrics = {}
    for name, a, b in [(c, y == i, pred == i) for i, c in enumerate(CLASSES)] + [
        ("dress", (y == 1) | (y == 2), (pred == 1) | (pred == 2))
    ]:
        ea, eb = edge(a), edge(b)
        precision = float((eb & dilate(ea)).sum() / max(1, eb.sum()))
        recall = float((ea & dilate(eb)).sum() / max(1, ea.sum()))
        metrics[name] = dict(
            iou=float((a & b).sum() / max(1, (a | b).sum())),
            boundary_f1=2 * precision * recall / max(1e-15, precision + recall),
        )
    return dict(
        metrics=metrics,
        confusion=confusion.tolist(),
        dots_to_garment=int(confusion[2, 1]),
        bag_to_garment=int(confusion[3, 1]),
    )


def clicked_dress(pred, click=(256, 160)):
    """Four-connected component containing the supplied (x, y) click."""
    allowed = (pred == 1) | (pred == 2)
    seen = np.zeros_like(allowed)
    x, y = click
    if not (0 <= x < pred.shape[1] and 0 <= y < pred.shape[0]) or not allowed[y, x]:
        return seen
    seen[y, x] = True
    stack = [(y, x)]
    while stack:
        y, x = stack.pop()
        for v, u in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (
                0 <= v < pred.shape[0]
                and 0 <= u < pred.shape[1]
                and allowed[v, u]
                and not seen[v, u]
            ):
                seen[v, u] = True
                stack.append((v, u))
    return seen


def run(root, kind):
    folder = root / kind / "boundary"
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(classes=CLASSES, train=TRAIN, boundary_tolerance_pixels=1, arms={})
    names = TEST + (["challenge"] if (root / "masks/challenge.png").exists() else [])
    for arm in ("features", "rgb", "packed"):
        train, infer = (
            (packed.fit_classes, packed.predict_classes) if arm == "packed" else (fit, predict)
        )
        model = train((features(root, kind, n, arm), truth(root, n)) for n in TRAIN)
        result["arms"][arm] = {}
        for name in names:
            y = truth(root, name)
            pred = infer(model, features(root, kind, name, arm))
            for label, value in (("dress", (pred == 1) | (pred == 2)), ("bag", pred == 3)):
                Image.fromarray(value.astype(np.uint8) * 255).save(
                    folder / f"{name}-{arm}-{label}.png"
                )
            Image.fromarray(pred).save(folder / f"{name}-{arm}-classes.png")
            report = measure(y, pred)
            clicked = clicked_dress(pred)
            Image.fromarray(clicked).save(folder / f"{name}-{arm}-clicked.png")
            report["clicked"] = measure(y, clicked.astype(np.uint8))["metrics"]["dress"]
            report["clicked_bag_pixels"] = int((clicked & (y == 3)).sum())
            report["excluded_print_pixels"] = int((~clicked & (y == 2)).sum())
            report["print_pixels"] = int((y == 2).sum())
            if name == "original":
                report["ground_truth"] = "SAM garment/bag and RGB print proxy"
            if name == "challenge":
                swatch = mask(root / "masks/challenge-swatch.png")
                report["swatch_raw_dress_pixels"] = int(
                    (((pred == 1) | (pred == 2)) & swatch).sum()
                )
                report["swatch_clicked_dress_pixels"] = int((clicked & swatch).sum())
            result["arms"][arm][name] = report
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    args = cli.parse_args()
    run(args.root, args.kind)
