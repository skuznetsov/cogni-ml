"""Transport the clicked object's own decoder features in local dot coordinates."""

import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image

from scene_pivot_trace import digest, read, save
from scene_print_boundary import clicked_dress
from scene_print_edit import features
from scene_print_field import detect, eroded, midpoint, neighbors, spots
from scene_print_probe import TEST, mask, weights

ACTIONS = ("larger", "denser", "sparser")


def sample(field, x, y):
    """Bilinear read from a small list of coordinates without converting to RGB."""
    x = np.clip(x, 0, field.shape[1] - 1.0001)
    y = np.clip(y, 0, field.shape[0] - 1.0001)
    ix, iy = x.astype(int), y.astype(int)
    fx, fy = (x - ix).astype(np.float32)[:, None], (y - iy).astype(np.float32)[:, None]
    return (1 - fy) * ((1 - fx) * field[iy, ix] + fx * field[iy, ix + 1]) + fy * (
        (1 - fx) * field[iy + 1, ix] + fx * field[iy + 1, ix + 1]
    )


def footprint(shape, target):
    cx, cy, rx, ry, slope = target
    width = int(np.ceil(max(rx, ry + abs(slope) * rx))) + 4
    y, x = np.mgrid[
        max(0, int(cy) - width) : min(shape[0], int(cy) + width + 1),
        max(0, int(cx) - width) : min(shape[1], int(cx) + width + 1),
    ]
    u = (x - cx) / rx
    v = (y - cy - slope * (x - cx)) / ry
    gap = (np.hypot(u, v) - 1) * min(rx, ry)
    return y, x, u, v, gap


def fabric(features, score, cloth):
    """Infer substrate activations from nearby unprinted material, ignoring holes."""
    valid = (score < 0.18) & eroded(cloth, 2)

    def smooth(value):
        return cv2.GaussianBlur(value, (19, 19), 3.0)

    count = smooth(valid.astype(np.float32))
    out = np.zeros_like(features)
    for i in range(0, features.shape[-1], 16):
        sub = features[:, :, i : i + 16]
        out[:, :, i : i + 16] = smooth(sub * valid[:, :, None]) / np.maximum(
            count[:, :, None], 1.0e-6
        )
    return out, count


def select_links(dots):
    edges = neighbors(dots)
    if not edges:
        return [], 0.0
    ratios = np.array([(dots[j, 0] - dots[i, 0]) / dots[[i, j], 2].mean() for i, j in edges])
    pitch = np.median(ratios)
    # A large gap could be a pleat or a missing/occluded neighbor. Do not
    # stretch a new mark across the entire gap when its support is ambiguous.
    return [p for p, r in zip(edges, ratios) if pitch * 0.48 < r < pitch * 1.55], float(pitch)


def interpolated(a, b, pitch):
    aa, bb = a.copy(), b.copy()
    aa[2] *= pitch / 6
    bb[2] *= pitch / 6
    x, y, rx, ry, k = midpoint(aa, bb)
    width = (a[2] + b[2]) / 2
    return x, y, np.clip(rx * 6 / pitch, 0.68 * width, 1.32 * width), ry, k


def move(f, score, cloth, mode):
    if mode not in ACTIONS:
        raise ValueError("Unknown print transform")
    dots, labels = spots(score, cloth)
    links, pitch = select_links(dots)
    # In this pass even the outline is inferred. Leave extra room for
    # uncertainty in the selected component and the final 3x3 projection.
    interior = eroded(cloth, 4)
    dot_ok = interior[np.rint(dots[:, 1]).astype(int), np.rint(dots[:, 0]).astype(int)]
    links = [(i, j) for i, j in links if dot_ok[i] and dot_ok[j]]
    out = f.copy()
    confidence = np.zeros_like(score)
    sites = []
    if mode in ("denser", "sparser"):
        substrate, valid = fabric(f, score, cloth)
    if mode == "sparser":
        depths = {}
        for i, j in sorted(links, key=lambda edge: dots[edge[0], 0]):
            depths[j] = depths.get(i, 0) + 1
        ids = [int(dots[i, 5]) for i, d in depths.items() if d % 2]
        active = np.isin(labels, ids)
        dist = cv2.distanceTransform((~active).astype(np.uint8), cv2.DIST_L2, 5)
        blend = np.clip((3.5 - dist) * 0.55, 0, 1) * interior * (valid > 0.025)
        take = blend > 0
        out[take] += (substrate[take] - f[take]) * blend[take, None]
        return out, dict(n_removed=len(ids), pitch=pitch, n_dots=len(dots))
    if mode == "larger":
        for i, (x, y, rx, ry, k, _) in enumerate(dots):
            if dot_ok[i]:
                sites.append(((x, y, 1.4 * rx, 1.4 * ry, k), i))
    else:
        for i, j in links:
            target = interpolated(dots[i], dots[j], pitch)
            x, y = map(round, target[:2])
            if not interior[y, x] or score[y, x] > 0.25 or valid[y, x] < 0.05:
                continue

            # Select a nearby donor with similar substrate activation. Copy
            # the print itself, avoiding a universal white pigment offset.
            def cost(t):
                a, b = map(round, dots[t, :2])
                return np.linalg.norm(substrate[b, a] - substrate[y, x])

            sites.append((target, min((i, j), key=cost)))
    used = []
    for target, i in sites:
        cx, cy, rx, ry, k, _ = dots[i]
        y, x, u, v, gap = footprint(score.shape, target)
        blend = np.clip((2.4 - gap) / 2.0, 0, 1)
        take = interior[y, x] & (blend > confidence[y, x])
        if mode == "denser":
            take &= score[y, x] < 0.20
        if not take.any():
            continue
        xx, yy = x[take], y[take]
        dx = u[take] * rx
        sx, sy = cx + dx, cy + v[take] * ry + k * dx
        valid_source = cloth[
            np.rint(sy).astype(int).clip(0, cloth.shape[0] - 1),
            np.rint(sx).astype(int).clip(0, cloth.shape[1] - 1),
        ]
        a = blend[take].astype(np.float32) * valid_source
        out[yy, xx] = f[yy, xx] + a[:, None] * (sample(f, sx, sy) - f[yy, xx])
        confidence[yy, xx] = a
        used.append([float(t) for t in target])
    return out, dict(sites=used, pitch=pitch, n_dots=len(dots))


def transport(root, kind):
    p = root / kind
    out = p / "transport"
    out.mkdir()
    model = np.load(p / "edits/maps.npz")
    outputs = []
    report = {}
    for name in TEST + ["challenge"]:
        # At inference the input is one click and the source activation grid.
        pred = np.asarray(Image.open(p / "boundary" / (name + "-features-classes.png")))
        cloth = clicked_dress(pred)
        Image.fromarray(cloth).save(out / (name + "-mask.png"))
        f = features(p, name)
        control = (
            read(p / "features.json")[name]
            if name != "challenge"
            else read(root / "stress" / kind / "hashes.json")
        )
        if digest(p / "features" / (name + ".f32")) != control["features"]:
            raise ValueError("Changed source activations")
        score = detect(f, cloth, (model["w"], model["b"]))
        for mode in ACTIONS:
            target, detail = move(f, score, cloth, mode)
            key = name + "-" + mode
            path = out / (key + ".f32")
            if not np.isfinite(target).all() or (target[~cloth] != f[~cloth]).any():
                raise ValueError("Invalid feature support")
            target.tofile(path)
            del target
            report[key] = dict(**detail, hash=digest(path))
            outputs.append(path)
    save(out / "sites.json", report)
    subprocess.run([root / "features", kind, weights(kind), "project", out, *outputs], check=True)


def protect(root, kind, consensus=False):
    """Restrict transport before projection, with two separate support policies."""
    p = root / kind
    out = p / ("consensus" if consensus else "protected")
    out.mkdir()
    paths = []
    log = read(p / "transport/sites.json")
    for name in (TEST + ["challenge"] if consensus else ["original"]):
        f = features(p, name)
        expected = (
            read(p / "features.json")[name]
            if name != "challenge"
            else read(root / "stress" / kind / "hashes.json")
        )
        if digest(p / "features" / (name + ".f32")) != expected["features"]:
            raise ValueError("Changed original")
        if consensus:
            support = mask(p / "transport" / (name + "-mask.png")) & mask(
                p / "boundary" / (name + "-packed-clicked.png")
            )
            Image.fromarray(support).save(out / (name + "-mask.png"))
            keep = eroded(support, 4)
        else:
            if (
                digest(root / "masks/original.png")
                != read(root / "design.json")["masks"]["original"]
            ):
                raise ValueError("Changed support")
            keep = eroded(mask(root / "masks/original.png"))
        for mode in ACTIONS:
            key = name + "-" + mode
            src = p / "transport" / (key + ".f32")
            if digest(src) != log[key]["hash"]:
                raise ValueError("Changed source transfer")
            a = np.memmap(src, dtype="<f4", mode="r", shape=f.shape)
            target = f.copy()
            target[keep] = a[keep]
            path = out / src.name
            target.tofile(path)
            del target
            paths.append(path)
    subprocess.run([root / "features", kind, weights(kind), "project", out, *paths], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("kind", choices=("qwen", "ideo"))
    policy = cli.add_mutually_exclusive_group()
    policy.add_argument("--protect", action="store_true")
    policy.add_argument("--consensus", action="store_true")
    args = cli.parse_args()
    if args.protect or args.consensus:
        protect(args.root.resolve(), args.kind, args.consensus)
    else:
        transport(args.root.resolve(), args.kind)
