"""Translate one cached pendant, resolve order, then predict local and remote errors.

Inference uses only isolated source latents, a plane, silhouettes and the commanded
transform/order. Held-out joint encodings and diamond masks are scoring inputs only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import qwen_image21_composition as comp
import qwen_image21_composition_svd as svd

ORDERS = ("ab", "ba")
VARIANTS = ("hard", "smooth", "priority")
RANKS = (32, 32, 16)
RADIUS = 4
ARMS = ("sum", "depth", "local", "final")


def translate(x, dx):
    """Move right by dx cells, cropping the field instead of wrapping it."""
    result = np.zeros_like(x)
    if abs(dx) < x.shape[1]:
        stop = x.shape[1] - abs(dx)
        result[:, max(dx, 0) : max(dx, 0) + stop] = x[
            :, max(-dx, 0) : max(-dx, 0) + stop
        ]
    return result


def shift(x, dx, dy):
    """Apply a zero-padded translation to the two spatial axes."""
    x = translate(x, dx)
    return translate(x.swapaxes(0, 1), dy).swapaxes(0, 1) if dy else x


def window(center):
    y, x = center
    if not (0 <= y < 12 and 0 <= x < 12):
        raise ValueError("Invalid center")
    return np.s_[y : y + 2 * RADIUS + 1, x : x + 2 * RADIUS + 1]


def patch(x, center):
    if center is None:
        return x
    padded = np.pad(x, [(RADIUS, RADIUS)] * 2 + [(0, 0)] * (x.ndim - 2))
    return padded[window(center)]


def place(x, center):
    if center is None:
        return x
    field = np.zeros((12 + 2 * RADIUS,) * 2 + x.shape[2:], dtype=x.dtype)
    field[window(center)] = x
    return field[RADIUS:-RADIUS, RADIUS:-RADIUS]


def visibility(a, b, order, variant="hard"):
    """Depth weights on covered cells and a partition of unity for residuals."""
    if variant not in VARIANTS:
        raise ValueError("Invalid depth policy")
    if order not in ORDERS:
        raise ValueError("Invalid depth order")
    front = (a, b & ~a) if order == "ab" else (a & ~b, b)
    coverage = np.stack(front).reshape(2, 12, 16, 12, 16).mean(axis=(2, 4))
    total = coverage.sum(0)
    weights = coverage / np.where(total > 0, total, 1)
    halo = ndi.convolve(coverage, np.ones((1, 3, 3)), mode="constant")
    count = halo.sum(0)
    local = np.where(total > 0, weights, halo / np.where(count > 0, count, 1))
    if variant != "hard":
        # Extend B into the halo without switching from the empty plane to
        # a full object latent when a cell first touches one silhouette pixel.
        density = 2 * coverage + ndi.gaussian_filter(
            coverage, (0, 1, 1), mode="constant"
        )
        wb = density[1] / (density.sum(0) + 0.08)
        if variant == "priority":
            # In a mixed cell only, give the front silhouette a stronger veto.
            overlap = comp.packed(a & b)
            front_id = 0 if order == "ab" else 1
            remaining = np.where(overlap, (1 - coverage[front_id]) ** 2, 1.0)
            wb = wb * remaining if order == "ab" else 1 - (1 - wb) * remaining
        weights = np.stack((1 - wb, wb))
    return weights, np.concatenate([local, (count == 0)[None]])


def schedule(root):
    rows = json.loads((root / "data/rows.json").read_text())
    keys = (
        [f"f{i:02d}" for i in range(64)]
        if root.name == "train"
        else [f"{tag}{i:02d}" for tag in "nt" for i in range(4)]
    )
    if [r["key"] for r in rows] != keys or any(r["dx"] != -64 for r in rows):
        raise ValueError("Unexpected split or motion")
    return rows


def mask(root, key, arm):
    value = comp.png(root / "data/masks" / f"{key}_{arm}.png")[..., 0]
    if not np.isin(value, (0, 255)).all():
        raise ValueError("Nonbinary silhouette")
    return value == 255


def geometry(root, row):
    a, b0 = (mask(root, row["key"], s) for s in ("a", "b0"))
    dy = row.get("dy", 0)
    b = shift(b0, row["dx"], dy)
    if b.sum() != b0.sum() or (b0 & a).any() or row["dx"] % 16 or dy % 16:
        raise ValueError("Clipped, unaligned or initially overlapping move")
    comp.zones(a, b, row["bx"] - row["ax"] - 48 if "dy" in row else -22)
    return a, b0, b


def source(root, model, row, order, plain, variant="hard"):
    """Neither prediction in a pair needs the other version of the moving layer."""
    a, _, b = geometry(root, row)
    weights, owners = visibility(a, b, order, variant)
    bg, za, zb = (
        comp.read_z(root / model / "z" / f"{row['key']}_{s}.f32", model)
        for s in ("bg", "a", "b0plain" if plain else "b0")
    )
    da, db = za - bg, shift(zb - bg, row["dx"] // 16, row.get("dy", 0) // 16)
    summed = za + db
    depth = bg + weights[0, ..., None] * da + weights[1, ..., None] * db
    centers = [(row[k + "y"] // 16, (row[k + "x"] + 24) // 16) for k in "ab"] + [None]
    # Shape within each packed cell can distinguish layouts with the same occupancy.
    silhouettes = np.stack((a, b), -1).reshape(12, 4, 4, 12, 4, 4, 2).mean(axis=(2, 5))
    silhouettes = silhouettes.transpose(0, 2, 1, 3, 4).reshape(12, 12, -1)

    def features(center):
        def unit(arr):
            v = patch(arr, center).astype(float).ravel()
            return v / max(np.linalg.norm(v), 1e-12)

        return np.concatenate([unit(da), unit(db), unit(bg), unit(silhouettes), [1.0]])

    return summed, depth, [(c, own, features(c)) for c, own in zip(centers, owners)]


def fit_arrays(root, model, rows, variant):
    arrays, report = {}, {"variant": variant}
    for order in ORDERS:
        xs, ys = [[] for _ in RANKS], [[] for _ in RANKS]
        for row in rows:
            for plain in (False, True):
                _, depth, parts = source(root, model, row, order, plain, variant)
                arm = "baplain" if order == "ba" and plain else order
                truth = comp.read_z(
                    root / model / "z" / f"{row['key']}_{arm}.f32", model
                )
                error = truth - depth
                for i, (center, owner, x) in enumerate(parts):
                    xs[i].append(x)
                    # Hard heads see zeros beyond their support. Continuous heads
                    # learn the uncut field. Only inference blends their predictions.
                    target = (
                        error if variant != "hard" else error * (owner > 0)[..., None]
                    )
                    ys[i].append(patch(target, center).ravel())
        for i, rank in enumerate(RANKS):
            name = f"{order}_{i}"
            x, y = np.stack(xs[i]), np.stack(ys[i])
            basis, energy = svd.fit_basis(y, rank)
            arrays[name + "_basis"] = basis
            arrays[name + "_w"] = svd.ridge(x, y @ basis.T)
            report[name] = dict(
                rank=rank, energy=float(energy[rank - 1]), sources=svd.fingerprints(x)
            )
    return report, arrays


def fit(base, model, variant="hard"):
    root = base / "train"
    report, arrays = fit_arrays(root, model, schedule(root), variant)
    with (root / model / "move.npz").open("xb") as f:
        np.savez(f, **arrays)
    comp.save_json(root / model / "fit.json", report)


def apply(depth, parts, order, arrays):
    result = depth.copy()
    local = None
    for i, (center, ownership, x) in enumerate(parts):
        name = f"{order}_{i}"
        coeff = x @ arrays[name + "_w"]
        residual = coeff @ arrays[name + "_basis"]
        shape = patch(depth, center).shape
        if not np.allclose(place(patch(ownership, center), center), ownership):
            raise ValueError("Object window misses part of its support")
        result += ownership[..., None] * place(residual.reshape(shape), center)
        if i == 1:
            local = result.copy()
    return local, result


def suffix(order, arm, plain):
    if arm == "sum":
        return "sum_twin" if plain else "sum"
    if plain:
        return order + ("_twin" if arm == "final" else "_" + arm + "twin")
    return order + "_" + arm


def predict(base, model):
    fit_dir, root = base / "train" / model, base / "test"
    report = json.loads((fit_dir / "fit.json").read_text())
    with np.load(fit_dir / "move.npz") as archive:
        arrays = dict(archive)
    d = root / model
    out = d / "latent"
    out.mkdir()
    for row in schedule(root):
        for order in ORDERS:
            for plain in (False, True):
                summed, depth, parts = source(
                    root, model, row, order, plain, report["variant"]
                )
                for i, (_, _, x) in enumerate(parts):
                    if svd.fingerprints([x])[0] in report[f"{order}_{i}"]["sources"]:
                        raise ValueError("Duplicate training input")
                local, final = apply(depth, parts, order, arrays)
                for arm, z in zip(ARMS, (summed, depth, local, final)):
                    if arm == "sum" and order == "ba":
                        continue
                    svd.save_z(out / f"{row['key']}_{suffix(order, arm, plain)}.f32", z)
    comp.save_json(d / "locked.json", svd.digest(out))


def response(pred, twin, visible, plain, region):
    """Measure a causal color change. A blue object in front is not itself a leak."""
    actual = (pred.astype(float) - twin)[region, :3]
    ref = (visible.astype(float) - plain)[region, :3]
    amp = float(abs(ref).mean())
    if not np.isfinite(amp) or amp <= 20:
        raise ValueError("Weak positive control")
    return dict(
        reference=amp,
        response=float(abs(actual).mean()),
        ratio=float(abs(actual).mean() / amp),
        gain=float((actual * ref).sum() / (ref * ref).sum()),
    )


def region_error(pred, reference, region):
    """Whole RGBA pixels count as equal only when all four bytes agree."""
    diff = abs(pred[region].astype(float) - reference[region])
    changed = (diff != 0).any(axis=-1)
    return dict(
        pixels=int(len(diff)),
        changed=int(changed.sum()),
        exact=float(1 - changed.mean()),
        mae=float(diff[:, :3].mean()),
        peak=int(diff[:, :3].max()),
        alpha=float(diff[:, 3].mean()),
    )


def score(base, model):
    root = base / "test"
    d = root / model
    lock = json.loads((d / "locked.json").read_text())
    if lock != svd.digest(d / "latent"):
        raise ValueError("Changed prediction")
    report = {}
    for row in schedule(root):
        k = row["key"]
        a, b0, b = geometry(root, row)
        mark = mask(root, k, "mark")
        zones = comp.zones(a, b, -22)
        if mark.sum() != 85 or (mark & ~(a & b)).any():
            raise ValueError("Diamond is not fully occluded")

        def native(arm):
            return comp.png(d / "png" / f"{k}_{arm}.png")

        def raw(arm):
            return comp.png(root / "data/frames" / f"{k}_{arm}.png")

        def z(arm, folder="z"):
            return comp.read_z(d / folder / f"{k}_{arm}.f32", model)

        start, visible, plain = map(native, ("start", "ba", "baplain"))
        if not np.array_equal((raw("ba") != raw("baplain")).any(-1), mark):
            raise ValueError("Invalid visible contrast")
        bg = ~(a | b)
        distance = ndi.distance_transform_edt(bg)
        unchanged = bg & ~b0
        report[k] = {}
        for order in ORDERS:
            target = native(order)
            truth = raw(order)
            if not np.array_equal(truth[unchanged], raw("start")[unchanged]):
                raise ValueError("Unrelated change to raw background")
            mixed = comp.expand(comp.packed(b & ~a))
            scores = dict(
                rear_fraction=float(
                    comp.expand(visibility(a, b, "ab")[0][1])[mark].mean()
                ),
                mixed_mark_pixels=int((mark & mixed).sum()),
                floor=region_error(target, start, unchanged),
                plane_floor=region_error(target, truth, bg),
            )
            ref_z = z(order)
            for arm in ARMS:
                name = suffix(order, arm, False)
                pred, twin = native(name), native(suffix(order, arm, True))
                stat = comp.decoded(pred, target, truth, ~bg, zones)
                delta = z(name, "latent").astype(float) - ref_z
                stat.update(response(pred, twin, visible, plain, mark))
                error = (
                    abs(pred[..., :3].astype(float) - target[..., :3]).max(axis=-1) * bg
                )
                stat.update(
                    edge3=region_error(pred, target, bg & (distance <= 3)),
                    beyond3=region_error(pred, target, distance > 3),
                    peak_distance=float(
                        distance[np.unravel_index(error.argmax(), error.shape)]
                    ),
                    latent_sse=float(np.square(delta).sum()),
                    remote_sse=float(np.square(delta[~zones["union1"]]).sum()),
                    background=region_error(pred, target, bg),
                    plane=region_error(pred, truth, bg),
                    vacated=region_error(pred, target, b0 & bg),
                    unchanged=region_error(pred, start, unchanged),
                    fixed=region_error(pred, target, a if order == "ab" else a & ~b),
                    moved=region_error(pred, target, b if order == "ba" else b & ~a),
                    diamond=region_error(pred, target, mark),
                    toggle=region_error(pred, twin, mark),
                )
                stat["passes"] = (
                    stat["ratio"] <= 0.10 and stat["diamond"]["mae"] <= 5
                    if order == "ab"
                    else stat["gain"] >= 0.50
                )
                scores[arm] = stat
            report[k][order] = scores
    comp.save_json(d / "score.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "predict", "score"))
    parser.add_argument("base", type=Path)
    parser.add_argument("model", choices=comp.CHANNELS)
    parser.add_argument(
        "--variant", choices=VARIANTS, help="Depth policy used for fitting"
    )
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.base, args.model, args.variant or "hard")
    elif args.variant:
        parser.error("Only fit accepts --variant. Inference reads the fit metadata.")
    elif args.action == "predict":
        predict(args.base, args.model)
    else:
        score(args.base, args.model)
