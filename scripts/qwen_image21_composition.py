"""Measure two-object latent addition against independent native VAE round trips.

Only the main sum uses two full objects and the empty plane. The cut controls
require known visibility. The seam and remote controls use privileged joint latents.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

CHANNELS = {"qwen": 64, "ideogram": 128}
FOUR = ndi.generate_binary_structure(2, 1)
EIGHT = ndi.generate_binary_structure(2, 2)
GAPS = {"far": (56, 48), "touch": (0, 0), "overlap": (-22, -16)}


def add(a, b, bg):
    if a.shape != b.shape or b.shape != bg.shape:
        raise ValueError("Inconsistent shapes")
    z = (a + b) - bg
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite composition")
    return z


def packed(mask):
    return mask.reshape(12, 16, 12, 16).any(axis=(1, 3))


def expand(mask):
    return mask.repeat(16, axis=0).repeat(16, axis=1)


def zones(a, b, gap):
    """Seam is either the true overlap, the adjacent edges, or empty."""
    if (
        not a.any()
        or not b.any()
        or np.where(b)[1].min() - np.where(a)[1].max() - 1 != gap
    ):
        raise ValueError("Object gap mismatch")
    shared = a & b
    contact = (a & ndi.binary_dilation(b, FOUR)) | (b & ndi.binary_dilation(a, FOUR))
    if shared.any() != (gap < 0) or (gap == 0 and not contact.any()):
        raise ValueError("Overlap or contact mismatch")
    union = packed(a | b)
    seam = packed(contact if gap == 0 else shared)
    return dict(
        union=union,
        union1=ndi.binary_dilation(union, EIGHT),
        seam=seam,
        seam1=ndi.binary_dilation(seam, EIGHT),
    )


def latent(pred, target, bg, z):
    """Normalize by the true joint signal, not by the energy of the plane."""
    residual = pred.astype(float) - target
    energy = np.square(residual).sum(axis=-1)
    norm2 = np.square(target.astype(float) - bg).sum()
    if norm2 <= 0 or not np.isfinite(norm2) or not np.isfinite(energy).all():
        raise ValueError("Invalid latent signal")
    total = energy.sum()
    shares = energy / total if total else energy

    def fraction(mask):
        return float(shares[mask].sum()) if total and mask.any() else None

    ordered = np.cumsum(np.sort(shares.ravel())[::-1])
    return dict(
        relative=float(np.sqrt(total / norm2)),
        top90=int(np.searchsorted(ordered, 0.9)) + 1 if total else 0,
        outside=fraction(~z["union"]),
        outside1=fraction(~z["union1"]),
        seam=fraction(z["seam"]),
        seam1=fraction(z["seam1"]),
    ), shares.ravel().tolist()


def decoded(pred, target, raw, objects, z):
    """Measure straight RGB in byte levels. Report alpha separately."""
    rgb = pred[..., :3].astype(float)
    error = abs(rgb - target[..., :3])
    remote = error[~expand(z["union1"])]
    seam = expand(z["seam1"])
    squared = np.square(error).sum(axis=-1)
    total = squared.sum()

    def displayed(img, background):
        opacity = img[..., 3:4].astype(float) / 255
        return img[..., :3] * opacity + background * (1 - opacity)

    def composited_mae(background):
        return float(
            abs(displayed(pred, background) - displayed(target, background)).mean()
        )

    return dict(
        on_black=composited_mae(0),
        on_white=composited_mae(255),
        alpha_low=float((pred[..., 3] < 240).mean()),
        target_alpha_low=float((target[..., 3] < 240).mean()),
        target_alpha_min=int(target[..., 3].min()),
        seam1_energy=float(squared[seam].sum() / total)
        if total and seam.any()
        else None,
        remote_energy=float(np.square(remote).sum() / total) if total else None,
        mae=float(error.mean()),
        p95=float(np.percentile(error.max(axis=-1), 95)),
        raw_mae=float(abs(rgb - raw[..., :3]).mean()),
        codec_mae=float(abs(target[..., :3].astype(float) - raw[..., :3]).mean()),
        object_mae=float(error[objects].mean()),
        remote_mae=float(remote.mean()),
        remote_max=float(remote.max()),
        remote_gt5=float((remote.max(axis=-1) > 5).mean()),
        seam1_mae=float(error[seam].mean()) if seam.any() else None,
        beyond_seam1_mae=float(error[~seam].mean()) if seam.any() else None,
        alpha_min=int(pred[..., 3].min()),
        alpha_mae=float(abs(pred[..., 3].astype(float) - target[..., 3]).mean()),
    )


def png(path):
    with Image.open(path) as image:
        if image.size != (192, 192):
            raise ValueError(f"Unexpected shape in {path}")
        return np.asarray(image.convert("RGBA"))


def read_z(path, model):
    z = np.fromfile(path, "<f4").reshape(12, 12, CHANNELS[model])
    if not np.isfinite(z).all():
        raise ValueError(f"Invalid latent in {path}")
    return z


def rows(root):
    items = json.loads((root / "data/rows.json").read_text())
    expected = {f"s{i}_{regime}" for i in range(6) for regime in GAPS}
    if len(items) != len(expected) or {r["key"] for r in items} != expected:
        raise ValueError("Incomplete schedule")
    for mode in (0, 1):
        if all(
            r["key"] == f"s{r['setting']}_{r['regime']}"
            and r["gap"] == GAPS[r["regime"]][mode]
            and r["background"] == ("flat" if r["setting"] < 3 else "texture")
            for r in items
        ):
            return items
    raise ValueError("Mixed schedules")


def masks(root, row):
    p = root / "data/masks"
    a, b = [png(p / f"{row['key']}_{arm}.png")[..., 0] for arm in "ab"]
    if not all(np.isin(x, (0, 255)).all() for x in (a, b)):
        raise ValueError("Expected binary masks")
    return a == 255, b == 255


def check_fixture(root, row):
    """Require pixel additivity in all disjoint and visibility-corrected controls."""
    a, b = masks(root, row)
    zones(a, b, row["gap"])

    def source(arm):
        img = png(root / "data/frames" / f"{row['key']}_{arm}.png")
        if img[..., 3].min() != 255:
            raise ValueError("Nonopaque fixture")
        return img[..., :3].astype(np.int16)

    plane, left, right, joint = map(source, ("bg", "a", "b", "ab"))
    for obj, mask in ((left, a), (right, b)):
        if not np.array_equal((obj != plane).any(axis=-1), mask):
            raise ValueError("Mask and object differ")
    if not np.array_equal(np.where(a[..., None], left, right), joint):
        raise ValueError("Incorrect A-front image")
    direct = add(left, right, plane)
    if (a & b).any():
        reverse = source("ba")
        if (
            np.array_equal(joint, reverse)
            or not np.array_equal(reverse, np.where(b[..., None], right, left))
            or not np.array_equal(joint, add(left, source("bcut"), plane))
            or not np.array_equal(reverse, add(source("acut"), right, plane))
        ):
            raise ValueError("Incorrect visibility controls")
    elif not np.array_equal(direct, joint):
        raise ValueError("Disjoint RGB addition is not exact")


def save_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def hashes(root, model):
    out = {}
    for path in (root / "data", root / model / "z", root / model / "pred"):
        for f in sorted(path.rglob("*")):
            if f.is_file():
                out[str(f.relative_to(root))] = hashlib.sha256(
                    f.read_bytes()
                ).hexdigest()
    return out


def predict(root, model):
    schedule = rows(root)
    for row in schedule:
        check_fixture(root, row)
    d = root / model
    (d / "pred").mkdir()
    for row in schedule:
        k = row["key"]

        def source(arm):
            return read_z(d / "z" / f"{k}_{arm}.f32", model)

        a, b, bg = map(source, ("a", "b", "bg"))
        total = add(a, b, bg)
        total.tofile(d / "pred" / f"{k}_sum.f32")
        if row["gap"] < 0:
            add(a, source("bcut"), bg).tofile(d / "pred" / f"{k}_cuta.f32")
            add(source("acut"), b, bg).tofile(d / "pred" / f"{k}_cutb.f32")
    save_json(d / "locked.json", hashes(root, model))


def verify(root, model):
    if hashes(root, model) != json.loads((root / model / "locked.json").read_text()):
        raise ValueError("Input or prediction changed")


def variants(row):
    yield "sum", "ab", "sum"
    if row["gap"] < 0:
        yield "rev", "ba", "sum"
        yield "cuta", "ab", "cuta"
        yield "cutb", "ba", "cutb"


def keep_remote(guess, target, z):
    """Leave only the error outside the two silhouettes and their one-cell halo."""
    return np.where(z["union1"][..., None], target, guess)


def probe(root, model):
    """Privileged post-hoc corrections belong in their own folder."""
    verify(root, model)
    d = root / model
    (d / "oracle").mkdir()
    for row in rows(root):
        k = row["key"]
        z = zones(*masks(root, row), row["gap"])
        target = read_z(d / "z" / f"{k}_ab.f32", model)
        guess = read_z(d / "pred" / f"{k}_sum.f32", model)
        keep_remote(guess, target, z).tofile(d / "oracle" / f"{k}_remote.f32")
        if row["gap"] <= 0:
            for zone in ("seam", "seam1"):
                repaired = np.where(z[zone][..., None], target, guess)
                repaired.tofile(d / "oracle" / f"{k}_{zone}.f32")


def check_repair(repaired, target, guess, mask):
    if not np.array_equal(repaired, np.where(mask[..., None], target, guess)):
        raise ValueError("Oracle changed the wrong cells")


def medians(records):
    result = {}
    for metric in records[0]:
        values = [r[metric] for r in records if r[metric] is not None]
        result[metric] = float(np.median(values)) if values else None
    return result


def score(root, model):
    """Compare native PNGs to the joint round trip, including opacity failures."""
    verify(root, model)
    d = root / model
    records, maps, groups = {}, {}, {}
    for row in rows(root):
        key = row["key"]
        a, b = masks(root, row)
        z = zones(a, b, row["gap"])
        bg = read_z(d / "z" / f"{key}_bg.f32", model)
        arms = [*variants(row), ("remote", "ab", "remote")]
        if row["gap"] <= 0:
            arms += [(s, "ab", s) for s in ("seam", "seam1")]
        for arm, ref, variant in arms:
            name = f"{key}_{arm}"
            target = read_z(d / "z" / f"{key}_{ref}.f32", model)
            oracle = arm in ("seam", "seam1", "remote")
            folder = "oracle" if oracle else "pred"
            guess = read_z(d / folder / f"{key}_{variant}.f32", model)
            if oracle:
                total = read_z(d / "pred" / f"{key}_sum.f32", model)
                zone = "union1" if arm == "remote" else arm
                check_repair(guess, target, total, z[zone])
            metrics, maps[name] = latent(guess, target, bg, z)
            metrics.update(
                decoded(
                    png(d / "png" / f"{key}_{variant}.png"),
                    png(d / "png" / f"{key}_{ref}.png"),
                    png(root / "data/frames" / f"{key}_{ref}.png"),
                    a | b,
                    z,
                )
            )
            for region, mask in z.items():
                metrics[f"{region}_cells"] = int(mask.sum())
            records[name] = metrics
            groups.setdefault(f"{row['regime']}_{arm}", []).append(metrics)
    summary = {k: dict(n=len(v), **medians(v)) for k, v in groups.items()}
    save_json(d / "score_maps.json", maps)
    save_json(d / "score.json", records)
    save_json(d / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"predict": predict, "probe": probe, "score": score}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=CHANNELS)
    args = parser.parse_args()
    stages[args.stage](args.root, args.model)


if __name__ == "__main__":
    main()
